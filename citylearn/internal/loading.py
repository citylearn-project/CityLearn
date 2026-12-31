# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib
import logging
import os
from pathlib import Path
import warnings
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, NamedTuple, Optional, Sequence, Set, Tuple, Union

import numpy as np
import pandas as pd

from citylearn.base import EpisodeTracker
from citylearn.building import Building
from citylearn.data import (
    ChargerTripEnergySource,
    DataSet,
    EnergySimulation,
    DeferrableApplianceSimulation,
    EscalatorSimulation,
)
from citylearn.electric_vehicle import ElectricVehicle
from citylearn.energy_model import Battery, DeferrableAppliance, Escalator
from citylearn.reward_function import MultiBuildingRewardFunction, RewardFunction
from citylearn.random_streams import namespaced_key
from citylearn.utilities import parse_bool
from citylearn.internal import grid_availability, loading_inputs, loading_components
from citylearn.internal.baseline import BaselineEVChargingSource

LOGGER = logging.getLogger(__name__)
TRIP_ENERGY_COLUMN = 'electric_vehicle_trip_energy_kwh'

if TYPE_CHECKING:
    from citylearn.citylearn import CityLearnEnv


class ExportCalendarSource(NamedTuple):
    r"""Building whose energy simulation file gives the exported timestamps.

    `filename` is the name of this file in the schema, and `filepath` is its path. `row_count` is its number of rows
    at load. In a CSV file, `\n` counts as the line end, so the number is too high for a file with blank lines and too
    low if lines end with a single `\r`. It is None for a URL and for a file that is neither Parquet nor named `*.csv`,
    such as a compressed file.
    """

    building_name: str
    filename: str
    filepath: str
    row_count: Optional[int]


class MemberWindow(NamedTuple):
    """Active window of a dynamic-topology member source, in global dataset time steps.

    `start` is the first activation and `end` (exclusive) the end of that activation, clipped to the
    simulation end. `rejoins` is true when the member is activated again after leaving.
    """

    start: int
    end: int
    rejoins: bool = False


@dataclass
class LoadContext:
    """Lightweight holder for loading inputs."""

    schema: Mapping[str, Any]
    kwargs: Mapping[str, Any]


class CityLearnLoadingService:
    """Internal loader service that builds env components from schema."""

    def __init__(self, env: "CityLearnEnv"):
        self.env = env
        self._dynamic_mode: bool = False
        self._dynamic_expected_rows: int = 0
        self._dynamic_member_windows: Dict[str, MemberWindow] = {}
        self._dynamic_charger_windows: Dict[Tuple[str, str], MemberWindow] = {}
        self._dynamic_rejoining_members: set = set()
        self._dynamic_dataset_rows: Optional[int] = None
        self._timeseries_row_counts: Dict[str, int] = {}
        self._charger_soc_unit_cache: Dict[str, Dict[str, str]] = {}
        self._shared_timeseries_cache: Dict[Tuple[Any, ...], Any] = {}

    @staticmethod
    def _dataframe_to_constructor_kwargs(dataframe: pd.DataFrame) -> Dict[str, np.ndarray]:
        """Return column arrays without boxing every value into Python lists."""

        return {
            str(column): series.to_numpy(copy=False)
            for column, series in dataframe.items()
        }

    @staticmethod
    def _print_time_step_conversion_notice(
        *,
        building_name: str,
        source: str,
        dataset_seconds_per_time_step,
        seconds_per_time_step,
        time_step_ratio,
    ):
        """Print an explicit notice when runtime energy conversions are active."""

        try:
            ratio = float(time_step_ratio)
        except (TypeError, ValueError):
            return

        if not np.isfinite(ratio) or abs(ratio - 1.0) <= 1.0e-9:
            return

        dataset_seconds = "unknown" if dataset_seconds_per_time_step is None else f"{float(dataset_seconds_per_time_step):g}"
        schema_seconds = "unknown" if seconds_per_time_step is None else f"{float(seconds_per_time_step):g}"
        print(
            "[CityLearn][unit-conversion] "
            f"Building '{building_name}' dataset resolution differs from schema/control step: "
            f"dataset_seconds_per_time_step={dataset_seconds}, "
            f"seconds_per_time_step={schema_seconds}, "
            f"time_step_ratio={ratio:g}. "
            "No automatic resampling is performed. Keep schema seconds_per_time_step aligned with the dataset unless "
            "you intentionally want runtime energy conversion through time_step_ratio. "
            f"source={source}"
        )

    def load(
        self,
        schema: Mapping[str, Any],
        **kwargs,
    ) -> Tuple[
        Union[os.PathLike, str],
        List[Building],
        List[ElectricVehicle],
        Union[int, List[Tuple[int, int]]],
        bool,
        bool,
        float,
        RewardFunction,
        bool,
        List[str],
        EpisodeTracker,
    ]:
        """Return env objects as defined by schema."""

        schema['root_directory'] = kwargs['root_directory'] if kwargs.get('root_directory') is not None else schema['root_directory']
        # The environment resolved the physics version from its argument and the schema.
        schema['physics_version'] = getattr(self.env, 'physics_version', schema.get('physics_version'))
        schema['random_seed'] = schema.get('random_seed', None) if kwargs.get('random_seed', None) is None else kwargs['random_seed']
        if schema['random_seed'] is None:
            schema['random_seed'] = self.env.random_seed
        # Resolved by the environment from its constructor argument or the schema.
        schema['random_stream_version'] = self.env.random_stream_version
        # The constructor option `random_stream_namespace` (not a schema key) extends every stream key below.
        schema['random_stream_namespace'] = getattr(self.env, 'random_stream_namespace', None)
        from citylearn.internal.temporal import TimeAxis, snapshot_inputs
        self.env._initialization_seed = schema['random_seed']
        self.env._input_snapshot = snapshot_inputs(schema)
        # The manifest names the input files relative to this folder. It is resolved now, because the working
        # directory can change before an export.
        self.env._input_root = Path(schema['root_directory'] or '.').resolve()
        self.env._time_axis = TimeAxis(schema)

        schema['central_agent'] = parse_bool(
            kwargs['central_agent'] if kwargs.get('central_agent') is not None else schema['central_agent'],
            default=False,
            path='central_agent',
        )

        schema['chargers_observations_helper'] = {key: value for key, value in schema["observations"].items() if "electric_vehicle_" in key}
        schema['chargers_actions_helper'] = {key: value for key, value in schema["actions"].items() if "electric_vehicle_" in key}
        schema['chargers_shared_observations_helper'] = {
            key: value
            for key, value in schema["observations"].items()
            if "electric_vehicle_" in key and value.get("shared_in_central_agent", True)
        }

        schema['deferrable_appliance_observations_helper'] = {
            key: value for key, value in schema["observations"].items()
            if key.startswith("deferrable_appliance_") and key != "deferrable_appliance_electricity_consumption"
        }
        schema['deferrable_appliance_actions_helper'] = {
            key: value for key, value in schema["actions"].items()
            if key == "deferrable_appliance" or key.startswith("deferrable_appliance_")
        }
        schema['escalator_observations_helper'] = {
            key: value for key, value in schema['observations'].items()
            if key.startswith('escalator_')
        }
        schema['escalator_actions_helper'] = {
            key: value for key, value in schema['actions'].items()
            if key == 'escalator' or key.startswith('escalator_')
        }

        schema['observations'] = {
            key: value
            for key, value in schema["observations"].items()
            if key not in (
                set(schema['chargers_observations_helper'])
                | set(schema['deferrable_appliance_observations_helper'])
                | set(schema['escalator_observations_helper'])
            )
        }
        schema['actions'] = {
            key: value
            for key, value in schema['actions'].items()
            if key not in (
                set(schema['chargers_actions_helper'])
                | set(schema['deferrable_appliance_actions_helper'])
                | set(schema['escalator_actions_helper'])
            )
        }

        market_service = getattr(self.env, '_community_market_service', None)
        market_uses_bids = bool(getattr(market_service, 'uses_bids', False))

        if kwargs.get('shared_observations') is not None:
            schema['shared_observations'] = kwargs['shared_observations']
        else:
            shared_obs = [
                k
                for k, v in schema['observations'].items()
                if not k.startswith("electric_vehicle_")
                and (not k.startswith("deferrable_appliance_") or k == "deferrable_appliance_electricity_consumption")
                and not k.startswith("escalator_")
                and parse_bool(v.get('shared_in_central_agent', False), default=False, path=f'observations.{k}.shared_in_central_agent')
            ]
            if market_uses_bids:
                from citylearn.market import MARKET_SHARED_OBSERVATION_NAMES
                for k in MARKET_SHARED_OBSERVATION_NAMES:
                    if k not in schema['observations'] and k not in shared_obs:
                        shared_obs.append(k)
            schema['shared_observations'] = shared_obs

        schema['episode_time_steps'] = kwargs['episode_time_steps'] if kwargs.get('episode_time_steps') is not None else schema.get('episode_time_steps', None)
        schema['rolling_episode_split'] = kwargs['rolling_episode_split'] if kwargs.get('rolling_episode_split') is not None else schema.get('rolling_episode_split', None)
        schema['random_episode_split'] = kwargs['random_episode_split'] if kwargs.get('random_episode_split') is not None else schema.get('random_episode_split', None)
        schema['seconds_per_time_step'] = kwargs['seconds_per_time_step'] if kwargs.get('seconds_per_time_step') is not None else schema['seconds_per_time_step']

        schema['simulation_start_time_step'] = kwargs['simulation_start_time_step'] if kwargs.get('simulation_start_time_step') is not None else schema['simulation_start_time_step']
        schema['simulation_end_time_step'] = kwargs['simulation_end_time_step'] if kwargs.get('simulation_end_time_step') is not None else schema['simulation_end_time_step']
        if (
            kwargs.get('episode_time_steps') is None
            and isinstance(schema['episode_time_steps'], list)
            and (kwargs.get('simulation_start_time_step') is not None or kwargs.get('simulation_end_time_step') is not None)
        ):
            schema['episode_time_steps'] = self._restrict_schema_episodes(
                schema['episode_time_steps'], schema['simulation_start_time_step'], schema['simulation_end_time_step']
            )

        episode_tracker = EpisodeTracker(schema['simulation_start_time_step'], schema['simulation_end_time_step'])

        pv_sizing_data = None
        battery_sizing_data = None

        dynamic_mode = getattr(self.env, 'topology_mode', 'static') == 'dynamic'
        self._dynamic_mode = dynamic_mode
        self._dynamic_expected_rows = int(episode_tracker.simulation_time_steps)
        self._dynamic_member_windows = {}
        self._dynamic_charger_windows = {}
        self._dynamic_rejoining_members = set()
        self._dynamic_dataset_rows = None
        self._shared_timeseries_cache = {}

        if dynamic_mode:
            self._validate_dynamic_simulation_window(schema)
            self._dynamic_member_windows = self._build_dynamic_member_windows(schema, self._dynamic_expected_rows)
            self._dynamic_charger_windows = self._build_dynamic_charger_windows(
                schema,
                self._dynamic_member_windows,
                self._dynamic_expected_rows,
            )

        buildings_to_include = list(schema['buildings'].keys())
        buildings: List[Building] = []
        # No input file shows the data of `Building` objects, so an export cannot identify them.
        self.env._has_building_objects = False

        if kwargs.get('buildings') is not None and len(kwargs['buildings']) > 0:
            if isinstance(kwargs['buildings'][0], Building):
                buildings = kwargs['buildings']
                self.env._has_building_objects = True

                for building in buildings:
                    building.episode_tracker = episode_tracker

                buildings_to_include = []

            elif isinstance(kwargs['buildings'][0], str):
                unknown = [b for b in kwargs['buildings'] if b not in schema['buildings']]
                if unknown:
                    raise ValueError(
                        f"Unknown building name(s) in buildings={kwargs['buildings']!r}: {unknown}. "
                        f"Available schema buildings: {list(schema['buildings'].keys())}."
                    )
                buildings_to_include = [b for b in buildings_to_include if b in kwargs['buildings']]

            elif isinstance(kwargs['buildings'][0], int):
                buildings_to_include = [buildings_to_include[i] for i in kwargs['buildings']]

            else:
                raise Exception('Unknown buildings type. Allowed types are citylearn.building.Building, int and str.')

        else:
            if dynamic_mode:
                # Dynamic topology needs both initially active members and potential templates.
                buildings_to_include = list(schema['buildings'].keys())
            else:
                buildings_to_include = [
                    b for b in buildings_to_include
                    if parse_bool(schema['buildings'][b].get('include', True), default=True, path=f'buildings.{b}.include')
                ]

        if len(buildings_to_include) > 0:
            solar_generation = kwargs.get('solar_generation')
            solar_generation = True if solar_generation is None else solar_generation

            def _is_solar_generation_enabled(index: int) -> bool:
                if isinstance(solar_generation, list):
                    return bool(
                        parse_bool(
                            solar_generation[index],
                            default=True,
                            path=f'solar_generation[{index}]',
                        )
                    )

                return bool(parse_bool(solar_generation, default=True, path='solar_generation'))

            require_pv_sizing_data = False
            require_battery_sizing_data = False

            for i, building_name in enumerate(buildings_to_include):
                building_schema = schema['buildings'][building_name]
                pv_schema = building_schema.get('pv') or {}
                electrical_storage_schema = building_schema.get('electrical_storage') or {}
                pv_autosize = parse_bool(
                    pv_schema.get('autosize', False),
                    default=False,
                    path=f'buildings.{building_name}.pv.autosize',
                )
                battery_autosize = parse_bool(
                    electrical_storage_schema.get('autosize', False),
                    default=False,
                    path=f'buildings.{building_name}.electrical_storage.autosize',
                )
                require_pv_sizing_data = require_pv_sizing_data or (pv_autosize and _is_solar_generation_enabled(i))
                require_battery_sizing_data = require_battery_sizing_data or battery_autosize

                if require_pv_sizing_data and require_battery_sizing_data:
                    break

            if require_pv_sizing_data or require_battery_sizing_data:
                dataset = DataSet(offline=self.env.offline)

                if require_pv_sizing_data:
                    pv_sizing_data = dataset.get_pv_sizing_data()

                if require_battery_sizing_data:
                    battery_sizing_data = dataset.get_battery_sizing_data()

        for i, building_name in enumerate(buildings_to_include):
            buildings.append(self.load_building(i, building_name, schema, episode_tracker, pv_sizing_data, battery_sizing_data, **kwargs))

        self._validate_unique_charger_ids(buildings)
        self.env._export_calendar_source = self._find_export_calendar_source(schema, buildings_to_include)
        # A calendar that is too short or describes another clock than the calendar columns fails here (#464).
        self.env._time_axis.validate(schema, buildings[0] if buildings else None)

        if not dynamic_mode:
            self._validate_static_action_asset_consistency(buildings)

        electric_vehicles: List[ElectricVehicle] = []
        electric_vehicle_schemas = schema.get('electric_vehicles_def', None) or {}
        selection = self._select_electric_vehicles(kwargs.get('electric_vehicles'), electric_vehicle_schemas)

        if isinstance(selection, list):
            # Instances are used as given, as for `buildings`.
            electric_vehicles = selection

            for electric_vehicle in electric_vehicles:
                electric_vehicle.episode_tracker = episode_tracker
                electric_vehicle.battery.episode_tracker = episode_tracker

            electric_vehicle_schemas = {}

        for electric_vehicle_name, electric_vehicle_schema in electric_vehicle_schemas.items():
            if selection is not None:
                # An explicit selection overrides the schema's `include` flags, as for `buildings`.
                include_ev = electric_vehicle_name in selection
            else:
                include_ev = True if dynamic_mode else parse_bool(
                    electric_vehicle_schema.get('include', True),
                    default=True,
                    path=f'electric_vehicles_def.{electric_vehicle_name}.include',
                )
            if include_ev:
                time_step_ratio = buildings[0].time_step_ratio if len(buildings) > 0 else 1.0
                electric_vehicles.append(
                    self.load_electric_vehicle(electric_vehicle_name, schema, electric_vehicle_schema, episode_tracker, time_step_ratio)
                )

        max_ev_capacity = max(
            (float(getattr(getattr(ev, 'battery', None), 'capacity', 0.0) or 0.0) for ev in electric_vehicles),
            default=0.0,
        )
        if max_ev_capacity > 0.0:
            for building in buildings:
                building._ev_fleet_max_capacity_kwh = max_ev_capacity
                if max_ev_capacity > 100.0 and getattr(building, 'electric_vehicle_chargers', None):
                    building.observation_space = building.estimate_observation_space(include_all=False, normalize=False)

        reward_schema = schema['reward_function']
        reward_type = reward_schema['type']
        reward_attrs = reward_schema.get('attributes', {})
        is_multi = isinstance(reward_type, dict)
        reward_override = kwargs.get('reward_function')
        reward_override_kwargs = kwargs.get('reward_function_kwargs')

        if reward_override is not None:
            # The constructor argument overrides the schema definition, including per-building ones.
            reward_function = self._construct_reward_override(
                reward_override, reward_override_kwargs, None if is_multi else reward_type, reward_attrs,
            )

        elif is_multi:
            default_type = reward_type.get('default')
            if default_type is None and reward_type:
                default_type = next(iter(reward_type.values()))

            default_attrs = reward_attrs.get('default')
            if default_attrs is None and reward_attrs:
                default_attrs = next(iter(reward_attrs.values()))

            reward_functions = {}
            for building in buildings:
                name = building.name
                r_type = reward_type.get(name, default_type)
                r_attr = reward_attrs.get(name, default_attrs) or {}

                if r_type is None:
                    raise ValueError(f"No reward function defined for building '{name}' and no default provided")

                module_name = '.'.join(r_type.split('.')[:-1])
                class_name = r_type.split('.')[-1]
                module = importlib.import_module(module_name)
                constructor = getattr(module, class_name)
                reward_functions[name] = constructor(None, **r_attr)

            configured_specs = {
                key: (r_type, dict(reward_attrs.get(key, default_attrs) or {}))
                for key, r_type in reward_type.items()
                if key != 'default' and r_type is not None
            }
            default_spec = (default_type, dict(default_attrs or {})) if default_type is not None else None
            reward_function = MultiBuildingRewardFunction(
                None,
                reward_functions,
                configured_specs=configured_specs,
                default_spec=default_spec,
            )

        else:
            reward_function_attributes = reward_attrs if reward_override_kwargs is None else reward_override_kwargs
            reward_function = self._import_object(reward_type)(None, **(reward_function_attributes or {}))

        return (
            schema['root_directory'],
            buildings,
            electric_vehicles,
            schema['episode_time_steps'],
            schema['rolling_episode_split'],
            schema['random_episode_split'],
            schema['seconds_per_time_step'],
            reward_function,
            schema['central_agent'],
            schema['shared_observations'],
            episode_tracker,
        )

    @staticmethod
    def _restrict_schema_episodes(splits, simulation_start: int, simulation_end: int) -> List[List[int]]:
        """Clip a schema's explicit episode list to a simulation window the caller narrowed (CityLearn #308).

        Only the window's rows are loaded, so a schema episode outside it would read past the data
        or simulate rows outside the window. Each episode keeps the part that overlaps the window,
        and episodes without an interval inside it are dropped.
        """

        simulation_start, simulation_end = int(simulation_start), int(simulation_end)
        restricted = []

        for split in splits:
            try:
                start, end = int(split[0]), int(split[1])
            except (TypeError, ValueError, IndexError):
                return splits  # malformed: let the episode tracker raise its error

            clipped_start, clipped_end = max(start, simulation_start), min(end, simulation_end)

            if clipped_start > clipped_end or (clipped_start == clipped_end and start < end):
                continue

            restricted.append([clipped_start, clipped_end])

        if not restricted:
            raise ValueError(
                f'None of the schema episode_time_steps {splits} overlaps the simulation window '
                f'({simulation_start}, {simulation_end}). Pass episode_time_steps for this window.'
            )

        return restricted

    @staticmethod
    def _import_object(path: str):
        module_name, _, attribute_name = path.rpartition('.')
        return getattr(importlib.import_module(module_name), attribute_name)

    def _construct_reward_override(self, reward_override, reward_override_kwargs, schema_type, schema_attributes):
        """Build the reward function passed to the constructor.

        An instance is used as given (the environment sets its metadata). A class or import path is
        constructed with ``reward_override_kwargs`` when provided. Otherwise the schema's attributes are
        used only if the override is the schema's own reward type, because they parameterize that type.
        """

        if isinstance(reward_override, RewardFunction):
            if reward_override_kwargs:
                LOGGER.warning('reward_function_kwargs are ignored when reward_function is an instance.')

            return reward_override

        if isinstance(reward_override, str):
            path = reward_override
            constructor = self._import_object(path)
        else:
            constructor = reward_override
            path = f'{constructor.__module__}.{constructor.__name__}'

        if reward_override_kwargs is not None:
            attributes = reward_override_kwargs
        elif schema_type is not None and path == schema_type:
            attributes = schema_attributes
        else:
            if schema_attributes:
                LOGGER.warning(
                    'Schema reward_function attributes %s belong to %s and are not applied to the override %s; '
                    'pass reward_function_kwargs to configure it.',
                    sorted(schema_attributes), schema_type or 'the per-building schema reward functions', path,
                )

            attributes = {}

        return constructor(None, **(attributes or {}))

    def load_building(
        self,
        index: int,
        building_name: str,
        schema: dict,
        episode_tracker: EpisodeTracker,
        pv_sizing_data: pd.DataFrame,
        battery_sizing_data: pd.DataFrame,
        **kwargs,
    ) -> Building:
        """Orchestrate input preparation, metadata and component construction."""
        building_schema = schema['buildings'][building_name]
        options = loading_components.base_building_options(building_schema)
        expected_rows = int(getattr(self, '_dynamic_expected_rows', episode_tracker.simulation_time_steps))
        member_window = self._dynamic_member_windows.get(building_name)
        inputs = loading_inputs.load_building_inputs(self, building_name, schema, expected_rows, member_window)
        options['time_step_ratio'] = inputs.time_step_ratio
        available_grid_power = grid_availability.load(
            self, building_name, building_schema, schema, expected_rows, member_window)

        if available_grid_power is not None:
            options['available_grid_power'] = available_grid_power

        building_type = ('citylearn.citylearn.Building' if building_schema.get('type') is None
                         else building_schema['type'])
        constructor = loading_components.component_constructor(building_type, f'buildings.{building_name}.type')
        loading_components.add_model_options(options, building_name, building_schema, schema, episode_tracker, constructor)
        outage = loading_components.outage_options(index, building_name, building_schema, kwargs)
        chargers = loading_components.load_chargers(
            self, building_name, building_schema, schema, episode_tracker, expected_rows, inputs.time_step_ratio)

        appliance_schemas = (kwargs['deferrable_appliances'] if kwargs.get('deferrable_appliances')
                             else building_schema.get('deferrable_appliances', {}))
        appliances = [self.load_deferrable_appliance(name, building_name, schema, config, episode_tracker)
                      for name, config in appliance_schemas.items()]
        escalators = [self.load_escalator(
            name, building_name, schema, config, episode_tracker, expected_rows=expected_rows,
            window=member_window, time_step_ratio=inputs.time_step_ratio,
        ) for name, config in (building_schema.get('escalators', {}) or {}).items()]
        inactive_actions = self._resolve_inactive_actions(index, building_schema, kwargs)
        observation_metadata, action_metadata = self.process_metadata(
            schema, building_schema, chargers, appliances, escalators, index, inputs.energy_simulation, **kwargs)
        building = constructor(
            energy_simulation=inputs.energy_simulation, deferrable_appliances=appliances,
            escalators=escalators, electric_vehicle_chargers=chargers, weather=inputs.weather,
            observation_metadata=observation_metadata, action_metadata=action_metadata,
            carbon_intensity=inputs.carbon_intensity, pricing=inputs.pricing, name=building_name,
            seconds_per_time_step=schema['seconds_per_time_step'], random_seed=schema['random_seed'],
            random_stream_version=schema['random_stream_version'],
            random_stream_key=namespaced_key(('building', building_name), schema.get('random_stream_namespace')),
            episode_tracker=episode_tracker, **outage, **options,
        )
        building.random_stream_namespace = schema.get('random_stream_namespace')
        building._declared_inactive_actions = set(inactive_actions)
        building.physics_version = getattr(self.env, 'physics_version', schema.get('physics_version'))
        building.baseline_version = getattr(self.env, 'baseline_version', schema.get('baseline_version'))
        building._baseline_ev_charging_source = BaselineEVChargingSource(self.env)
        building._community_market_service = getattr(self.env, '_community_market_service', None)
        loading_components.configure_devices(
            building, building_name, building_type, building_schema, schema, index, kwargs,
            pv_sizing_data, battery_sizing_data,
        )
        building.observation_space = building.estimate_observation_space()
        building.action_space = building.estimate_action_space()
        return building

    def process_metadata(
        self,
        schema,
        building_schema,
        chargers_list,
        deferrable_appliances_list,
        escalators_list,
        index,
        energy_simulation: EnergySimulation,
        **kwargs,
    ):
        """Build observation and action metadata for one building."""

        observation_metadata = {
            k: parse_bool(v.get('active', False), default=False, path=f'observations.{k}.active')
            for k, v in schema['observations'].items()
        }
        market_service = getattr(self.env, '_community_market_service', None)
        market_uses_bids = bool(getattr(market_service, 'uses_bids', False))
        if market_uses_bids:
            from citylearn.market import MARKET_OBSERVATION_NAMES
            for obs_name in MARKET_OBSERVATION_NAMES:
                observation_metadata[obs_name] = True
        if 'minutes' in observation_metadata and energy_simulation.minutes is None:
            observation_metadata.pop('minutes', None)
        if 'seconds' in observation_metadata and getattr(energy_simulation, 'seconds', None) is None:
            observation_metadata.pop('seconds', None)

        chargers_observations_metadata_helper = {
            k: parse_bool(v.get('active', False), default=False, path=f'observations.{k}.active')
            for k, v in schema['chargers_observations_helper'].items()
        }
        deferrable_appliance_observations_metadata_helper = {
            k: parse_bool(v.get('active', False), default=False, path=f'observations.{k}.active')
            for k, v in schema['deferrable_appliance_observations_helper'].items()
        }
        escalator_observations_metadata_helper = {
            k: parse_bool(v.get('active', False), default=False, path=f'observations.{k}.active')
            for k, v in schema['escalator_observations_helper'].items()
        }

        if kwargs.get('active_observations') is not None:
            active_observations = kwargs['active_observations']
            active_observations = active_observations[index] if isinstance(active_observations[0], list) else active_observations
            observation_metadata = {k: True if k in active_observations else False for k in observation_metadata}
            chargers_observations_metadata_helper = {k: True if k in active_observations else False for k in chargers_observations_metadata_helper}
            deferrable_appliance_observations_metadata_helper = {k: True if k in active_observations else False for k in deferrable_appliance_observations_metadata_helper}
            escalator_observations_metadata_helper = {k: True if k in active_observations else False for k in escalator_observations_metadata_helper}

        if kwargs.get('inactive_observations') is not None:
            inactive_observations = kwargs['inactive_observations']
            inactive_observations = inactive_observations[index] if isinstance(inactive_observations[0], list) else inactive_observations
        elif building_schema.get('inactive_observations') is not None:
            inactive_observations = building_schema['inactive_observations']
        else:
            inactive_observations = []

        observation_metadata = {
            k: False if k in inactive_observations else observation_metadata[k]
            for k in observation_metadata
        }
        chargers_observations_metadata_helper = {
            k: False if k in inactive_observations else chargers_observations_metadata_helper[k]
            for k in chargers_observations_metadata_helper
        }
        deferrable_appliance_observations_metadata_helper = {
            k: False if k in inactive_observations else deferrable_appliance_observations_metadata_helper[k]
            for k in deferrable_appliance_observations_metadata_helper
        }
        escalator_observations_metadata_helper = {
            k: False if k in inactive_observations else escalator_observations_metadata_helper[k]
            for k in escalator_observations_metadata_helper
        }

        action_metadata = {
            k: parse_bool(v.get('active', False), default=False, path=f'actions.{k}.active')
            for k, v in schema['actions'].items()
        }
        if market_uses_bids and market_service is not None:
            for act_name in market_service.action_names():
                action_metadata[act_name] = True
        chargers_actions_metadata_helper = {
            k: parse_bool(v.get('active', False), default=False, path=f'actions.{k}.active')
            for k, v in schema['chargers_actions_helper'].items()
        }
        deferrable_appliance_actions_metadata_helper = {
            k: parse_bool(v.get('active', False), default=False, path=f'actions.{k}.active')
            for k, v in schema['deferrable_appliance_actions_helper'].items()
        }
        escalator_actions_metadata_helper = {
            k: parse_bool(v.get('active', False), default=False, path=f'actions.{k}.active')
            for k, v in schema['escalator_actions_helper'].items()
        }

        if kwargs.get('active_actions') is not None:
            active_actions = kwargs['active_actions']
            active_actions = active_actions[index] if isinstance(active_actions[0], list) else active_actions
            action_metadata = {k: True if k in active_actions else False for k in action_metadata}
            chargers_actions_metadata_helper = {k: True if k in active_actions else False for k in chargers_actions_metadata_helper}
            deferrable_appliance_actions_metadata_helper = {k: True if k in active_actions else False for k in deferrable_appliance_actions_metadata_helper}
            escalator_actions_metadata_helper = {k: True if k in active_actions else False for k in escalator_actions_metadata_helper}

        inactive_actions = self._resolve_inactive_actions(index, building_schema, kwargs)

        action_metadata = {k: False if k in inactive_actions else v for k, v in action_metadata.items()}
        chargers_actions_metadata_helper = {k: False if k in inactive_actions else v for k, v in chargers_actions_metadata_helper.items()}
        deferrable_appliance_actions_metadata_helper = {k: False if k in inactive_actions else v for k, v in deferrable_appliance_actions_metadata_helper.items()}
        escalator_actions_metadata_helper = {k: False if k in inactive_actions else v for k, v in escalator_actions_metadata_helper.items()}

        if len(chargers_list) > 0:
            for charger in chargers_list:
                charger_id = charger.charger_id

                if chargers_observations_metadata_helper.get('electric_vehicle_charger_connected_state', False):
                    observation_metadata[f'electric_vehicle_charger_{charger_id}_connected_state'] = True

                if chargers_observations_metadata_helper.get('connected_electric_vehicle_at_charger_departure_time', False):
                    observation_metadata[f'connected_electric_vehicle_at_charger_{charger_id}_departure_time'] = True

                if chargers_observations_metadata_helper.get('connected_electric_vehicle_at_charger_required_soc_departure', False):
                    observation_metadata[f'connected_electric_vehicle_at_charger_{charger_id}_required_soc_departure'] = True

                if chargers_observations_metadata_helper.get('connected_electric_vehicle_at_charger_soc', False):
                    observation_metadata[f'connected_electric_vehicle_at_charger_{charger_id}_soc'] = True

                if chargers_observations_metadata_helper.get('connected_electric_vehicle_at_charger_battery_capacity', False):
                    observation_metadata[f'connected_electric_vehicle_at_charger_{charger_id}_battery_capacity'] = True

                if chargers_observations_metadata_helper.get('electric_vehicle_charger_incoming_state', False):
                    observation_metadata[f'electric_vehicle_charger_{charger_id}_incoming_state'] = True

                if chargers_observations_metadata_helper.get('incoming_electric_vehicle_at_charger_estimated_arrival_time', False):
                    observation_metadata[f'incoming_electric_vehicle_at_charger_{charger_id}_estimated_arrival_time'] = True

                if chargers_observations_metadata_helper.get('incoming_electric_vehicle_at_charger_estimated_soc_arrival', False):
                    observation_metadata[f'incoming_electric_vehicle_at_charger_{charger_id}_estimated_soc_arrival'] = True

                if chargers_actions_metadata_helper.get('electric_vehicle_storage', False):
                    action_metadata[f'electric_vehicle_storage_{charger.charger_id}'] = True

        if len(deferrable_appliances_list) > 0:
            for appliance in deferrable_appliances_list:
                for helper_name, active in deferrable_appliance_observations_metadata_helper.items():
                    if active:
                        feature_name = helper_name.replace('deferrable_appliance_', '', 1)
                        observation_metadata[f'deferrable_appliance_{appliance.name}_{feature_name}'] = True

                if deferrable_appliance_actions_metadata_helper.get('deferrable_appliance', False):
                    action_metadata[f'deferrable_appliance_{appliance.name}'] = True

        if len(escalators_list) > 0:
            for escalator in escalators_list:
                for helper_name, active in escalator_observations_metadata_helper.items():
                    if active:
                        feature_name = helper_name.replace('escalator_', '', 1)
                        observation_metadata[f'escalator_{escalator.name}_{feature_name}'] = True

                if escalator_actions_metadata_helper.get('escalator', False):
                    action_metadata[f'escalator_{escalator.name}'] = True

        return observation_metadata, action_metadata

    def load_electric_vehicle(
        self,
        electric_vehicle_name: str,
        schema: dict,
        electric_vehicle_schema: dict,
        episode_tracker: EpisodeTracker,
        time_step_ratio,
    ) -> ElectricVehicle:
        """Initialize and return an electric vehicle model."""

        attrs = electric_vehicle_schema['battery']['attributes']
        battery_type = electric_vehicle_schema['battery'].get('type', 'citylearn.energy_model.Battery')
        module, class_name = battery_type.rsplit('.', 1)
        battery_constructor = getattr(importlib.import_module(module), class_name)
        if not issubclass(battery_constructor, Battery):
            raise ValueError('An electric vehicle battery must extend Battery')
        from citylearn.community_dataset import InventoryBattery
        capacity = attrs['capacity']
        initial_soc = attrs.get('initial_soc')
        if initial_soc is None:
            seed_source = f"{schema['random_seed']}:{electric_vehicle_name}:initial_soc"
            if schema.get('random_stream_namespace') is not None:
                seed_source += f":{schema['random_stream_namespace']}"
            deterministic_seed = int(hashlib.md5(seed_source.encode('utf-8')).hexdigest()[:8], 16)
            # Draw within the declared SOC limits; InventoryBattery rejects an initial SOC outside them.
            initial_soc = float(np.random.RandomState(deterministic_seed).uniform(
                attrs.get('min_soc', 0.0), attrs.get('max_soc', 1.0),
            ))
        depth_of_discharge = attrs.get('depth_of_discharge', 1.0)
        loss_coefficient = attrs.get('loss_coefficient', 0.0)

        if loss_coefficient is None:
            loss_coefficient = 0.0
        elif isinstance(loss_coefficient, (list, tuple)):
            loss_coefficient = tuple(float(value) for value in loss_coefficient)
        else:
            loss_coefficient = float(loss_coefficient)

        # Each EV draws its unspecified battery parameters (efficiency, curves, capacity fade) from
        # its own seed, as `initial_soc` above does; a shared seed gave every EV identical values.
        battery_random_seed = attrs.get('random_seed')
        if battery_random_seed is None:
            # The stream key below separates the EVs; the seed stays the environment seed.
            battery_random_seed = schema['random_seed']

        battery_kwargs = {
            'capacity': capacity,
            'initial_soc': initial_soc,
            'loss_coefficient': loss_coefficient,
            'seconds_per_time_step': schema['seconds_per_time_step'],
            'time_step_ratio': time_step_ratio,
            'random_seed': battery_random_seed,
            'random_stream_version': schema['random_stream_version'],
            'random_stream_key': () if attrs.get('random_seed') is not None else namespaced_key(
                ('electric_vehicle', electric_vehicle_name, 'battery'), schema.get('random_stream_namespace'),
            ),
            'episode_tracker': episode_tracker,
            'depth_of_discharge': depth_of_discharge,
        }

        for attribute in [
            'efficiency',
            'capacity_loss_coefficient',
            'power_efficiency_curve',
            'capacity_power_curve',
            'discharge_power_curve',
            'max_charge_kw',
            'max_discharge_kw',
            'min_soc',
            'max_soc',
            'charging_efficiency',
            'discharging_efficiency',
        ]:
            if attribute in attrs:
                battery_kwargs[attribute] = attrs[attribute]

        # InventoryBattery derives nominal_power from max_charge_kw and max_discharge_kw.
        if 'nominal_power' in attrs or not issubclass(battery_constructor, InventoryBattery):
            battery_kwargs['nominal_power'] = attrs['nominal_power']

        with loading_components.curve_path(f'electric_vehicles_def.{electric_vehicle_name}.battery.attributes'):
            battery = battery_constructor(**battery_kwargs)

        electric_vehicle_type = 'citylearn.citylearn.ElectricVehicle' if electric_vehicle_schema.get('type', None) is None else electric_vehicle_schema['type']
        electric_vehicle_type_module = '.'.join(electric_vehicle_type.split('.')[0:-1])
        electric_vehicle_type_name = electric_vehicle_type.split('.')[-1]
        electric_vehicle_constructor = getattr(importlib.import_module(electric_vehicle_type_module), electric_vehicle_type_name)

        electric_vehicle: ElectricVehicle = electric_vehicle_constructor(
            battery=battery,
            name=electric_vehicle_name,
            seconds_per_time_step=schema['seconds_per_time_step'],
            random_seed=schema['random_seed'],
            episode_tracker=episode_tracker,
        )
        if 'external' in electric_vehicle_schema:
            # A mobility provider reports this vehicle's SOC; CityLearn adds no random drift while it is away.
            electric_vehicle.external = parse_bool(
                electric_vehicle_schema['external'],
                default=False,
                path=f'electric_vehicles_def.{electric_vehicle_name}.external',
            )
            if electric_vehicle.external and self._dynamic_mode:
                raise ValueError(
                    f'electric_vehicles_def.{electric_vehicle_name}.external: external vehicles are not '
                    'supported with topology_mode="dynamic".'
                )

        return electric_vehicle

    def load_deferrable_appliance(
        self,
        appliance_name: str,
        building_name: str,
        schema: dict,
        appliance_schema: dict,
        episode_tracker: EpisodeTracker,
    ) -> DeferrableAppliance:
        """Load sparse profile/schedule data and initialize a deferrable appliance."""

        profiles_file = os.path.join(schema['root_directory'], appliance_schema['cycle_profiles_file'])
        schedule_file = os.path.join(schema['root_directory'], appliance_schema['flexibility_schedule_file'])

        profiles = self._read_dataframe(profiles_file)
        schedule = self._read_dataframe(schedule_file)
        # Sparse requests use global calendar indexes. Keep the catalogue intact:
        # a local loading window can discard current requests in partial episodes
        # and future requests after member re-entry. Activation/audit owns eligibility.

        source_label = f'buildings.{building_name}.deferrable_appliances.{appliance_name}'
        simulation = DeferrableApplianceSimulation.from_dataframes(
            cycle_profiles=profiles,
            flexibility_schedule=schedule,
            source_label=source_label,
        )

        appliance_type = appliance_schema.get('type', 'citylearn.energy_model.DeferrableAppliance')
        appliance_module = '.'.join(appliance_type.split('.')[0:-1])
        appliance_class_name = appliance_type.split('.')[-1]
        appliance_class = getattr(importlib.import_module(appliance_module), appliance_class_name)
        attributes = dict(appliance_schema.get('attributes', {}) or {})
        attributes.setdefault('random_stream_version', schema['random_stream_version'])
        attributes.setdefault('random_stream_key', namespaced_key(
            ('building', building_name, 'deferrable_appliance', appliance_name), schema.get('random_stream_namespace'),
        ))

        appliance = appliance_class(
            deferrable_appliance_simulation=simulation,
            episode_tracker=episode_tracker,
            name=appliance_name,
            seconds_per_time_step=schema['seconds_per_time_step'],
            random_seed=schema['random_seed'],
            **attributes,
        )

        return appliance

    def load_escalator(
        self,
        escalator_name: str,
        building_name: str,
        schema: dict,
        escalator_schema: dict,
        episode_tracker: EpisodeTracker,
        *,
        expected_rows: int,
        window: Optional[MemberWindow],
        time_step_ratio: float,
    ) -> Escalator:
        """Load one aggregate escalator demand series and operating specification."""

        simulation_file = escalator_schema.get('simulation') or escalator_schema.get('simulation_file')
        if not simulation_file:
            raise ValueError(f'buildings.{building_name}.escalators.{escalator_name}.simulation is required.')
        filepath = os.path.join(schema['root_directory'], simulation_file)
        dataframe = self._read_member_timeseries(
            schema,
            filepath,
            expected_rows=expected_rows,
            window=window,
            source_label=f'buildings.{building_name}.escalators.{escalator_name}.simulation',
        )
        source_label = f'buildings.{building_name}.escalators.{escalator_name}'
        simulation = EscalatorSimulation.from_dataframe(dataframe, source_label=source_label)
        self._set_time_step_offset(simulation, schema['simulation_start_time_step'])

        escalator_type = escalator_schema.get('type', 'citylearn.energy_model.Escalator')
        module_name = '.'.join(escalator_type.split('.')[:-1])
        class_name = escalator_type.split('.')[-1]
        constructor = getattr(importlib.import_module(module_name), class_name)
        attributes = dict(escalator_schema.get('attributes', {}) or {})
        attributes.setdefault('random_stream_version', schema['random_stream_version'])
        attributes.setdefault('random_stream_key', namespaced_key(
            ('building', building_name, 'escalator', escalator_name), schema.get('random_stream_namespace'),
        ))
        return constructor(
            escalator_simulation=simulation,
            episode_tracker=episode_tracker,
            name=escalator_name,
            seconds_per_time_step=schema['seconds_per_time_step'],
            time_step_ratio=time_step_ratio,
            random_seed=schema['random_seed'],
            **attributes,
        )

    def load_washing_machine(self, *args, **kwargs):
        raise ValueError(
            "Legacy 'washing_machines' schemas are no longer supported. "
            "Use 'deferrable_appliances' with cycle_profiles_file and flexibility_schedule_file."
        )

    @staticmethod
    def _set_time_step_offset(time_series_data: Any, offset: int):
        """Record the original file index represented by row 0 after windowed loading."""

        setattr(time_series_data, 'time_step_offset', int(offset or 0))

    @staticmethod
    def _file_format(filepath: Union[str, os.PathLike]) -> str:
        suffix = os.path.splitext(str(filepath))[1].lower()
        if suffix in {'.parquet', '.pq', '.parq'}:
            return 'parquet'

        return 'csv'

    def _read_simulation_dataframe(
        self,
        schema: Mapping[str, Any],
        filepath: Union[str, os.PathLike],
        *,
        csv_dtypes: Optional[Mapping[str, Any]] = None,
        require_window: bool = True,
        charger_source: bool = False,
    ) -> pd.DataFrame:
        """Read only the configured simulation window from a CSV or Parquet time series file.

        With `require_window`, a file that ends before `simulation_end_time_step` raises a
        `ValueError` that names the last valid end step, instead of failing with an `IndexError`
        at the last step of the run. Dynamic topology passes `False` for member files, which may
        end early when the member leaves or is never active.
        """

        padding = parse_bool(
            schema.get('terminal_observation_padding', False),
            default=False,
            path='terminal_observation_padding',
        )
        dataframe = self._read_timeseries_dataframe(
            filepath,
            start_time_step=int(schema['simulation_start_time_step']),
            end_time_step=int(schema['simulation_end_time_step']),
            csv_dtypes=csv_dtypes,
            charger_source=charger_source,
        )
        if require_window:
            window_rows = int(schema['simulation_end_time_step']) - int(schema['simulation_start_time_step']) + 1
            if dataframe.empty or len(dataframe) < (window_rows - 1 if padding else window_rows):
                raise self._window_past_data_error(
                    schema, self._timeseries_row_count(filepath), f'{filepath}', padding=bool(padding),
                )

        if not padding:
            return dataframe

        expected_rows = (
            int(schema['simulation_end_time_step'])
            - int(schema['simulation_start_time_step'])
            + 1
        )
        if len(dataframe) == expected_rows:
            return dataframe
        if len(dataframe) != expected_rows - 1 or dataframe.empty:
            raise ValueError(
                'terminal_observation_padding may add exactly one terminal state '
                f'after the available data; expected {expected_rows - 1} source rows '
                f'but read {len(dataframe)} from {filepath}.'
            )

        terminal = dataframe.iloc[-1].copy()
        cleared_columns = set()
        if TRIP_ENERGY_COLUMN in dataframe:
            terminal[TRIP_ENERGY_COLUMN] = np.nan
            cleared_columns.add(TRIP_ENERGY_COLUMN)
        # The padded row is a terminal observation, not an additional physical
        # interval. Its calendar fields describe the next step boundary.
        if {'month', 'hour', 'day_type'}.issubset(dataframe.columns):
            for column, value in self._terminal_calendar(
                dataframe, float(schema.get('seconds_per_time_step', 3600)), schema.get('start_date'),
            ).items():
                terminal[column] = value

        # A vehicle whose countdown reaches one leaves at the boundary after
        # the final controlled interval. Make that transition observable to the
        # KPI layer without inventing a 2024 charging interval.
        if {
            'electric_vehicle_charger_state',
            'electric_vehicle_departure_time',
        }.issubset(dataframe.columns):
            state = pd.to_numeric(
                pd.Series([terminal['electric_vehicle_charger_state']]),
                errors='coerce',
            ).iloc[0]
            departure = pd.to_numeric(
                pd.Series([terminal['electric_vehicle_departure_time']]),
                errors='coerce',
            ).iloc[0]
            if state == 1 and np.isfinite(departure) and 0.0 <= float(departure) <= 1.0:
                terminal['electric_vehicle_charger_state'] = 3
                for column in (
                    'electric_vehicle_session_id',
                    'electric_vehicle_departure_time',
                    'electric_vehicle_required_soc_departure',
                    'electric_vehicle_current_soc',
                ):
                    if column in dataframe.columns:
                        terminal[column] = np.nan
                        cleared_columns.add(column)

        terminal_frame = pd.DataFrame(
            {
                column: (
                    dataframe[column].iloc[:0].reindex([0])
                    if column in cleared_columns
                    else pd.Series([terminal[column]], dtype=dtype)
                )
                for column, dtype in dataframe.dtypes.items()
            }
        )
        result = pd.concat(
            [dataframe, terminal_frame],
            ignore_index=True,
        )
        result.attrs.update(dataframe.attrs)
        result.attrs['padded_rows'] = 1
        return result

    @staticmethod
    def _window_past_data_error(schema: Mapping[str, Any], rows: int, source: str, *, padding: bool) -> ValueError:
        """`ValueError` for a simulation window that ends after the last row of `source`."""

        start = int(schema['simulation_start_time_step'])
        end = int(schema['simulation_end_time_step'])
        rows = int(rows)
        last_end = rows if padding else rows - 1
        padding_note = (
            ' with terminal_observation_padding, which may add exactly one terminal state after the available data'
            if padding else ''
        )
        data = f'{source} has {rows} rows (dataset time steps 0 to {rows - 1})'

        if start > rows - 1:
            return ValueError(
                f'simulation_start_time_step={start} is past the end of the data: {data}, so the last valid '
                f'simulation_start_time_step is {max(rows - 1, 0)} and the last valid simulation_end_time_step '
                f'is {last_end}{padding_note}.'
            )

        return ValueError(
            f'simulation_end_time_step={end} is past the end of the data: {data}, so the last valid '
            f'simulation_end_time_step is {last_end}{padding_note}. The terminal observation of an episode '
            'reads the row at its end time step.'
        )

    @staticmethod
    def _terminal_calendar(dataframe: pd.DataFrame, seconds_per_time_step: float, start_date=None) -> Mapping[str, int]:
        """Calendar fields of the row after the last one, following the file's own conventions.

        The time of day is copied from the row one day earlier, so a file that writes hours 1-24 or 0-23 keeps
        its convention. The weekday is taken from the row one week earlier when it is not a holiday (`day_type`
        8), otherwise it follows the last row. The month advances only when the next row starts a new day and
        the data show the current month has reached its last day.
        """

        import calendar as _calendar

        rows_per_day = max(int(round(86400.0 / max(float(seconds_per_time_step), 1.0))), 1)
        n = len(dataframe)
        last = dataframe.iloc[-1]
        has_minutes = 'minutes' in dataframe.columns
        out = {}

        def clock(row):
            return (int(row['hour']), int(row['minutes']) if has_minutes else 0)

        if n >= rows_per_day:
            same_time = dataframe.iloc[n - rows_per_day]
            out['hour'] = int(same_time['hour'])
            if has_minutes:
                out['minutes'] = int(same_time['minutes'])
        else:
            hours = dataframe['hour'].astype(int)
            first_hour = 1 if int(hours.min()) >= 1 and int(hours.max()) == 24 else 0
            step_minutes = int(round(float(seconds_per_time_step) / 60.0))
            minutes = (int(last['minutes']) if has_minutes else 0) + step_minutes
            hour_increment, minute = divmod(minutes, 60)
            hour = (int(last['hour']) - first_hour + hour_increment) % 24 + first_hour
            out['hour'] = hour
            if has_minutes:
                out['minutes'] = minute

        new_day = (out['hour'], out.get('minutes', 0)) < clock(last)
        weekday = int(last['day_type'])

        if not new_day:
            out['day_type'] = weekday
            out['month'] = int(last['month'])
            return out

        week_earlier = n - 7 * rows_per_day
        if week_earlier >= 0 and 1 <= int(dataframe.iloc[week_earlier]['day_type']) <= 7:
            out['day_type'] = int(dataframe.iloc[week_earlier]['day_type'])
        elif 1 <= weekday <= 7:
            out['day_type'] = weekday % 7 + 1
        else:
            out['day_type'] = weekday

        month = int(last['month'])
        months = dataframe['month'].astype(int).to_numpy()
        run = int(np.argmax(months[::-1] != month)) if np.any(months != month) else None
        out['month'] = month
        if run is not None:
            # The current month started inside the data, so its day count is known.
            days = int(np.ceil(run / rows_per_day))
            year = None
            try:
                year = pd.Timestamp(start_date).year if start_date is not None else None
            except (TypeError, ValueError):
                year = None
            length = _calendar.monthrange(year if year is not None else 2023, month)[1]
            if days >= length:
                out['month'] = month % 12 + 1
        return out

    def _read_timeseries_dataframe(
        self,
        filepath: Union[str, os.PathLike],
        *,
        start_time_step: Optional[int] = None,
        end_time_step: Optional[int] = None,
        csv_dtypes: Optional[Mapping[str, Any]] = None,
        charger_source: bool = False,
    ) -> pd.DataFrame:
        if start_time_step is not None and end_time_step is not None and end_time_step < start_time_step:
            raise ValueError(
                f'end_time_step ({end_time_step}) must be >= start_time_step ({start_time_step}) '
                f'for source={filepath}.'
            )

        start = max(0, int(start_time_step or 0))
        # The row before the window of a charger file shows whether an EV is on its way or connected when the window
        # starts. It is read with the window, because a second read of a long file costs as much as the first.
        rows_before = int(charger_source and start > 0)
        first = int(start_time_step or 0) - rows_before
        if self._file_format(filepath) == 'parquet':
            dataframe = self._read_parquet_timeseries_dataframe(
                filepath,
                start_time_step=first,
                end_time_step=end_time_step,
            )
        else:
            nrows = None if end_time_step is None else int(end_time_step) - first + 1
            if first > 0:
                dataframe = pd.read_csv(filepath, skiprows=range(1, first + 1), nrows=nrows, dtype=csv_dtypes)
            else:
                dataframe = pd.read_csv(filepath, nrows=nrows, dtype=csv_dtypes)

        previous = None
        if rows_before and not dataframe.empty:
            previous = self._charger_row_values(dataframe.iloc[0])
            dataframe = dataframe.iloc[1:].reset_index(drop=True)
            dataframe.attrs['incoming_before_window'] = bool(previous[0] == 2)

        if charger_source and TRIP_ENERGY_COLUMN in dataframe and not dataframe.empty:
            dataframe.attrs['trip_energy_source'] = ChargerTripEnergySource(str(filepath), start, 0, previous)

        return dataframe

    @staticmethod
    def _charger_row_values(row: pd.Series) -> tuple:
        raw_state = pd.to_numeric(row.get('electric_vehicle_charger_state'), errors='coerce')
        state = raw_state if np.isfinite(raw_state) and raw_state >= 0 and raw_state == np.floor(raw_state) else np.nan
        return (
            state,
            row.get('electric_vehicle_id'),
            row.get('electric_vehicle_session_id'),
            np.trunc(pd.to_numeric(row.get('electric_vehicle_departure_time'), errors='coerce')),
        )

    @staticmethod
    def _read_parquet_timeseries_dataframe(
        filepath: Union[str, os.PathLike],
        *,
        start_time_step: Optional[int] = None,
        end_time_step: Optional[int] = None,
        columns: Optional[Sequence[str]] = None,
    ) -> pd.DataFrame:
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError as exc:
            raise ImportError(
                "Reading Parquet CityLearn datasets requires pyarrow, an optional dependency of CityLearn. "
                'Install it with: pip install "citylearn[parquet]", or use CSV files in the schema.'
            ) from exc

        start = 0 if start_time_step is None else max(0, int(start_time_step))
        end = None if end_time_step is None else int(end_time_step)
        parquet_file = pq.ParquetFile(filepath)

        if columns is not None:
            names = set(parquet_file.schema_arrow.names)
            columns = [c for c in columns if c in names]

        if start == 0 and end is None:
            return parquet_file.read(columns=columns).to_pandas()

        batches = []
        row_cursor = 0

        for batch in parquet_file.iter_batches(batch_size=65_536, columns=columns):
            batch_rows = batch.num_rows
            batch_start = row_cursor
            batch_end = row_cursor + batch_rows

            if batch_end <= start:
                row_cursor = batch_end
                continue

            if end is not None and batch_start > end:
                break

            local_start = max(0, start - batch_start)
            local_end = batch_rows if end is None else min(batch_rows, end + 1 - batch_start)

            if local_end > local_start:
                batches.append(batch.slice(local_start, local_end - local_start))

            row_cursor = batch_end

        if len(batches) == 0:
            fields = [field for field in parquet_file.schema_arrow if columns is None or field.name in columns]
            arrays = [pa.array([], type=field.type) for field in fields]
            return pa.Table.from_arrays(arrays, names=[field.name for field in fields]).to_pandas()

        return pa.Table.from_batches(batches).to_pandas()

    @staticmethod
    def _noise_seed(schema, label):
        namespace = schema.get('random_stream_namespace')
        payload = (f"{schema.get('random_seed',0)}:{label}" + ('' if namespace is None else f":{namespace}")).encode()
        return int.from_bytes(hashlib.sha256(payload).digest()[:4], 'big')

    def _read_dataframe(self, filepath: Union[str, os.PathLike]) -> pd.DataFrame:
        if self._file_format(filepath) == 'parquet':
            return self._read_parquet_timeseries_dataframe(filepath)
        return pd.read_csv(filepath)

    def _load_shared_timeseries(
        self,
        constructor: Any,
        *,
        schema: Mapping[str, Any],
        filepath: Union[str, os.PathLike],
        expected_rows: int,
        window: Optional[MemberWindow],
        source_label: str,
        noise_std: float,
    ) -> Any:
        cacheable = float(noise_std or 0.0) == 0.0
        base_cache_key = (
            constructor.__name__,
            os.path.abspath(str(filepath)),
            int(schema['simulation_start_time_step']),
            int(schema['simulation_end_time_step']),
            int(expected_rows),
        )
        full_horizon_cache_key = (*base_cache_key, None)
        window_cache_key = (*base_cache_key, tuple(window) if window is not None else None)

        if cacheable:
            if full_horizon_cache_key in self._shared_timeseries_cache:
                return self._shared_timeseries_cache[full_horizon_cache_key]
            if window_cache_key in self._shared_timeseries_cache:
                return self._shared_timeseries_cache[window_cache_key]

        # A file that covers the whole simulation window is the same for every member window.
        full_horizon_source = window is None or (
            not self._is_member_window_file(schema, filepath, window)
            and self._timeseries_row_count(filepath)
            >= int(schema['simulation_start_time_step']) + int(expected_rows)
        )
        dataframe = self._read_member_timeseries(
            schema,
            filepath,
            expected_rows=expected_rows,
            window=window,
            source_label=source_label,
        )
        time_series = constructor(**self._dataframe_to_constructor_kwargs(dataframe), noise_std=noise_std,
            noise_seed=self._noise_seed(schema, source_label), noise_start_index=schema['simulation_start_time_step'])
        self._set_time_step_offset(time_series, schema['simulation_start_time_step'])

        if cacheable:
            cache_key = full_horizon_cache_key if full_horizon_source else window_cache_key
            self._shared_timeseries_cache[cache_key] = time_series

        return time_series

    @staticmethod
    def _collect_topology_events(schema: Mapping[str, Any]) -> List[Mapping[str, Any]]:
        raw_events = schema.get('topology_events', []) if isinstance(schema, Mapping) else []
        events = [event for event in raw_events if isinstance(event, Mapping)]
        events.sort(
            key=lambda event: (
                int(event.get('time_step', 0)),
                str(event.get('id', '')),
            )
        )
        return events

    @staticmethod
    def _normalize_action_tokens(values: Any) -> List[str]:
        if values is None:
            return []
        if not isinstance(values, (list, tuple, set)):
            values = [values]
        return [str(value) for value in values]

    def _resolve_inactive_actions(
        self,
        index: int,
        building_schema: Mapping[str, Any],
        kwargs: Mapping[str, Any],
    ) -> List[str]:
        inactive_actions_override = kwargs.get('inactive_actions')
        if inactive_actions_override is not None:
            if isinstance(inactive_actions_override, list) and len(inactive_actions_override) > 0 and isinstance(inactive_actions_override[0], list):
                if index < len(inactive_actions_override):
                    inactive_actions_override = inactive_actions_override[index]
                else:
                    inactive_actions_override = []
            return self._normalize_action_tokens(inactive_actions_override)

        inactive_actions_schema = None if building_schema is None else building_schema.get('inactive_actions')
        return self._normalize_action_tokens(inactive_actions_schema)

    @staticmethod
    def _building_has_electrical_storage_asset(building: Building) -> bool:
        battery = getattr(building, 'electrical_storage', None)
        if battery is None:
            return False
        capacity = float(getattr(battery, 'capacity', 0.0) or 0.0)
        nominal_power = float(getattr(battery, 'nominal_power', 0.0) or 0.0)
        return capacity > 0.0 and nominal_power > 0.0

    def _declared_inactive_actions_for_building(self, building: Building) -> Set[str]:
        declared = getattr(building, '_declared_inactive_actions', None)
        if isinstance(declared, (set, list, tuple)):
            return {str(value) for value in declared}

        schema = self.env.schema if isinstance(getattr(self.env, 'schema', None), Mapping) else {}
        building_schema = (schema.get('buildings', {}) or {}).get(getattr(building, 'name', ''), {})
        return set(self._normalize_action_tokens((building_schema or {}).get('inactive_actions')))

    @staticmethod
    def _select_electric_vehicles(
        selection: Optional[List[Union[ElectricVehicle, str, int]]], electric_vehicle_schemas: Mapping[str, Any],
    ) -> Optional[Union[Set[str], List[ElectricVehicle]]]:
        """Resolve the `electric_vehicles` argument of :py:class:`citylearn.citylearn.CityLearnEnv`.

        Returns ``None`` to keep the schema's `include` flags, a set of schema EV names for names or indices
        (an empty set for an empty list) or the list of :py:class:`ElectricVehicle` instances to use as given.
        """

        if selection is None:
            return None

        selection = list(selection)
        names = list(electric_vehicle_schemas.keys())

        if len(selection) == 0:
            return set()

        if all(isinstance(ev, ElectricVehicle) for ev in selection):
            return selection

        if all(isinstance(ev, str) for ev in selection):
            unknown = [ev for ev in selection if ev not in electric_vehicle_schemas]

            if unknown:
                raise ValueError(f'electric_vehicles names not in the schema electric_vehicles_def: {unknown}.')

            return set(selection)

        if all(isinstance(ev, (int, np.integer)) and not isinstance(ev, bool) for ev in selection):
            invalid = [ev for ev in selection if not -len(names) <= int(ev) < len(names)]

            if invalid:
                raise ValueError(
                    f'electric_vehicles indices out of range for {len(names)} schema electric vehicles: {invalid}.'
                )

            return {names[int(ev)] for ev in selection}

        raise ValueError(
            'Unknown electric_vehicles type. Allowed types are citylearn.electric_vehicle.ElectricVehicle, int and str, '
            'not mixed.'
        )

    @staticmethod
    def _validate_unique_charger_ids(buildings: List[Building]) -> None:
        """Reject a charger id that two buildings declare (#402).

        A charger id names the charger's observations and actions, the EV sessions it holds, its
        export files and its raw entity-map key, so it must be unique across the schema. Chargers
        cloned by topology events get their own ids (#394). Deferrable appliance names are scoped
        to their building (entity id ``Building/appliance``) and may repeat; EV names are the keys
        of ``electric_vehicles_def`` and are unique by construction.
        """

        owners: Dict[str, str] = {}

        for building in buildings:
            for charger in getattr(building, 'electric_vehicle_chargers', None) or []:
                charger_id = str(charger.charger_id)

                if charger_id in owners:
                    owner = owners[charger_id]
                    where = f'twice by {owner}' if owner == building.name else f'by both {owner} and {building.name}'
                    raise ValueError(
                        f"Charger id '{charger_id}' is declared {where}. "
                        'Charger ids must be unique across the schema: they name the charger observations, '
                        'actions, EV sessions and export files. Rename one of them, e.g. '
                        f"'{charger_id}' -> '{charger_id}_{building.name}'."
                    )

                owners[charger_id] = building.name

    def _validate_static_action_asset_consistency(self, buildings: List[Building]) -> None:
        inconsistent: List[str] = []
        market_service = getattr(self.env, '_community_market_service', None)
        market_uses_bids = bool(getattr(market_service, 'uses_bids', False))
        expected_bid_actions = set(market_service.action_names()) if market_uses_bids and market_service is not None else set()
        unexpected_market_bids: List[str] = []
        mismatched_market_bids: List[str] = []

        for building in buildings:
            building_actions_meta = getattr(building, 'action_metadata', {}) or {}
            active_bid_actions = {
                str(name)
                for name, active in building_actions_meta.items()
                if bool(active) and str(name).startswith('market_bid_')
            }
            if not market_uses_bids and active_bid_actions:
                unexpected_market_bids.append(str(getattr(building, 'name', '<unknown>')))
            elif market_uses_bids:
                extra_bids = active_bid_actions - expected_bid_actions
                if extra_bids:
                    mismatched_market_bids.append(
                        f"{getattr(building, 'name', '<unknown>')} (unexpected {sorted(extra_bids)}, expected {sorted(expected_bid_actions)})"
                    )

            action_enabled = bool(building_actions_meta.get('electrical_storage', False))
            if not action_enabled:
                continue

            if self._building_has_electrical_storage_asset(building):
                continue

            if 'electrical_storage' in self._declared_inactive_actions_for_building(building):
                continue

            inconsistent.append(str(getattr(building, 'name', '<unknown>')))

        if unexpected_market_bids:
            joined = ', '.join(unexpected_market_bids)
            raise ValueError(
                'Schema/action inconsistency: market_bid_* actions are active for building(s) '
                f'{joined}, but community_market does not use an enabled bid-based mechanism.'
            )

        if mismatched_market_bids:
            joined = '; '.join(mismatched_market_bids)
            raise ValueError(
                f'Schema/action inconsistency: active market_bid_* actions do not match mechanism bid_levels: {joined}.'
            )

        if inconsistent:
            joined = ', '.join(inconsistent)
            raise ValueError(
                'Schema/action inconsistency in static topology: electrical_storage action is active '
                f'for building(s) without electrical_storage asset declaration or positive capacity/power: {joined}. '
                "Fix by declaring electrical_storage for those buildings or adding 'electrical_storage' to each building's inactive_actions."
            )

    def _build_dynamic_member_windows(
        self,
        schema: Mapping[str, Any],
        expected_rows: int,
    ) -> Dict[str, MemberWindow]:
        """Active window of each member, in global dataset time steps.

        A window `(start, end)` holds the global time step of the member's first activation, from the
        `include` flag (0) or its first `add_member` event, and the end of that activation clipped to the
        simulation end, from its first later `remove_member` event. Topology-event time steps are global
        dataset rows, so the windows are global as well; `_read_member_timeseries` places them in the
        simulation window. Members that join again after leaving are recorded in
        `_dynamic_rejoining_members`.
        """

        windows: Dict[str, MemberWindow] = {}
        events = self._collect_topology_events(schema)
        buildings = schema.get('buildings', {}) if isinstance(schema, Mapping) else {}
        simulation_end = int(schema['simulation_start_time_step']) + int(expected_rows)

        for member_id, member_schema in buildings.items():
            include = parse_bool(
                (member_schema or {}).get('include', True),
                default=True,
                path=f'buildings.{member_id}.include',
            )
            active = bool(include)
            activations = [0] if active else []
            first_end = None

            for event in events:
                if event.get('target_member_id') != member_id:
                    continue
                operation = str(event.get('operation', '')).strip().lower()
                time_step = int(event.get('time_step', 0))

                if operation == 'add_member' and not active:
                    active = True
                    activations.append(time_step)
                elif operation == 'remove_member' and active:
                    active = False
                    if first_end is None:
                        first_end = time_step

            if len(activations) == 0:
                continue

            rejoins = len(activations) > 1
            if rejoins:
                self._dynamic_rejoining_members.add(str(member_id))

            start = max(0, int(activations[0]))
            end = simulation_end if first_end is None else min(int(first_end), simulation_end)
            windows[str(member_id)] = MemberWindow(start, max(start, end), rejoins)

        return windows

    def _build_dynamic_charger_windows(
        self,
        schema: Mapping[str, Any],
        member_windows: Mapping[str, MemberWindow],
        expected_rows: int,
    ) -> Dict[Tuple[str, str], MemberWindow]:
        windows: Dict[Tuple[str, str], MemberWindow] = {}
        events = self._collect_topology_events(schema)
        buildings = schema.get('buildings', {}) if isinstance(schema, Mapping) else {}

        for member_id, member_schema in buildings.items():
            member_window = member_windows.get(str(member_id))
            if member_window is None:
                continue

            base_start, base_end, rejoins = member_window
            chargers = (member_schema or {}).get('chargers', {}) or {}

            for charger_id in chargers.keys():
                start, end = int(base_start), int(base_end)

                for event in events:
                    if str(event.get('operation', '')).strip().lower() != 'remove_asset':
                        continue
                    if str(event.get('target_asset_type', '')).strip().lower() != 'charger':
                        continue
                    if event.get('target_member_id') != member_id:
                        continue
                    if event.get('target_asset_id') != charger_id:
                        continue
                    candidate = int(event.get('time_step', 0))
                    if candidate >= start:
                        end = min(end, candidate)
                        break

                windows[(str(member_id), str(charger_id))] = MemberWindow(start, max(start, end), rejoins)

        return windows

    def _read_member_timeseries(
        self,
        schema: Mapping[str, Any],
        filepath: Union[str, os.PathLike],
        *,
        expected_rows: int,
        window: Optional[MemberWindow],
        source_label: str,
        csv_dtypes: Optional[Mapping[str, Any]] = None,
        charger_source: bool = False,
    ) -> pd.DataFrame:
        """Read a member time series and align it with the simulation window.

        Outside dynamic topology, or for a source without a member window, this is the plain
        simulation-window read. In dynamic topology a member source is either:

        - a full-horizon file, with one row per dataset time step (as many rows as the dataset); or
        - a member-window file, shorter than the dataset, whose first row is the member's first
          activation, the time step of its `add_member` event.

        A full-horizon file is sliced to the simulation window like any other file. A member-window
        file is read from the row that corresponds to the later of the activation and the simulation
        start, and placed at that offset of the simulation window; its values are carried backwards
        before the activation and forwards after the member leaves, where the member is inactive. A
        member that joins again after leaving needs a full-horizon file, because a member-window file
        only covers its first activation.
        """

        if not self._dynamic_mode or window is None:
            # In dynamic topology a member that is never active, such as a template for add_asset or
            # add_member events, may have a shorter file; load() checks the window against the dataset.
            return self._read_simulation_dataframe(
                schema, filepath, csv_dtypes=csv_dtypes, require_window=not self._dynamic_mode,
                charger_source=charger_source,
            )

        expected_rows = int(expected_rows)
        simulation_start = int(schema['simulation_start_time_step'])
        join, end, rejoins = window
        join, end = int(join), int(end)

        if not self._is_member_window_file(schema, filepath, window):
            # A member that leaves may have a file that ends early; the dataset length is checked in load().
            dataframe = self._read_simulation_dataframe(
                schema, filepath, csv_dtypes=csv_dtypes, require_window=False,
                charger_source=charger_source,
            )

            if len(dataframe) >= expected_rows:
                dataframe = dataframe.iloc[:expected_rows]
                index = dataframe.index
                if not (
                    isinstance(index, pd.RangeIndex)
                    and int(index.start) == 0
                    and int(index.step) == 1
                ):
                    dataframe = dataframe.reset_index(drop=True)

                return dataframe

            if len(dataframe) == 0:
                raise ValueError(
                    f'{source_label} has no rows in the simulation window in dynamic mode. '
                    f'Provide a full-horizon file or one that starts at the member\'s add_member time step.'
                )

            # A file that starts at row 0 but ends early, such as one for a member that leaves.
            return self._place_member_rows(dataframe, expected_rows=expected_rows, local_start=0)

        if rejoins:
            raise ValueError(
                f'{source_label} is shorter than the dataset, so it is read as starting at the member\'s '
                f'add_member time step ({join}), but the member joins again after leaving. Provide a '
                'full-horizon file, with one row per dataset time step, for a member that rejoins.'
            )

        first = max(join, simulation_start)
        last = min(end, simulation_start + expected_rows)

        if last <= first:
            # The member is never active in this simulation window. Its values are only read for
            # sizing and space estimation, so the nearest row of its file stands in for every step.
            row = 0 if first == join else max(0, self._timeseries_row_count(filepath) - 1)
            dataframe = self._read_timeseries_dataframe(
                filepath, start_time_step=row, end_time_step=row, csv_dtypes=csv_dtypes,
            )
            if len(dataframe) == 0:
                raise ValueError(f'{source_label} has 0 rows in dynamic mode.')

            if charger_source and TRIP_ENERGY_COLUMN in dataframe:
                dataframe[TRIP_ENERGY_COLUMN] = np.nan
            aligned = self._place_member_rows(dataframe, expected_rows=expected_rows, local_start=0)
            aligned.attrs['data_rows'] = (0, -1)
            return aligned

        file_start = first - join
        rows = last - first
        dataframe = self._read_timeseries_dataframe(
            filepath,
            start_time_step=file_start,
            end_time_step=file_start + rows - 1,
            csv_dtypes=csv_dtypes,
            charger_source=charger_source,
        )

        if len(dataframe) == 0:
            raise ValueError(
                f'{source_label} has {self._timeseries_row_count(filepath)} rows. It is shorter than the '
                f'dataset, so its first row is the add_member time step ({join}), but it has no row for the '
                f'first active step {first} of this simulation window. Provide a full-horizon file.'
            )

        if len(dataframe) < rows:
            # As in CityLearn 3.6.0 the last row is carried forward, but no longer silently.
            warnings.warn(
                f'{source_label} has {self._timeseries_row_count(filepath)} rows. It is shorter than the '
                f'dataset, so its first row is the add_member time step ({join}), and it ends before the '
                f'member\'s active steps {first} to {last - 1} of this simulation window: its last row is '
                'repeated for the remaining steps. Provide the missing rows or a full-horizon file.',
                UserWarning,
                stacklevel=2,
            )

        return self._place_member_rows(
            dataframe, expected_rows=expected_rows, local_start=first - simulation_start,
        )

    def _is_member_window_file(
        self,
        schema: Mapping[str, Any],
        filepath: Union[str, os.PathLike],
        window: Optional[MemberWindow],
    ) -> bool:
        """True if a dynamic member source starts at the member's activation instead of dataset row 0."""

        return (
            self._dynamic_mode
            and window is not None
            and int(window[0]) > 0
            and self._timeseries_row_count(filepath) < self._dataset_row_count(schema)
        )

    @staticmethod
    def _place_member_rows(dataframe: pd.DataFrame, *, expected_rows: int, local_start: int) -> pd.DataFrame:
        """Place `dataframe` at `local_start` of a frame of `expected_rows`, carrying values to the edges."""

        local_start = max(0, min(int(local_start), int(expected_rows)))
        rows = min(len(dataframe), int(expected_rows) - local_start)
        aligned = pd.DataFrame(index=np.arange(expected_rows), columns=dataframe.columns)
        aligned.iloc[local_start:local_start + rows, :] = dataframe.iloc[:rows].to_numpy()
        for column in aligned.columns:
            if column == TRIP_ENERGY_COLUMN:
                recorded = dataframe[column].iloc[:rows].reset_index(drop=True)
                recorded.index += local_start
                aligned[column] = recorded.reindex(aligned.index)
            else:
                with pd.option_context('future.no_silent_downcasting', True):
                    aligned[column] = aligned[column].ffill().bfill()
        aligned.attrs['incoming_before_window'] = dataframe.attrs.get('incoming_before_window', False)
        if rows < expected_rows:
            aligned.attrs['data_rows'] = (local_start, local_start + rows - 1)
        source = dataframe.attrs.get('trip_energy_source')
        if source is not None:
            # Validate the original states and IDs beside trip records, before topology alignment fills blanks.
            trip_rows = np.flatnonzero(dataframe[TRIP_ENERGY_COLUMN].iloc[:rows].notna().to_numpy())
            context_rows = np.unique(np.concatenate((trip_rows, trip_rows[trip_rows > 0] - 1)))
            original = {int(row): CityLearnLoadingService._charger_row_values(dataframe.iloc[row]) for row in context_rows}
            aligned.attrs['trip_energy_source'] = source._replace(first_row=local_start, source_rows=original)
        return aligned.reset_index(drop=True)

    def read_columns(
        self, filepath: Union[str, os.PathLike], columns: Sequence[str], rows: Optional[int] = None,
    ) -> pd.DataFrame:
        """Read some columns of a CSV or Parquet file.

        Parameters
        ----------
        filepath : Union[str, os.PathLike]
            Path of the file.
        columns : Sequence[str]
            Names of the columns. Names that the file does not have are left out.
        rows : int, optional
            Number of rows to read from the start of the file. The default is all rows.

        Returns
        -------
        dataframe : pd.DataFrame
            The columns that the file has.
        """

        if self._file_format(filepath) == 'parquet':
            end_time_step = None if rows is None else rows - 1
            return self._read_parquet_timeseries_dataframe(filepath, end_time_step=end_time_step, columns=columns)

        return pd.read_csv(filepath, usecols=lambda c: c in columns, nrows=rows)

    def _charger_soc_units(self, filepath: Union[str, os.PathLike]) -> Dict[str, str]:
        """SOC unit of each SOC column of a charger file, decided from all its rows, cached by path."""

        from citylearn.data import ChargerSimulation

        key = os.path.abspath(str(filepath))

        if key not in self._charger_soc_unit_cache:
            columns = ChargerSimulation._SOC_COLUMNS
            dataframe = self.read_columns(filepath, columns)
            units = {
                c: ChargerSimulation._soc_series_unit(dataframe[c].to_numpy()) for c in columns if c in dataframe.columns
            }

            for column, unit in units.items():
                if unit != 'percent':
                    continue

                fractions = ChargerSimulation._soc_fraction_values_in_percent(dataframe[column].to_numpy())

                if fractions.size > 0:
                    warnings.warn(
                        f"Column {column!r} of {filepath} is read as percent because it has values above 1, "
                        f"but {fractions.size} of its values lie between 0 and 1 (e.g. {fractions[0]:g}), "
                        f"which become {fractions[0] / 100.0:g}. If the column holds fractions, fix the values "
                        "above 1 or set the charger's soc_unit to 'fraction'.",
                        UserWarning,
                        stacklevel=2,
                    )

            self._charger_soc_unit_cache[key] = units

        return self._charger_soc_unit_cache[key]

    def _timeseries_row_count(self, filepath: Union[str, os.PathLike]) -> int:
        """Number of data rows in a CSV or Parquet time series file, cached by path."""

        key = os.path.abspath(str(filepath))

        if key not in self._timeseries_row_counts:
            if self._file_format(filepath) == 'parquet':
                import pyarrow.parquet as pq

                count = int(pq.ParquetFile(filepath).metadata.num_rows)

            else:
                count = 0
                last = b''

                with open(filepath, 'rb') as f:
                    for chunk in iter(lambda: f.read(1 << 20), b''):
                        count += chunk.count(b'\n')
                        last = chunk

                # Count a last line without a trailing newline, then drop the header.
                if last and not last.endswith(b'\n'):
                    count += 1

                count = max(0, count - 1)

            self._timeseries_row_counts[key] = count

        return self._timeseries_row_counts[key]

    def _validate_dynamic_simulation_window(self, schema: Mapping[str, Any]):
        """Reject a dynamic-topology simulation window that ends after the dataset.

        Member files may end early in dynamic topology, so the window is checked against the
        dataset length (the longest building energy simulation file) instead of each file.
        """

        padding = bool(parse_bool(
            schema.get('terminal_observation_padding', False),
            default=False,
            path='terminal_observation_padding',
        ))
        rows = self._dataset_row_count(schema)
        start = int(schema['simulation_start_time_step'])
        end = int(schema['simulation_end_time_step'])

        if start > rows - 1 or end > (rows if padding else rows - 1):
            raise self._window_past_data_error(
                schema, rows, 'the dataset (longest building energy_simulation file)', padding=padding,
            )

    def _find_export_calendar_source(
        self, schema: Mapping[str, Any], names: Sequence[str],
    ) -> Optional[ExportCalendarSource]:
        """Return the building that gives the exported timestamps: the first of the loaded buildings `names`.

        With dynamic topology, a file can be shorter than the dataset, for example that of a member that joins later.
        The first building of the schema whose file has a row for every time step is then used, loaded or not.
        `Building` objects are not in `names` and have no file, so the result is None for them.
        """

        def source(name: str) -> ExportCalendarSource:
            filename = (schema['buildings'][name] or {}).get('energy_simulation') or ''
            filepath = os.path.join(schema['root_directory'], filename)
            is_local = os.path.isfile(filepath)
            # The line breaks of a compressed file do not show its number of rows.
            is_counted = is_local and (self._file_format(filepath) == 'parquet' or filepath.lower().endswith('.csv'))
            # The working directory can change before the file is read. A URL stays as it is.
            return ExportCalendarSource(
                name, filename, os.path.abspath(filepath) if is_local else filepath,
                self._timeseries_row_count(filepath) if is_counted else None,
            )

        if not names:
            return None

        if not self._dynamic_mode:
            return source(names[0])

        rows = self._dataset_row_count(schema)
        candidates = map(source, schema['buildings'])
        return next(
            (s for s in candidates if os.path.isfile(s.filepath) and self._timeseries_row_count(s.filepath) >= rows),
            None,
        )

    def _dataset_row_count(self, schema: Mapping[str, Any]) -> int:
        """Number of dataset time steps: the longest building energy simulation file of the schema."""

        if self._dynamic_dataset_rows is None:
            counts = []

            for member_schema in (schema.get('buildings', {}) or {}).values():
                filename = (member_schema or {}).get('energy_simulation')
                if not filename:
                    continue
                filepath = os.path.join(schema['root_directory'], filename)
                if os.path.isfile(filepath):
                    counts.append(self._timeseries_row_count(filepath))

            self._dynamic_dataset_rows = max(counts) if counts else int(schema['simulation_end_time_step']) + 1

        return self._dynamic_dataset_rows
