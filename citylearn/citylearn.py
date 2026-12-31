# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

from array import array
from collections import defaultdict
from copy import deepcopy
from enum import Enum
import importlib
import logging
import warnings
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, List, Mapping, Tuple, Union
from gymnasium import Env, spaces
import datetime
import difflib
import numpy as np
import pandas as pd
from citylearn import random_streams
from citylearn.base import Environment, EpisodeTracker
from citylearn.building import Building, DynamicsBuilding
from citylearn.cost_function import CostFunction as CostFunction
from citylearn.data import (
    _parse_env_bool,
    CarbonIntensity as CarbonIntensity,
    ChargerSimulation as ChargerSimulation,
    DataSet,
    EnergySimulation,
    LogisticRegressionOccupantParameters as LogisticRegressionOccupantParameters,
    OfflineDataError,
    Pricing as Pricing,
    Weather as Weather,
)
from citylearn.electric_vehicle import ElectricVehicle
from citylearn.energy_model import Battery as Battery, DeferrableAppliance, PV as PV
from citylearn.exporter import EpisodeExporter
from citylearn.internal.market_history import MarketSettlementHistory
from citylearn.internal.kpi import CityLearnKPIService
from citylearn.internal.kpi_population import ActivePopulation
from citylearn.internal.loading import CityLearnLoadingService
from citylearn.internal.baseline import BaselineEVChargingSource, CityLearnBusinessAsUsualBaselineService
from citylearn.internal.physics_invariants import CityLearnPhysicsInvariantService
from citylearn.internal.provenance import CityLearnProvenanceService
from citylearn.internal.runtime import CityLearnRuntimeService
from citylearn.internal.entity_interface import CityLearnEntityInterfaceService
from citylearn.internal.histories import RowHistory, ScalarHistory, default_history
from citylearn.internal.topology import CityLearnTopologyService
from citylearn.internal.demand_response import CityLearnDemandResponseService
from citylearn.internal.robustness import CityLearnRobustnessService
from citylearn.internal.mobility import CityLearnMobilityService, is_external_schedule
from citylearn.mobility import MobilityInterface, MobilityProvider
from citylearn.utilities import parse_bool
from citylearn.reward_function import (
    MultiBuildingRewardFunction as MultiBuildingRewardFunction,
    RewardFunction,
)
from citylearn.utilities import FileHandler

if TYPE_CHECKING:
    from citylearn.agents.base import Agent

LOGGER = logging.getLogger(__name__)
logging.getLogger('matplotlib.font_manager').disabled = True
logging.getLogger('matplotlib.pyplot').disabled = True

class EvaluationCondition(Enum):
    """Evaluation conditions.
    
    Used in `citylearn.CityLearnEnv.calculate` method.
    """

    # general (soft private): building blocks for the values below, not conditions themselves
    _ignore_ = ['_DEFAULT', '_STORAGE_SUFFIX', '_PARTIAL_LOAD_SUFFIX', '_PV_SUFFIX']
    _DEFAULT = ''
    _STORAGE_SUFFIX = '_without_storage'
    _PARTIAL_LOAD_SUFFIX = '_and_partial_load'
    _PV_SUFFIX = '_and_pv'

    # Building type
    WITH_STORAGE_AND_PV = _DEFAULT
    WITHOUT_STORAGE_BUT_WITH_PV = _STORAGE_SUFFIX
    WITHOUT_STORAGE_AND_PV = WITHOUT_STORAGE_BUT_WITH_PV +_PV_SUFFIX

    # DynamicsBuilding type
    WITH_STORAGE_AND_PARTIAL_LOAD_AND_PV = WITH_STORAGE_AND_PV
    WITHOUT_STORAGE_BUT_WITH_PARTIAL_LOAD_AND_PV = WITHOUT_STORAGE_BUT_WITH_PV
    WITHOUT_STORAGE_AND_PARTIAL_LOAD_BUT_WITH_PV = WITHOUT_STORAGE_BUT_WITH_PARTIAL_LOAD_AND_PV + _PARTIAL_LOAD_SUFFIX
    WITHOUT_STORAGE_AND_PARTIAL_LOAD_AND_PV = WITHOUT_STORAGE_AND_PARTIAL_LOAD_BUT_WITH_PV + _PV_SUFFIX


class CityLearnEnv(Environment, Env):
    r"""CityLearn environment: a Gymnasium environment that simulates a community of buildings.

    Each step applies the controller's actions to the buildings' storage, EV chargers and flexible
    loads for one control interval and returns the next observations and rewards. After an episode,
    :py:meth:`evaluate_v2` returns the KPI table and :py:meth:`scorecard` its default selection.

    Parameters
    ----------
    schema: Union[str, Path, Mapping[str, Any]]
        Name of CityLearn data set, filepath to JSON representation or :code:`dict` object of a CityLearn schema.
        Call :py:meth:`citylearn.data.DataSet.get_dataset_names` for the list of public CityLearn data sets.
    root_directory: Union[str, Path]
        Absolute path to directory that contains the data files including the schema.
    buildings: Union[List[Building], List[str], List[int]], optional
        Buildings to include in environment. If list of :code:`citylearn.building.Building` is provided, will override :code:`buildings` definition in schema.
        If list of :str: is provided will include only schema :code:`buildings` keys that are contained in provided list of :code:`str`.
        If list of :int: is provided will include only schema :code:`buildings` whose index is contained in provided list of :code:`int`.
    electric_vehicles: Union[List[ElectricVehicle], List[str], List[int]], optional
        Electric vehicles to include, selected from the schema's :code:`electric_vehicles_def` in the same way as
        :code:`buildings`: instances, names or indices. Names and indices override the schema's :code:`include` flags,
        an empty list loads no EV, and an unknown name or out-of-range index raises :code:`ValueError`.
        Defaults to the EVs whose :code:`include` flag is true.
    simulation_start_time_step: int, optional
        First row that is loaded from the data files. The arrival SOC of an EV that connects at the start can come
        from an earlier row of its charger file.
    simulation_end_time_step: int, optional
        Time step to end reading from data files contents.
    episode_time_steps: Union[int, List[Tuple[int, int]]], optional
        If type is `int`, it is the number of time steps in an episode. If type is `List[Tuple[int, int]]]` is provided, 
        it is a list of episode start and end time steps between `simulation_start_time_step` and `simulation_end_time_step`. 
        Defaults to (`simulation_end_time_step` - `simulation_start_time_step`) + 1. An episode of N time steps
        (states) executes N - 1 control steps. `rolling_episode_split` is ignored when `episode_time_steps` is a list.
        A list outside the simulation window raises `ValueError`. When `simulation_start_time_step` or
        `simulation_end_time_step` narrows the window and this argument is not given, the schema's list is clipped
        to the window and its episodes without an interval inside the window are dropped.
    rolling_episode_split: bool, default: False
        True if episode sequences are split such that each time step is a candidate for `episode_start_time_step` otherwise, False to split episodes in steps of `episode_time_steps`.
    random_episode_split: bool, default: False
        True if episode splits are to be selected at random during training otherwise, False to select sequentially.
    time_step_ratio_mode: str, default: 'reject'
        What to do when `seconds_per_time_step` differs from the dataset step, i.e. `time_step_ratio` != 1. CityLearn
        does not resample the data: each control step reads one data row. `'reject'` raises a `ValueError`, so
        that a run never simulates distorted time. `'compress'` keeps the CityLearn 3.6.0 behaviour: each control
        step still reads one row, so the calendar, prices and EV schedules advance one row per step, while
        energies are scaled by the ratio. Can also be set with the schema key of the same name.
    episode_split_boundary: str, default: 'shared'
        How consecutive (non-rolling) splits of an integer `episode_time_steps` meet. An episode of N data rows executes
        N - 1 control steps, because its last row is only the terminal observation. `'shared'` advances consecutive episodes
        by N - 1 rows, so the terminal row of one episode is the first row of the next and every interval is simulated
        (N must be at least 2). `'disjoint'` advances them by N rows, as CityLearn 3.6.0 and earlier did, so the interval
        between two consecutive episodes is never simulated. Can also be set with the schema key of the same name. Rolling
        and explicit list splits are not affected.
    ev_soc_carryover: bool, default: False
        Start each EV of an episode from its SOC at the end of the previous episode, when the new episode continues
        it in time: it starts on the previous episode's last row (`'shared'`) or on the row after it (`'disjoint'`),
        and the previous episode ran to its end. Sequential splits carry, and an explicit list of `episode_time_steps`
        carries when a window starts exactly there. Random and rolling splits never carry, even when a pick happens
        to follow the previous episode, and the env warns once that the setting has no effect. Only the session
        connected across the boundary keeps its charge, at the new episode's first step; every later arrival takes
        the schedule SOC, and an arrival without one keeps the EV's simulated SOC, as in one run. The first episode uses the schedule SOC, as when the setting is off. Only the EV SOC is carried: batteries, thermal storage and indoor temperatures still
        start every episode from their initial state. Off, episodes are independent; on, an episode that continues the
        previous one depends on what the previous controller did. Can also be set with the schema key of the same name.
    seconds_per_time_step: float
        Number of seconds in 1 `time_step` and must be set to >= 1. It must equal the dataset step unless
        `time_step_ratio_mode='compress'`.
    time_step_ratio: int, optional
        Ratio of the control step to the dataset step. It is inferred from the data; a value passed here must
        match the inferred ratio, otherwise a `ValueError` is raised.
    reward_function: Union[RewardFunction, str], optional
        Reward function class instance or path to function class e.g. 'citylearn.reward_function.IndependentSACReward'.
        If provided, will override :code:`reward_function` definition in schema.
    reward_function_kwargs: Mapping[str, Any], optional
        Parameters to be parsed to :py:attr:`reward_function` at intialization.
    central_agent: bool, optional
        Expect 1 central agent to control all buildings.
    shared_observations: List[str], optional
        Names of common observations across all buildings i.e. observations that have the same value irrespective of the building.
    active_observations: Union[List[str], List[List[str]]], optional
        List of observations to be made available in the buildings. Can be specified for all buildings in a :code:`List[str]` or for  
        each building independently in a :code:`List[List[str]]`. Will override the observations defined in the :code:`schema`.
    inactive_observations: Union[List[str], List[List[str]]], optional
        List of observations to be made unavailable in the buildings. Can be specified for all buildings in a :code:`List[str]` or for  
        each building independently in a :code:`List[List[str]]`. Will override the observations defined in the :code:`schema`.
    active_actions: Union[List[str], List[List[str]]], optional
        List of actions to be made available in the buildings. Can be specified for all buildings in a :code:`List[str]` or for  
        each building independently in a :code:`List[List[str]]`. Will override the actions defined in the :code:`schema`.
    inactive_actions: Union[List[str], List[List[str]]], optional
        List of actions to be made unavailable in the buildings. Can be specified for all buildings in a :code:`List[str]` or for  
        each building independently in a :code:`List[List[str]]`. Will override the actions defined in the :code:`schema`.
    simulate_power_outage: Union[bool, List[bool]]
        Whether to simulate power outages. Can be specified for all buildings as single :code:`bool` or for  
        each building independently in a :code:`List[bool]`. Will override power outage defined in the :code:`schema`.
    solar_generation: Union[bool, List[bool]]
        Whether to allow solar generation. Can be specified for all buildings as single :code:`bool` or for  
        each building independently in a :code:`List[bool]`. Will override :code:`pv` defined in the :code:`schema`.
    random_seed: int, optional
        Pseudorandom number generator seed for repeatable results.
    random_stream_version: str, optional
        Keyword argument. How the random streams for unspecified device parameters, away-from-charger EV
        state of charge, occupant set-point interactions and stochastic power outages are derived from
        `random_seed`: ``'v2'``, the only version, derives one independent stream per purpose, object and
        episode with :class:`numpy.random.SeedSequence`. Version ``'v1'`` was removed in CityLearn 3.8.1.
        Overrides ``random_stream_version`` in the schema. Agents built on the environment use the same
        streams. See :py:mod:`citylearn.random_streams`.
    random_stream_namespace: str, optional
        Keyword argument, constructor only. Adds the namespace to the key of every random stream derived from
        `random_seed`, so two environments with the same seed and the same building and EV names draw
        independent values. :class:`~citylearn.multi_community.MultiCommunityEnv` sets it to each community's
        ``community_id``. Defaults to none, which leaves the streams unchanged. It does not change the episode split.
    offline: bool, optional
        If True, disables all network fallbacks for datasets and misc sizing data. Initialization fails with a clear
        error when required files are not available locally. Defaults to the ``CITYLEARN_OFFLINE`` environment
        variable, read at initialization, or False when it is unset.
    interface: str, optional
        Observation and action contract: ``'flat'`` (default) returns one vector per agent; ``'entity'`` returns
        tables of buildings, chargers, EVs and other assets with their edges. Overrides the schema key.
        See the flat and entity interfaces guide.
    topology_mode: str, optional
        ``'static'`` (default) keeps the members and assets of the schema for the whole episode; ``'dynamic'``
        applies the schema's ``topology_events`` (members and assets joining or leaving) and requires
        ``interface='entity'``. Overrides the schema key.
    start_date: Union[str, datetime.date], optional
        Date of global row 0 in rendered and exported timestamps, e.g. ``'2024-01-01'``; the time of day comes
        from the dataset's ``hour``, ``minutes`` and ``seconds`` columns. Defaults to the schema's ``start_date``,
        else to the date that the ``month`` and ``day_type`` columns give. It does not change the simulation.
    mobility_provider: citylearn.mobility.MobilityProvider, optional
        Supplies the EV connection schedule of external chargers during the episode.

    Other Parameters
    ----------------
    render_directory: Union[str, Path], optional
        Base directory where rendering and export artifacts are stored. Relative paths are resolved from the current working directory.
    render_directory_name: str, optional
        Folder name created in the current working directory for rendering and export artifacts when ``render_directory`` is not provided.
        Defaults to ``render_logs``.
    render_session_name: str, optional
        Name of the subfolder created under ``render_directory``/``render_directory_name`` for export artifacts. When omitted,
        a timestamp is used.
    render: bool, optional
        Legacy render switch. Prefer `render_mode`.
    render_file_format: str, optional
        Format of rendered and exported series: ``'csv'`` (default) or ``'parquet'``, which needs ``pyarrow``.
    render_chunk_size: int, optional
        Number of rows buffered before a rendered file is written. Defaults to 100,000 for CSV and 50,000 for Parquet.
    render_mode: str, optional
        Rendering strategy. Accepted values are ``'none'`` (default), ``'during'`` for streaming exports each step, and
        ``'end'`` for exports performed at episode completion while still allowing manual snapshots via :meth:`render`.
    export_kpis_on_episode_end: bool, optional
        Whether to automatically export ``exported_kpis.csv`` when an episode terminates.
        If not provided, defaults to the effective rendering setting (enabled when rendering is enabled).
    export_only_final_episode: bool, optional
        Whether automatic exports should run only on the final planned episode. Defaults to ``True``.
    ev_departure_within_tolerance: float, optional
        Symmetric SOC target accuracy tolerance used by EV departure within-tolerance KPIs. Defaults to ``0.05``.
    ev_departure_service_tolerance: float, optional
        Lower SOC service tolerance used by EV departure minimum-acceptable KPIs. Defaults to ``0.05``.
    business_as_usual_ev_charge_target: str, optional
        EV charging of the native BAU reference built by ``evaluate_v2()``: ``'full'`` charges to 100%,
        ``'requested'`` to the user's requested departure SOC. Defaults to the schema value, else ``'full'``.
    physics_version: int, optional
        Physics definitions: ``2``, the only version (version ``1`` was removed in CityLearn 3.8.1). Overrides the
        schema key. See the schema reference guide.
    baseline_version: int, optional
        Definition of the default KPI baseline (the ``*_without_storage`` series) and of the native BAU HVAC: version
        ``2`` removes the battery, the thermal storage and the EV charging of the controlled run, and adds back the
        EV charging of the native BAU with the ``'full'`` target, so it is the same for every controller and has no V2G;
        its native BAU also runs the HVAC so that it delivers the dataset's own heating and cooling demand. ``2`` is
        the only version (version ``1`` was removed in CityLearn 3.8.1). Overrides the schema key. See the baselines
        and KPI reference guides.
    debug_timing: bool, optional
        Log runtime timings. Defaults to the schema value, else ``False``.
    check_observation_limits: bool, optional
        Check observations against their estimated bounds. Defaults to the schema value, else ``False``.
    physics_invariant_checks: bool, optional
        Check physical invariants at runtime. Defaults to the schema value, else ``False``.
    metrics_log_interval: int, optional
        Log runtime metrics every this many steps; ``0`` (default) disables them.
    energy_provenance: bool, optional
        Whether to keep the per-step electricity provenance ledger (``*_energy_provenance_*`` KPIs and
        provenance audits). Defaults to ``True``. Disabling it does not change any simulated quantity and
        makes ``step()`` substantially faster, e.g. for training runs that do not report provenance KPIs.
    district_electrical_service: Mapping[str, Any], optional
        Opt-in shared feeder monitoring configuration, e.g.
        ``{"enabled": True, "limits": {"import_kw": 50.0, "export_kw": 20.0}}``. Measures and reports settled
        district import and export exceedances without curtailing or altering device dispatch. Either ``import_kw``
        or ``export_kw`` may be omitted or ``None`` (unmonitored in that direction), or set to a non-negative scalar
        or dataset-step-0 anchored sequence in [kW]. Defaults to the schema value, else disabled.
    evaluation_window: Union[bool, Mapping[str, Any]], optional
        Opt-in recurring local evaluation window for ``evaluate_v2()`` and KPI exports. Disabled by default.
        Pass ``True`` or ``{'enabled': True}`` to use the ``16:00:00`` to ``19:00:00`` starter window in the
        scenario's local time, or pass ``{'enabled': True, 'start': 'HH:MM', 'end': 'HH:MM', 'timezone': ...}``
        to override the bounds (including sub-hour boundaries and midnight wrap when ``start > end``). Overrides
        ``evaluation_window`` in the schema.
    **kwargs : dict
        Only the options listed above are accepted; any other keyword argument raises a `TypeError` that suggests
        the closest valid name.

    Notes
    -----
    Parameters passed to `citylearn.citylearn.CityLearnEnv.__init__` that are also defined in `schema` will override their `schema` definition.
    """

    DEFAULT_RENDER_START_DATE = datetime.date(2024, 1, 1)
    TIME_STEP_RATIO_MODES = ('reject', 'compress')
    # Options accepted through **kwargs in addition to the named parameters (used for suggestions).
    _KNOWN_CONSTRUCTOR_OPTIONS = (
        'render_directory', 'render_directory_name', 'render', 'render_file_format', 'render_chunk_size',
        'export_only_final_episode', 'export_kpis_on_episode_end', 'debug_timing', 'check_observation_limits',
        'physics_invariant_checks', 'energy_provenance', 'metrics_log_interval', 'ev_departure_within_tolerance',
        'ev_departure_service_tolerance', 'business_as_usual_ev_charge_target', 'render_mode', 'render_session_name',
        'root_directory', 'buildings', 'electric_vehicles', 'simulation_start_time_step', 'simulation_end_time_step',
        'episode_time_steps', 'rolling_episode_split', 'random_episode_split', 'seconds_per_time_step',
        'reward_function', 'reward_function_kwargs', 'central_agent', 'shared_observations', 'active_observations',
        'inactive_observations', 'active_actions', 'inactive_actions', 'simulate_power_outage', 'solar_generation',
        'random_seed', 'offline', 'time_step_ratio', 'interface', 'topology_mode', 'start_date',
        'episode_split_boundary', 'time_step_ratio_mode', 'random_stream_version', 'physics_version', 'evaluation_window',
        'district_electrical_service',
        'baseline_version', 'ev_soc_carryover', 'random_stream_namespace', 'mobility_provider',
    )

    def __init__(self,
        schema: Union[str, Path, Mapping[str, Any]], root_directory: Union[str, Path] = None, buildings: Union[List[Building], List[str], List[int]] = None,
        electric_vehicles: Union[List[ElectricVehicle], List[str], List[int]] = None,
        simulation_start_time_step: int = None, simulation_end_time_step: int = None, episode_time_steps: Union[int, List[Tuple[int, int]]] = None, rolling_episode_split: bool = None,
        random_episode_split: bool = None, seconds_per_time_step: float = None, reward_function: Union[RewardFunction, str] = None, reward_function_kwargs: Mapping[str, Any] = None,
        central_agent: bool = None, shared_observations: List[str] = None, active_observations: Union[List[str], List[List[str]]] = None,
        inactive_observations: Union[List[str], List[List[str]]] = None, active_actions: Union[List[str], List[List[str]]] = None,
        inactive_actions: Union[List[str], List[List[str]]] = None, simulate_power_outage: bool = None, solar_generation: bool = None, random_seed: int = None, offline: bool = None, time_step_ratio: int = None,
        interface: str = None,
        topology_mode: str = None,
        start_date: Union[str, datetime.date] = None, render_session_name: str = None, render_mode: str = 'none',
        export_kpis_on_episode_end: bool = None, mobility_provider: MobilityProvider = None, **kwargs: Any
    ):
        episode_split_boundary = kwargs.pop('episode_split_boundary', None)
        ev_soc_carryover = kwargs.pop('ev_soc_carryover', None)
        time_step_ratio_mode = kwargs.pop('time_step_ratio_mode', None)
        render_directory = kwargs.pop('render_directory', None)
        render_directory_name = kwargs.pop('render_directory_name', 'render_logs')
        render_flag = kwargs.pop('render', None)
        render_file_format = kwargs.pop('render_file_format', None)
        render_chunk_size = kwargs.pop('render_chunk_size', None)
        export_only_final_episode = kwargs.pop('export_only_final_episode', None)
        kw_export_kpis_on_episode_end = kwargs.pop('export_kpis_on_episode_end', None)
        if kw_export_kpis_on_episode_end is not None and export_kpis_on_episode_end is None:
            export_kpis_on_episode_end = kw_export_kpis_on_episode_end
        debug_timing = kwargs.pop('debug_timing', None)
        check_observation_limits = kwargs.pop('check_observation_limits', None)
        physics_invariant_checks = kwargs.pop('physics_invariant_checks', None)
        physics_version = kwargs.pop('physics_version', None)
        baseline_version = kwargs.pop('baseline_version', None)
        energy_provenance = kwargs.pop('energy_provenance', None)
        metrics_log_interval = kwargs.pop('metrics_log_interval', None)
        ev_departure_within_tolerance = kwargs.pop('ev_departure_within_tolerance', None)
        ev_departure_service_tolerance = kwargs.pop('ev_departure_service_tolerance', None)
        business_as_usual_ev_charge_target = kwargs.pop('business_as_usual_ev_charge_target', None)
        random_stream_version = kwargs.pop('random_stream_version', None)
        random_stream_namespace = random_streams.parse_random_stream_namespace(kwargs.pop('random_stream_namespace', None))
        district_electrical_service = kwargs.pop('district_electrical_service', None)
        evaluation_window = kwargs.pop('evaluation_window', None)
        kw_render_mode = kwargs.pop('render_mode', None)
        requested_render_mode = render_mode if kw_render_mode is None else kw_render_mode
        requested_render_mode = 'none' if requested_render_mode is None else str(requested_render_mode).lower()
        kw_render_session_name = kwargs.pop('render_session_name', None)
        if kw_render_session_name is not None:
            render_session_name = kw_render_session_name if render_session_name is None else render_session_name
        if kwargs:
            # A misspelled option (e.g. physics_invariants_checks) used to be ignored silently.
            known = self._KNOWN_CONSTRUCTOR_OPTIONS
            details = []
            for name in sorted(kwargs):
                match = difflib.get_close_matches(name, known, n=1)
                details.append(f"'{name}'" + (f" (did you mean '{match[0]}'?)" if match else ''))
            raise TypeError(f"CityLearnEnv got unexpected keyword argument(s): {', '.join(details)}.")
        self.offline = offline
        self.schema = schema
        self.root_directory = root_directory if root_directory is not None else (
            self.schema.get('root_directory') if isinstance(self.schema, dict) else None
        )
        self.time_step_ratio_mode = (
            self.schema.get('time_step_ratio_mode') if isinstance(self.schema, dict) and time_step_ratio_mode is None
            else time_step_ratio_mode
        )
        schema_interface = self.schema.get('interface') if isinstance(self.schema, dict) else None
        self.interface = interface if interface is not None else schema_interface
        schema_topology_mode = self.schema.get('topology_mode') if isinstance(self.schema, dict) else None
        self.topology_mode = topology_mode if topology_mode is not None else schema_topology_mode
        from citylearn.market import CityLearnCommunityMarketService
        self.community_market_enabled = False
        self.community_market_type = None
        self.community_market_sell_ratio = 0.8
        self.community_market_grid_export_price = 0.0
        self.community_market_import_member_weights: Mapping[str, float] = {}
        self.community_market_kpi_local_traded_enabled = True
        self.community_market_kpi_self_consumption_enabled = True
        self._last_community_market_settlement = []
        self._community_market_settlement_history = MarketSettlementHistory()
        self._community_market_service = CityLearnCommunityMarketService(self)
        self._configure_community_market()
        from citylearn.internal.electrical_limits import (
            parse_district_electrical_service_config,
            serialize_district_electrical_service_config,
            validate_district_feeder_schedule_bounds,
        )
        raw_district_service = (
            self.schema.get('district_electrical_service')
            if isinstance(self.schema, dict) and district_electrical_service is None
            else district_electrical_service
        )
        self._district_electrical_service_config = deepcopy(raw_district_service) if raw_district_service is not None else None
        self._district_electrical_service_parsed = parse_district_electrical_service_config(raw_district_service)
        self._district_electrical_service_effective = serialize_district_electrical_service_config(self._district_electrical_service_parsed)
        self.district_electrical_service_enabled = bool(self._district_electrical_service_parsed['enabled'])
        self._feeder_import_exceedance_kw = None
        self._feeder_export_exceedance_kw = None
        self._feeder_recorded_length = 0
        schema_start_date = self.schema.get('start_date') if isinstance(self.schema, dict) else None
        schema_render_mode = self.schema.get('render_mode') if isinstance(self.schema, dict) else None
        schema_render_file_format = self.schema.get('render_file_format') if isinstance(self.schema, dict) else None
        schema_render_chunk_size = self.schema.get('render_chunk_size') if isinstance(self.schema, dict) else None
        schema_export_kpis = self.schema.get('export_kpis_on_episode_end') if isinstance(self.schema, dict) else None
        schema_export_only_final_episode = self.schema.get('export_only_final_episode') if isinstance(self.schema, dict) else None
        if schema_export_kpis is not None and export_kpis_on_episode_end is None:
            export_kpis_on_episode_end = parse_bool(
                schema_export_kpis,
                default=False,
                path='export_kpis_on_episode_end',
            )
        if schema_export_only_final_episode is not None and export_only_final_episode is None:
            export_only_final_episode = parse_bool(
                schema_export_only_final_episode,
                default=True,
                path='export_only_final_episode',
            )
        if schema_render_mode is not None:
            requested_render_mode = str(schema_render_mode).lower()
        if requested_render_mode not in {'none', 'during', 'end'}:
            raise ValueError("render_mode must be one of {'none', 'during', 'end'}.")
        self.render_mode = requested_render_mode
        requested_render_file_format = render_file_format if render_file_format is not None else schema_render_file_format
        requested_render_file_format = 'csv' if requested_render_file_format is None else str(requested_render_file_format).strip().lower()
        if requested_render_file_format not in {'csv', 'parquet'}:
            raise ValueError("render_file_format must be one of {'csv', 'parquet'}.")
        self.render_file_format = requested_render_file_format
        requested_render_chunk_size = render_chunk_size if render_chunk_size is not None else schema_render_chunk_size
        if requested_render_chunk_size is None:
            requested_render_chunk_size = 50_000 if requested_render_file_format == 'parquet' else 100_000
        self.render_chunk_size = max(int(requested_render_chunk_size), 1)
        self._buffer_render = False
        self._defer_render_flush = False
        self._render_buffer = defaultdict(list)
        self._episode_exporter = EpisodeExporter(self)
        self.debug_timing = parse_bool(
            self.schema.get('debug_timing', False) if debug_timing is None else debug_timing,
            default=False,
            path='debug_timing',
        )
        self.check_observation_limits = parse_bool(
            self.schema.get('check_observation_limits', False) if check_observation_limits is None else check_observation_limits,
            default=False,
            path='check_observation_limits',
        )
        self.physics_invariant_checks = parse_bool(
            self.schema.get('physics_invariant_checks', False) if physics_invariant_checks is None else physics_invariant_checks,
            default=False,
            path='physics_invariant_checks',
        )
        from citylearn.internal.physics_version import resolve_physics_version
        self.physics_version = resolve_physics_version(
            self.schema.get('physics_version') if physics_version is None else physics_version,
        )
        from citylearn.internal.baseline_version import resolve_baseline_version
        self._baseline_version = resolve_baseline_version(
            self.schema.get('baseline_version') if baseline_version is None else baseline_version,
        )
        self.energy_provenance = parse_bool(
            self.schema.get('energy_provenance', True) if energy_provenance is None else energy_provenance,
            default=True,
            path='energy_provenance',
        )
        self.metrics_log_interval = int(self.schema.get('metrics_log_interval', 0) if metrics_log_interval is None else metrics_log_interval)
        self.ev_departure_within_tolerance = self._parse_non_negative_float(
            self.schema.get('ev_departure_within_tolerance', CityLearnKPIService.EV_DEPARTURE_WITHIN_TOLERANCE_DEFAULT)
            if ev_departure_within_tolerance is None else ev_departure_within_tolerance,
            default=CityLearnKPIService.EV_DEPARTURE_WITHIN_TOLERANCE_DEFAULT,
            path='ev_departure_within_tolerance',
        )
        self.ev_departure_service_tolerance = self._parse_non_negative_float(
            self.schema.get('ev_departure_service_tolerance', CityLearnKPIService.EV_DEPARTURE_SERVICE_TOLERANCE_DEFAULT)
            if ev_departure_service_tolerance is None else ev_departure_service_tolerance,
            default=CityLearnKPIService.EV_DEPARTURE_SERVICE_TOLERANCE_DEFAULT,
            path='ev_departure_service_tolerance',
        )
        from citylearn.internal.baseline import validate_business_as_usual_ev_charge_target
        self.business_as_usual_ev_charge_target = validate_business_as_usual_ev_charge_target(
            self.schema.get('business_as_usual_ev_charge_target', 'full')
            if business_as_usual_ev_charge_target is None else business_as_usual_ev_charge_target
        )
        self._observations_cache: List[List[float]] = None
        self._observations_cache_time_step: int = -1
        self._render_origin_overridden = start_date is not None
        given_start_date = start_date if start_date is not None else schema_start_date
        # None when neither the argument nor the schema gives one: the date then comes from the calendar columns.
        self._render_start_date_given = (
            None if given_start_date is None else self._parse_render_start_date(given_start_date)
        )
        self._export_origin = None
        self._render_start_date = self._parse_render_start_date(given_start_date)
        self.previous_month = None
        self.current_day = self._render_start_date.day
        self.year = self._render_start_date.year
        self._final_kpis_exported = False
        self._final_export_episode_index = None
        self._rewards_history = None
        self._net_electricity_consumption_history = None
        self._net_electricity_consumption_cost_history = None
        self._net_electricity_consumption_emission_history = None
        self.buildings = []
        # Read by the loader, which adds it to the stream key of every building, device and EV battery.
        self.random_stream_namespace = random_stream_namespace
        # Set before the seed and the buildings, which draw from streams of this version.
        self._set_random_stream(random_streams.parse_random_stream_version(
            self.schema.get('random_stream_version', None) if random_stream_version is None else random_stream_version,
        ))
        self.random_seed = self.schema.get('random_seed', None) if random_seed is None else random_seed
        schema_render_session = self.schema.get('render_session_name') if isinstance(self.schema, dict) else None
        self.render_session_name = render_session_name if render_session_name is not None else schema_render_session
        if self.render_session_name is not None:
            self.render_session_name = str(self.render_session_name).strip()
            if self.render_session_name == '':
                self.render_session_name = None
            elif Path(self.render_session_name).is_absolute():
                raise ValueError('render_session_name must be a relative path. Use render_directory to choose an absolute location.')
            elif '..' in Path(self.render_session_name).parts:
                raise ValueError('render_session_name cannot contain parent directory references (“..”).')
        # The business-as-usual sidecar is rebuilt from `schema`, which these overrides do not
        # modify, so it must re-apply them to simulate the same devices, PV and outages.
        self._constructor_overrides = deepcopy({
            'active_observations': active_observations,
            'inactive_observations': inactive_observations,
            'active_actions': active_actions,
            'inactive_actions': inactive_actions,
            'simulate_power_outage': simulate_power_outage,
            'solar_generation': solar_generation,
            **(
                {'district_electrical_service': district_electrical_service}
                if district_electrical_service is not None
                else {}
            ),
            **(
                {'evaluation_window': evaluation_window}
                if evaluation_window is not None
                else {}
            ),
        })
        self._loading_service = CityLearnLoadingService(self)
        self._runtime_service = CityLearnRuntimeService(self)
        self._kpi_service = CityLearnKPIService(self)
        self._business_as_usual_baseline_service = CityLearnBusinessAsUsualBaselineService(self)
        self._physics_invariant_service = CityLearnPhysicsInvariantService(self)
        self._provenance_service = CityLearnProvenanceService(self)
        self._entity_service = CityLearnEntityInterfaceService(self)
        self._topology_service = CityLearnTopologyService(self)
        self._demand_response_service = CityLearnDemandResponseService(self)
        self._robustness_service = CityLearnRobustnessService(self)
        self._mobility_service = CityLearnMobilityService(self)
        self._mobility_service.provider = mobility_provider
        root_directory, buildings, electric_vehicles, episode_time_steps, rolling_episode_split, random_episode_split, \
            seconds_per_time_step, reward_function, central_agent, shared_observations, episode_tracker = self._load(
                deepcopy(self.schema),
                root_directory=root_directory,
                buildings=buildings,
                electric_vehicles=electric_vehicles,
                simulation_start_time_step=simulation_start_time_step,
                simulation_end_time_step=simulation_end_time_step,
                episode_time_steps=episode_time_steps,
                rolling_episode_split=rolling_episode_split,
                random_episode_split=random_episode_split,
                seconds_per_time_step=seconds_per_time_step,
                time_step_ratio=time_step_ratio,
                reward_function=reward_function,
                reward_function_kwargs=reward_function_kwargs,
                central_agent=central_agent,
                shared_observations=shared_observations,
                active_observations=active_observations,
                inactive_observations=inactive_observations,
                active_actions=active_actions,
                inactive_actions=inactive_actions,
                simulate_power_outage=simulate_power_outage,
                solar_generation=solar_generation,
                random_seed=self.random_seed,
            )
        self.root_directory = root_directory
        resolved_district_service = (
            district_electrical_service
            if district_electrical_service is not None
            else (self.schema.get('district_electrical_service') if isinstance(self.schema, dict) else None)
        )
        self._district_electrical_service_config = deepcopy(resolved_district_service) if resolved_district_service is not None else None
        self._district_electrical_service_parsed = parse_district_electrical_service_config(resolved_district_service)
        validate_district_feeder_schedule_bounds(
            self._district_electrical_service_parsed,
            simulation_start_time_step=episode_tracker.simulation_start_time_step,
            simulation_end_time_step=episode_tracker.simulation_end_time_step,
        )
        self._district_electrical_service_effective = serialize_district_electrical_service_config(self._district_electrical_service_parsed)
        self.district_electrical_service_enabled = bool(self._district_electrical_service_parsed['enabled'])
        if isinstance(self.schema, dict) and resolved_district_service is not None:
            self.schema['district_electrical_service'] = deepcopy(self._district_electrical_service_effective)
        from citylearn.internal.evaluation_window import (
            parse_evaluation_window_config,
            serialize_evaluation_window_config,
        )
        resolved_evaluation_window = (
            evaluation_window
            if evaluation_window is not None
            else (self.schema.get('evaluation_window') if isinstance(self.schema, dict) else None)
        )
        schema_timezone = self.schema.get('timezone') if isinstance(self.schema, dict) else None
        self._evaluation_window_config = deepcopy(resolved_evaluation_window) if resolved_evaluation_window is not None else None
        self._evaluation_window_parsed = parse_evaluation_window_config(
            resolved_evaluation_window,
            schema_timezone=schema_timezone,
        )
        self._evaluation_window_effective = serialize_evaluation_window_config(self._evaluation_window_parsed)
        self.evaluation_window_enabled = bool(self._evaluation_window_parsed['enabled'])
        if isinstance(self.schema, dict) and resolved_evaluation_window is not None:
            self.schema['evaluation_window'] = deepcopy(self._evaluation_window_effective)
        self._all_buildings = list(buildings)
        self._all_electric_vehicles = list(electric_vehicles)
        self._schema_trip_energy_vehicle_ids = frozenset(
            ev_id
            for building in self._all_buildings
            for charger in building.electric_vehicle_chargers or []
            for ev_id in getattr(charger.charger_simulation, 'trip_energy_vehicle_ids', ())
        )
        self._trip_energy_vehicle_ids = self._schema_trip_energy_vehicle_ids
        self._apply_declared_inactive_observations(inactive_observations)
        self._ev_departure_zero_based = self._detect_ev_departure_zero_based(self._all_buildings)
        for building in self._all_buildings:
            building._ev_departure_zero_based = self._ev_departure_zero_based
        if self.topology_mode == 'dynamic':
            self._topology_service.initialize(self._all_buildings, self._all_electric_vehicles)
            self.buildings = list(self._all_buildings)
            self.electric_vehicles = list(self._all_electric_vehicles)
        else:
            self.buildings = buildings
            self.electric_vehicles = electric_vehicles
        self._demand_response_service.initialize()
        self._robustness_service.initialize()
        self._community_market_service.initialize_buildings(self._all_buildings)
        if self._community_market_service.uses_bids:
            for building in self._community_market_service._known_buildings:
                building.observation_space = building.estimate_observation_space()
        reference_buildings = self.buildings if len(self.buildings) > 0 else self._all_buildings
        get_time_step_ratio = reference_buildings[0].time_step_ratio if len(reference_buildings) > 0 else 1.0

        # The ratio is inferred from the data and the control step; the argument can only confirm it.
        if (
            time_step_ratio is not None and get_time_step_ratio is not None
            and not np.isclose(float(time_step_ratio), float(get_time_step_ratio), rtol=1.0e-9, atol=1.0e-12)
        ):
            raise ValueError(
                f'time_step_ratio={time_step_ratio!r} does not match the ratio of the control step to the dataset step, '
                f'{float(get_time_step_ratio):g}. The ratio is inferred from seconds_per_time_step and the dataset '
                'timestamps (or dataset_seconds_per_time_step); change those instead.'
            )

        self.time_step_ratio = get_time_step_ratio

        # now call super class initialization and set episode tracker now that buildings are set
        super().__init__(seconds_per_time_step=seconds_per_time_step, random_seed=self.random_seed, episode_tracker=episode_tracker, time_step_ratio=self.time_step_ratio)

        # set other class variables
        self.episode_time_steps = episode_time_steps
        self.rolling_episode_split = rolling_episode_split
        self.random_episode_split = random_episode_split
        self.episode_split_boundary = (
            self.schema.get('episode_split_boundary') if episode_split_boundary is None else episode_split_boundary
        )
        self.ev_soc_carryover = self.schema.get('ev_soc_carryover') if ev_soc_carryover is None else ev_soc_carryover
        self._ev_soc_carryover_context = None
        self.central_agent = central_agent
        self.shared_observations = shared_observations

        # set reward function
        self.reward_function = reward_function
        self._refresh_action_cache()

        # rendering switch: schema['render'] overrides explicit flag, otherwise rely on render_mode defaults
        schema_render = self.schema.get('render', None) if isinstance(self.schema, dict) else None
        if schema_render is not None:
            render_enabled_flag = parse_bool(schema_render, default=False, path='render')
        elif render_flag is not None:
            render_enabled_flag = parse_bool(render_flag, default=False, path='render')
        else:
            render_enabled_flag = self.render_mode in {'during', 'end'}

        self.render_enabled = render_enabled_flag
        if export_kpis_on_episode_end is None:
            export_kpis_on_episode_end = self.render_enabled
        else:
            export_kpis_on_episode_end = parse_bool(
                export_kpis_on_episode_end,
                default=self.render_enabled,
                path='export_kpis_on_episode_end',
            )
        self.export_kpis_on_episode_end = export_kpis_on_episode_end
        self.export_only_final_episode = True if export_only_final_episode is None else parse_bool(
            export_only_final_episode,
            default=True,
            path='export_only_final_episode',
        )

        # reset environment and initializes episode time steps
        self.reset()
        from citylearn.internal.temporal import input_changes
        if input_changes(self._input_snapshot):
            raise RuntimeError('Input files changed during environment construction')

        # reset episode tracker to start after initializing episode time steps during reset
        self.episode_tracker.reset_episode_index()

        # set reward metadata
        self.reward_function.env_metadata = self.get_metadata()

        # reward history tracker
        self.__episode_rewards = []

        # reward history tracker

        if self.root_directory is None:
            self.root_directory = os.path.dirname(os.path.abspath(__file__))

        # Relative paths and the default resolve against the working directory. They used to resolve
        # against the package's parent folder, which is site-packages for an installed wheel.
        output_base = Path.cwd()
        render_directory_name = render_directory_name or 'render_logs'

        if render_directory is not None:
            render_root = Path(render_directory).expanduser()
            if not render_root.is_absolute():
                render_root = output_base / render_root
        else:
            render_root = output_base / render_directory_name

        self.render_output_root = render_root.expanduser().resolve()
        self._render_timestamp = None
        self._render_directory_path = None
        self._render_dir_initialized = False
        self.new_folder_path = None

        if self.render_enabled:
            self._ensure_render_output_dir(ensure_exists=False)
            # The export clock can need a file of the dataset. Read it now, because it can be gone when an episode ends.
            self._get_iso_timestamp()

    @property
    def render_start_date(self) -> datetime.date:
        """Date of global row 0 in rendered and exported timestamps.

        The `start_date` argument or schema key; without one, the date that the dataset's `month` and
        `day_type` columns give (see the export clock in the running-simulations guide). With a calendar
        file and no `start_date` argument, exported timestamps come from the calendar instead.

        Raises
        ------
        FileNotFoundError
            If the date has to be read from the file of a building, and the file is gone.
        ValueError
            If the date has to be read from the file of a building, and the file changed since loading or lacks a
            needed column, or one of the calendar cells that give the date is blank or not a number.
        """

        # `self.buildings` is empty after all members have left a dynamic topology.
        buildings = getattr(self, '_all_buildings', None) or self.buildings

        if getattr(self, '_render_start_date_given', None) is not None or not buildings:
            return self._render_start_date

        return self._episode_exporter.export_origin().date()

    @property
    def mobility(self) -> MobilityInterface:
        """Access the external charger schedule and settled energy."""

        return self._mobility_service.interface

    @property
    def mobility_provider(self) -> MobilityProvider | None:
        """Provider for the external chargers, applied at the next reset."""

        return self._mobility_service.provider

    @mobility_provider.setter
    def mobility_provider(self, provider: MobilityProvider | None) -> None:
        self._mobility_service.provider = provider

    @property
    def schema(self) -> Mapping[str, Any]:
        """`dict` object of CityLearn schema."""

        return self.__schema

    @property
    def offline(self) -> bool:
        """Whether network access should be disabled for dataset/misc lookups."""

        return self.__offline

    @property
    def render_enabled(self) -> bool:
        """Whether environment rendering/logging is enabled."""

        return getattr(self, '_CityLearnEnv__render_enabled', False)

    @property
    def export_kpis_on_episode_end(self) -> bool:
        """Whether KPIs are exported automatically when an episode terminates."""

        return getattr(self, '_CityLearnEnv__export_kpis_on_episode_end', False)

    @property
    def export_only_final_episode(self) -> bool:
        """Whether automatic exports are limited to the final planned episode."""

        return getattr(self, '_CityLearnEnv__export_only_final_episode', True)

    @property
    def root_directory(self) -> Union[str, Path]:
        """Absolute path to directory that contains the data files including the schema."""

        return self.__root_directory

    @property
    def buildings(self) -> List[Building]:
        """Buildings in CityLearn environment."""

        return self.__buildings

    @property
    def baseline_version(self) -> int:
        """Definition of the default KPI baseline and of the native BAU HVAC; see
        :py:mod:`citylearn.internal.baseline_version`."""

        from citylearn.internal.baseline_version import DEFAULT_BASELINE_VERSION
        return getattr(self, '_baseline_version', None) or DEFAULT_BASELINE_VERSION

    @baseline_version.setter
    def baseline_version(self, value: Union[int, str]):
        from citylearn.internal.baseline_version import resolve_baseline_version
        self._baseline_version = resolve_baseline_version(value)
        # Departed and not yet joined members too: the KPIs read their series.
        pool = getattr(getattr(self, '_topology_service', None), 'member_pool', None) or {}

        for b in [*(self.buildings or []), *pool.values(), *(getattr(self, '_all_buildings', None) or [])]:
            b.baseline_version = self._baseline_version

    @property
    def electric_vehicles(self) -> List[ElectricVehicle]:
        """Electric Vehicles in CityLearn environment."""

        return self.__electric_vehicles

    @property
    def time_steps(self) -> int:
        """Number of time steps in current episode split."""

        return self.episode_tracker.episode_time_steps

    @property
    def episode_time_steps(self) -> Union[int, List[Tuple[int, int]]]:
        """If type is `int`, it is the number of time steps in an episode. If type is `List[Tuple[int, int]]]` is provided, it is a list of 
        episode start and end time steps between `simulation_start_time_step` and `simulation_end_time_step`. Defaults to (`simulation_end_time_step` 
        - `simulation_start_time_step`) + 1. Will ignore `rolling_episode_split` if `episode_splits` is of type `List[Tuple[int, int]]]`."""

        return self.__episode_time_steps

    @property
    def rolling_episode_split(self) -> bool:
        """True if episode sequences are split such that each time step is a candidate for `episode_start_time_step` otherwise, 
        False to split episodes in steps of `episode_time_steps`."""

        return self.__rolling_episode_split

    @property
    def time_step_ratio_mode(self) -> str:
        """`'reject'` (default) refuses a control step that differs from the dataset step; `'compress'` keeps
        the CityLearn 3.6.0 behaviour of reading one data row per control step and scaling energies."""

        return self.__time_step_ratio_mode

    @time_step_ratio_mode.setter
    def time_step_ratio_mode(self, time_step_ratio_mode: str):
        value = 'reject' if time_step_ratio_mode is None else str(time_step_ratio_mode).strip().lower()

        if value not in self.TIME_STEP_RATIO_MODES:
            raise ValueError(
                f'time_step_ratio_mode must be one of {self.TIME_STEP_RATIO_MODES}, got {time_step_ratio_mode!r}.'
            )

        self.__time_step_ratio_mode = value

    @property
    def episode_split_boundary(self) -> str:
        """How consecutive episode splits meet: `'shared'` (boundary row shared, every interval simulated) or
        `'disjoint'` (CityLearn 3.6.0 splits, which never simulate the interval between two episodes)."""

        return self.__episode_split_boundary

    @property
    def ev_soc_carryover(self) -> bool:
        """Whether an EV starts an episode that continues the previous one in time from its SOC at the end of
        that episode, instead of the schedule SOC."""

        return self.__ev_soc_carryover

    @property
    def random_episode_split(self) -> bool:
        """True if episode splits are to be selected at random during training otherwise, False to select sequentially."""

        return self.__random_episode_split

    @property
    def episode(self) -> int:
        """Current episode index."""

        return self.episode_tracker.episode

    @property
    def reward_function(self) -> RewardFunction:
        """Reward function class instance."""

        return self.__reward_function

    @property
    def rewards(self) -> List[List[float]]:
        """Reward time series, one list per executed step after the leading empty list.

        Stored in a preallocated float64 buffer; the public ``list`` view is materialized lazily and
        extended incrementally per step while detaching before any in-place edit so caller changes never
        alter stored history. Read the latest row with ``env.rewards[-1]``.
        """

        return None if self._rewards_history is None else self._rewards_history.to_list()

    @property
    def episode_rewards(self) -> List[Mapping[str, Union[float, List[float]]]]:
        """Reward summary statistics for elapsed episodes."""

        return self.__episode_rewards

    @property
    def central_agent(self) -> bool:
        """Expect 1 central agent to control all buildings."""

        return self.__central_agent

    @property
    def shared_observations(self) -> List[str]:
        """Names of common observations across all buildings i.e. observations that have the same value irrespective of the building."""

        return self.__shared_observations

    @property
    def interface(self) -> str:
        """Environment I/O interface mode."""

        return self.__interface

    @property
    def topology_mode(self) -> str:
        """Topology execution mode."""

        return self.__topology_mode

    @property
    def topology_version(self) -> int:
        """Incrementing topology mutation version."""

        if getattr(self, '_topology_service', None) is None or self.topology_mode != 'dynamic':
            return 0

        return self._topology_service.topology_version

    @property
    def topology_event_log(self) -> List[Mapping[str, Any]]:
        """Applied topology event trace for the current episode."""

        if getattr(self, '_topology_service', None) is None or self.topology_mode != 'dynamic':
            return []

        return [dict(entry) for entry in self._topology_service.event_log]

    @property
    def topology_member_lifecycle(self) -> Mapping[str, Mapping[str, Any]]:
        """Member lifecycle metadata keyed by member id."""

        if getattr(self, '_topology_service', None) is None or self.topology_mode != 'dynamic':
            return {}

        return self._topology_service.member_lifecycle

    @property
    def done(self) -> bool:
        """Whether the episode is over: the last step of its window or split has been taken."""

        return self.time_step >= self.time_steps - 1

    @property
    def terminated(self) -> bool:
        """Whether the episode is over, the same as `done`, so that loops such as `while not env.terminated` work.

        The `terminated` flag that `step()` returns is always `False`: a CityLearn episode only ends at a time
        limit, the end of its window or split, which `step()` reports as `truncated=True`. Learners should read
        the flags of `step()`.
        """

        return self.done

    @property
    def truncated(self) -> bool:
        """Whether the episode ended at its time limit, as `step()` reports it."""

        return self.done

    def _episode_end_flags(self) -> Tuple[bool, bool]:
        """The `(terminated, truncated)` pair that `step()` returns: the episode only ends at its time limit."""

        return False, self.done

    @property
    def observation_space(self) -> Union[List[spaces.Box], spaces.Dict]:
        """Controller(s) observation spaces.

        Returns
        -------
        observation_space : List[spaces.Box]
            List of agent(s) observation spaces.
        
        Notes
        -----
        If `central_agent` is True, a list of 1 `spaces.Box` object is returned that contains all buildings' limits with the limits in the same order as `buildings`. 
        The `shared_observations` limits are only included in the first building's limits. If `central_agent` is False, a list of `space.Box` objects as
        many as `buildings` is returned in the same order as `buildings`.
        """

        if self.interface == 'entity':
            return self._robustness_service.adjust_observation_space(self._entity_service.observation_space)

        return self._robustness_service.adjust_observation_space(self._get_flat_observation_space())

    def _get_flat_observation_space(self) -> List[spaces.Box]:
        if self.central_agent:
            low_limit = []
            high_limit = []
            shared_observations = []

            for i, b in enumerate(self.buildings):
                for l, h, s in zip(b.observation_space.low, b.observation_space.high, b.flat_observation_order):
                    if i == 0 or s not in self.shared_observations or s not in shared_observations:
                        low_limit.append(l)
                        high_limit.append(h)

                    else:
                        pass

                    if s in self.shared_observations and s not in shared_observations:
                        shared_observations.append(s)

                    else:
                        pass

            observation_space = [spaces.Box(low=np.array(low_limit), high=np.array(high_limit), dtype=np.float32)]

        else:
            observation_space = [b.observation_space for b in self.buildings]

        return observation_space

    @property
    def action_space(self) -> Union[List[spaces.Box], spaces.Dict]:
        """Controller(s) action spaces.

        Returns
        -------
        action_space : List[spaces.Box]
            List of agent(s) action spaces.
        
        Notes
        -----
        If `central_agent` is True, a list of 1 `spaces.Box` object is returned that contains all buildings' limits with the limits in the same order as `buildings`. 
        If `central_agent` is False, a list of `space.Box` objects as many as `buildings` is returned in the same order as `buildings`.
        """

        if self.interface == 'entity':
            return self._entity_service.action_space

        return self._get_flat_action_space()

    def _get_flat_action_space(self) -> List[spaces.Box]:
        if self.central_agent:
            low_limit = np.array([v for b in self.buildings for v in b.action_space.low])
            high_limit = np.array([v for b in self.buildings for v in b.action_space.high])
            # The same Box is returned while the bounds do not change, so `action_space[0].seed(s)` lasts.
            cached = getattr(self, '_central_action_space_cache', None)
            if (
                cached is None
                or cached.shape != low_limit.shape
                or not np.array_equal(cached.low, low_limit.astype(np.float32))
                or not np.array_equal(cached.high, high_limit.astype(np.float32))
            ):
                cached = spaces.Box(low=low_limit, high=high_limit, dtype=np.float32)
                self._central_action_space_cache = cached
            action_space = [cached]
        else:
            action_space = [b.action_space for b in self.buildings]

        return action_space

    @property
    def observations(self) -> Union[List[List[float]], Mapping[str, Any]]:
        """Observations at current time step.
        
        Notes
        -----
        If `central_agent` is True, a list of 1 sublist containing all building observation values is returned in the same order as `buildings`. 
        The `shared_observations` values are only included in the first building's observation values. If `central_agent` is False, a list of sublists 
        is returned where each sublist is a list of 1 building's observation values and the sublist in the same order as `buildings`.
        """
        if self.interface == 'entity':
            return self._robustness_service.apply_observations(self._entity_service.observation_payload())

        if self._observations_cache is not None and self._observations_cache_time_step == self.time_step:
            return [list(row) for row in self._observations_cache]

        building_observations = [
            b.observations(
                normalize=False,
                periodic_normalization=False,
                check_limits=self.check_observation_limits,
            ) for b in self.buildings
        ]

        if self.central_agent:
            observations = []
            shared_observations = set()
            shared_observation_names = self._shared_observations_set

            for i, b_observations in enumerate(building_observations):
                for k, v in b_observations.items():
                    if i == 0 or k not in shared_observation_names or k not in shared_observations:
                        observations.append(v)

                    if k in shared_observation_names:
                        shared_observations.add(k)

            observations = [observations]

        else:
            observations = [list(o.values()) for o in building_observations]

        observations = self._robustness_service.apply_observations(observations)
        self._observations_cache = observations
        self._observations_cache_time_step = self.time_step

        return [list(row) for row in observations]

    @property
    def observation_names(self) -> List[List[str]]:
        """Names of returned observations.

        Notes
        -----
        If `central_agent` is True, a list of 1 sublist containing all building observation names is returned in the same order as `buildings`. 
        The `shared_observations` names are only included in the first building's observation names. If `central_agent` is False, a list of sublists 
        is returned where each sublist is a list of 1 building's observation names and the sublist in the same order as `buildings`.
        """

        if self.central_agent:
            observation_names = []

            for i, b in enumerate(self.buildings):
                for k, _ in b.observations(normalize=False, periodic_normalization=False).items():
                    if i == 0 or k not in self.shared_observations or k not in observation_names:
                        observation_names.append(k)

                    else:
                        pass

            observation_names = [observation_names]

        else:
            observation_names = [list(b.observations().keys()) for b in self.buildings]

        return observation_names

    @property
    def action_names(self) -> List[List[str]]:
        """Names of received actions.

        Notes
        -----
        If `central_agent` is True, a list of 1 sublist containing all building action names is returned in the same order as `buildings`. 
        If `central_agent` is False, a list of sublists is returned where each sublist is a list of 1 building's action names and the sublist 
        in the same order as `buildings`.
        """

        if self.central_agent:
            action_names = []

            for b in self.buildings:
                action_names += b.active_actions

            action_names = [action_names]

        else:
            action_names = [b.active_actions for b in self.buildings]

        return action_names

    @property
    def flat_observation_space(self) -> List[spaces.Box]:
        """Flat interface observation space irrespective of `interface` mode."""

        return self._robustness_service.adjust_observation_space(self._get_flat_observation_space())

    @property
    def flat_action_space(self) -> List[spaces.Box]:
        """Flat interface action space irrespective of `interface` mode."""

        return self._get_flat_action_space()

    @property
    def entity_specs(self) -> Mapping[str, Any]:
        """Canonical entity interface schema for tooling and model builders."""

        return self._entity_service.specs

    def _refresh_action_cache(self):
        self._active_actions_cache = [list(b.active_actions) for b in self.buildings]
        self._expected_central_action_count = sum(len(actions) for actions in self._active_actions_cache)

    def _sum_counterfactual_series(self, attribute: str, non_dynamics_attribute: str = None) -> np.ndarray:
        """Sum a building counterfactual series over the members that make up the control series.

        The control series (`net_electricity_consumption*`) add up the members that are active at
        each step, so a member that has left keeps its past contribution. In dynamic topology the
        counterfactual sums therefore cover every member that has been active, each masked to the
        steps at which it belonged to the district and padded with zeros to the district horizon, so
        that every row keeps its dtype. `non_dynamics_attribute` replaces `attribute` for buildings
        that are not `DynamicsBuilding`.
        """

        def series(building):
            use_attribute = non_dynamics_attribute is None or isinstance(building, DynamicsBuilding)
            return getattr(building, attribute if use_attribute else non_dynamics_attribute)

        if self.topology_mode != 'dynamic':
            rows = [series(b) for b in self.buildings]

        else:
            population = ActivePopulation(self)
            members = [(b.name, np.asarray(series(b))) for b in self._kpi_service._get_kpi_buildings()]
            length = max(len(values) for _, values in members)
            rows = []

            for name, values in members:
                # A member counts as zero before it joins and after it leaves, where its series stops.
                row = np.zeros(length, dtype=values.dtype)
                row[:len(values)] = values
                row[~population.mask(name, length, energy=True)] = 0.0
                rows.append(row)

        return self._sum_member_rows(rows)

    @staticmethod
    def _sum_member_rows(rows: List[np.ndarray]) -> np.ndarray:
        """Sum equal-length member series per step; a step is NaN only if every member is NaN there.

        Bit-identical to `pd.DataFrame(rows).sum(axis=0, min_count=1).to_numpy()` without building
        the DataFrame: the rows are promoted to the same common dtype and reduced in the same order,
        over a C-contiguous (step, member) matrix with NaN read as zero. Rows of different lengths
        raise `ValueError`, where pandas would pad them with NaN and return float64;
        `_sum_counterfactual_series` pads departed members itself.
        """

        matrix = np.column_stack(rows)
        total = np.nansum(matrix, axis=1)
        total[np.isnan(matrix).all(axis=1)] = np.nan

        return total

    @property
    def net_electricity_consumption_emission_without_storage_and_partial_load_and_pv(self) -> np.ndarray:
        """Summed `Building.net_electricity_consumption_emission_without_storage_and_partial_load_and_pv` time series, in [kg_co2]."""

        return self._sum_counterfactual_series(
            'net_electricity_consumption_emission_without_storage_and_partial_load_and_pv',
            non_dynamics_attribute='net_electricity_consumption_emission_without_storage_and_pv',
        )

    @property
    def net_electricity_consumption_cost_without_storage_and_partial_load_and_pv(self) -> np.ndarray:
        """Summed `Building.net_electricity_consumption_cost_without_storage_and_partial_load_and_pv` time series, in [$]."""

        return self._sum_counterfactual_series(
            'net_electricity_consumption_cost_without_storage_and_partial_load_and_pv',
            non_dynamics_attribute='net_electricity_consumption_cost_without_storage_and_pv',
        )

    @property
    def net_electricity_consumption_without_storage_and_partial_load_and_pv(self) -> np.ndarray:
        """Summed `Building.net_electricity_consumption_without_storage_and_partial_load_and_pv` time series, in [kWh]."""

        return self._sum_counterfactual_series(
            'net_electricity_consumption_without_storage_and_partial_load_and_pv',
            non_dynamics_attribute='net_electricity_consumption_without_storage_and_pv',
        )


    @property
    def net_electricity_consumption_emission_without_storage_and_partial_load(self) -> np.ndarray:
        """Summed `Building.net_electricity_consumption_emission_without_storage_and_partial_load` time series, in [kg_co2]."""

        return self._sum_counterfactual_series(
            'net_electricity_consumption_emission_without_storage_and_partial_load',
            non_dynamics_attribute='net_electricity_consumption_emission_without_storage',
        )

    @property
    def net_electricity_consumption_cost_without_storage_and_partial_load(self) -> np.ndarray:
        """Summed `Building.net_electricity_consumption_cost_without_storage_and_partial_load` time series, in [$]."""

        return self._sum_counterfactual_series(
            'net_electricity_consumption_cost_without_storage_and_partial_load',
            non_dynamics_attribute='net_electricity_consumption_cost_without_storage',
        )

    @property
    def net_electricity_consumption_without_storage_and_partial_load(self) -> np.ndarray:
        """Summed `Building.net_electricity_consumption_without_storage_and_partial_load` time series, in [kWh]."""

        return self._sum_counterfactual_series(
            'net_electricity_consumption_without_storage_and_partial_load',
            non_dynamics_attribute='net_electricity_consumption_without_storage',
        )

    @property
    def net_electricity_consumption_emission_without_storage_and_pv(self) -> np.ndarray:
        """Summed `Building.net_electricity_consumption_emission_without_storage_and_pv` time series, in [kg_co2]."""

        return self._sum_counterfactual_series('net_electricity_consumption_emission_without_storage_and_pv')

    @property
    def net_electricity_consumption_cost_without_storage_and_pv(self) -> np.ndarray:
        """Summed `Building.net_electricity_consumption_cost_without_storage_and_pv` time series, in [$]."""

        return self._sum_counterfactual_series('net_electricity_consumption_cost_without_storage_and_pv')

    @property
    def net_electricity_consumption_without_storage_and_pv(self) -> np.ndarray:
        """Summed `Building.net_electricity_consumption_without_storage_and_pv` time series, in [kWh]."""

        return self._sum_counterfactual_series('net_electricity_consumption_without_storage_and_pv')


    @property
    def net_electricity_consumption_emission_without_storage(self) -> np.ndarray:
        """Summed `Building.net_electricity_consumption_emission_without_storage` time series, in [kg_co2]."""

        return self._sum_counterfactual_series('net_electricity_consumption_emission_without_storage')

    @property
    def net_electricity_consumption_cost_without_storage(self) -> np.ndarray:
        """Summed `Building.net_electricity_consumption_cost_without_storage` time series, in [$]."""

        return self._sum_counterfactual_series('net_electricity_consumption_cost_without_storage')

    @property
    def net_electricity_consumption_without_storage(self) -> np.ndarray:
        """Summed `Building.net_electricity_consumption_without_storage` time series, in [kWh]."""

        return self._sum_counterfactual_series('net_electricity_consumption_without_storage')

    @property
    def net_electricity_consumption_emission(self) -> List[float]:
        """Summed `Building.net_electricity_consumption_emission` time series, in [kg_co2].

        Materialized lazily and extended incrementally per step while detaching on mutation; read the latest
        value with ``env.net_electricity_consumption_emission[-1]``.
        """

        return None if self._net_electricity_consumption_emission_history is None else self._net_electricity_consumption_emission_history.to_list()

    @property
    def net_electricity_consumption_cost(self) -> List[float]:
        """Summed `Building.net_electricity_consumption_cost` time series, in [$].

        Materialized lazily and extended incrementally per step while detaching on mutation; read the latest
        value with ``env.net_electricity_consumption_cost[-1]``.
        """

        return None if self._net_electricity_consumption_cost_history is None else self._net_electricity_consumption_cost_history.to_list()

    @property
    def net_electricity_consumption(self) -> List[float]:
        """Summed `Building.net_electricity_consumption` time series, in [kWh].

        Materialized lazily and extended incrementally per step while detaching on mutation; read the latest
        value with ``env.net_electricity_consumption[-1]``.
        """

        return None if self._net_electricity_consumption_history is None else self._net_electricity_consumption_history.to_list()

    @property
    def feeder_import_exceedance_kw(self) -> np.ndarray:
        """Per-step settled district import exceedance ``max(P_t - import_kw_t, 0)`` in [kW].

        Empty ``[]`` right after :meth:`reset` until :meth:`step` executes, and ``0.0`` per step
        when ``district_electrical_service`` is disabled or ``import_kw`` is unset at that step.
        An exceedance up to 1e-5 kW, or up to 5e-7 of a limit above 100 kW, is ``0.0`` too.
        """
        if getattr(self, 'district_electrical_service_enabled', False) and self._feeder_import_exceedance_kw is not None:
            return self._feeder_import_exceedance_kw[:self._feeder_recorded_length].copy()
        executed = min(len(self._net_electricity_consumption_history or ()), max(int(getattr(self, 'time_step', 0) or 0), 0))
        return np.zeros(executed, dtype='float64')

    @property
    def feeder_export_exceedance_kw(self) -> np.ndarray:
        """Per-step settled district export exceedance ``max(-P_t - export_kw_t, 0)`` in [kW].

        Empty ``[]`` right after :meth:`reset` until :meth:`step` executes, and ``0.0`` per step
        when ``district_electrical_service`` is disabled or ``export_kw`` is unset at that step.
        An exceedance up to 1e-5 kW, or up to 5e-7 of a limit above 100 kW, is ``0.0`` too.
        """
        if getattr(self, 'district_electrical_service_enabled', False) and self._feeder_export_exceedance_kw is not None:
            return self._feeder_export_exceedance_kw[:self._feeder_recorded_length].copy()
        executed = min(len(self._net_electricity_consumption_history or ()), max(int(getattr(self, 'time_step', 0) or 0), 0))
        return np.zeros(executed, dtype='float64')

    def _sum_building_series(self, attribute: str) -> np.ndarray:
        """Sum a building series over the members of the district at each step.

        In dynamic topology every member that has been active contributes, masked to the steps at which
        it belonged to the district, as in `net_electricity_consumption` and `_sum_counterfactual_series`:
        a member that leaves keeps its past contribution, and a member that joins adds nothing before it
        joined, so it adds zero at the steps where it was not a member. A step is NaN only if no member
        has a value there.
        """

        if self.topology_mode == 'dynamic' and getattr(self, '_topology_service', None) is not None:
            population = ActivePopulation(self)
            series = []

            for building in self._kpi_service._get_kpi_buildings():
                values = np.asarray(getattr(building, attribute)).reshape(-1)
                if values.dtype.kind not in 'fc':
                    values = values.astype('float64')
                values = values.copy()
                values[~population.mask(building.name, len(values), energy=True)] = 0.0
                series.append(values)

        elif len(self.buildings) == 0:
            return np.array([], dtype='float64')

        else:
            series = [np.asarray(getattr(b, attribute)).reshape(-1) for b in self.buildings]

        if len(series) == 0:
            return np.array([], dtype='float64')

        length = max((len(values) for values in series), default=0)
        total = np.zeros(length, dtype='float64')
        valid = np.zeros(length, dtype=bool)

        for values in series:
            end = len(values)
            if end == 0:
                continue

            try:
                mask = ~np.isnan(values)
            except TypeError:
                values = np.asarray(values, dtype='float64').reshape(-1)
                mask = ~np.isnan(values)
            if not np.any(mask):
                continue

            target = total[:end]
            target[mask] = target[mask] + values[mask]
            valid[:end] = valid[:end] | mask

        total[~valid] = np.nan
        return total

    @property
    def cooling_electricity_consumption(self) -> np.ndarray:
        """Summed `Building.cooling_electricity_consumption` time series, in [kWh]."""

        return self._sum_building_series('cooling_electricity_consumption')

    @property
    def heating_electricity_consumption(self) -> np.ndarray:
        """Summed `Building.heating_electricity_consumption` time series, in [kWh]."""

        return self._sum_building_series('heating_electricity_consumption')

    @property
    def dhw_electricity_consumption(self) -> np.ndarray:
        """Summed `Building.dhw_electricity_consumption` time series, in [kWh]."""

        return self._sum_building_series('dhw_electricity_consumption')

    @property
    def cooling_storage_electricity_consumption(self) -> np.ndarray:
        """Summed `Building.cooling_storage_electricity_consumption` time series, in [kWh]."""

        return self._sum_building_series('cooling_storage_electricity_consumption')

    @property
    def heating_storage_electricity_consumption(self) -> np.ndarray:
        """Summed `Building.heating_storage_electricity_consumption` time series, in [kWh]."""

        return self._sum_building_series('heating_storage_electricity_consumption')

    @property
    def dhw_storage_electricity_consumption(self) -> np.ndarray:
        """Summed `Building.dhw_storage_electricity_consumption` time series, in [kWh]."""

        return self._sum_building_series('dhw_storage_electricity_consumption')

    @property
    def electrical_storage_electricity_consumption(self) -> np.ndarray:
        """Summed `Building.electrical_storage_electricity_consumption` time series, in [kWh]."""

        return self._sum_building_series('electrical_storage_electricity_consumption')

    @property
    def energy_from_cooling_device_to_cooling_storage(self) -> np.ndarray:
        """Summed `Building.energy_from_cooling_device_to_cooling_storage` time series, in [kWh]."""

        return self._sum_building_series('energy_from_cooling_device_to_cooling_storage')

    @property
    def energy_from_heating_device_to_heating_storage(self) -> np.ndarray:
        """Summed `Building.energy_from_heating_device_to_heating_storage` time series, in [kWh]."""

        return self._sum_building_series('energy_from_heating_device_to_heating_storage')

    @property
    def energy_from_dhw_device_to_dhw_storage(self) -> np.ndarray:
        """Summed `Building.energy_from_dhw_device_to_dhw_storage` time series, in [kWh]."""

        return self._sum_building_series('energy_from_dhw_device_to_dhw_storage')

    @property
    def energy_to_electrical_storage(self) -> np.ndarray:
        """Summed `Building.energy_to_electrical_storage` time series, in [kWh]."""

        return self._sum_building_series('energy_to_electrical_storage')

    @property
    def energy_from_cooling_device(self) -> np.ndarray:
        """Summed `Building.energy_from_cooling_device` time series, in [kWh]."""

        return self._sum_building_series('energy_from_cooling_device')

    @property
    def energy_from_heating_device(self) -> np.ndarray:
        """Summed `Building.energy_from_heating_device` time series, in [kWh]."""

        return self._sum_building_series('energy_from_heating_device')

    @property
    def energy_from_dhw_device(self) -> np.ndarray:
        """Summed `Building.energy_from_dhw_device` time series, in [kWh]."""

        return self._sum_building_series('energy_from_dhw_device')

    @property
    def energy_to_non_shiftable_load(self) -> np.ndarray:
        """Summed `Building.energy_to_non_shiftable_load` time series, in [kWh]."""

        return self._sum_building_series('energy_to_non_shiftable_load')

    @property
    def energy_from_cooling_storage(self) -> np.ndarray:
        """Summed `Building.energy_from_cooling_storage` time series, in [kWh]."""

        return self._sum_building_series('energy_from_cooling_storage')


    @property
    def total_self_consumption(self) -> np.ndarray:
        """Total self-consumption from electrical and thermal storage, in [kWh]."""
        return (
            self.energy_from_electrical_storage +
            self.energy_from_cooling_storage +
            self.energy_from_heating_storage +
            self.energy_from_dhw_storage
        )

    @property
    def energy_from_heating_storage(self) -> np.ndarray:
        """Summed `Building.energy_from_heating_storage` time series, in [kWh]."""

        return self._sum_building_series('energy_from_heating_storage')

    @property
    def energy_from_dhw_storage(self) -> np.ndarray:
        """Summed `Building.energy_from_dhw_storage` time series, in [kWh]."""

        return self._sum_building_series('energy_from_dhw_storage')

    @property
    def energy_from_electrical_storage(self) -> np.ndarray:
        """Summed `Building.energy_from_electrical_storage` time series, in [kWh]."""

        return self._sum_building_series('energy_from_electrical_storage')

    @property
    def cooling_demand(self) -> np.ndarray:
        """Summed `Building.cooling_demand`, in [kWh]."""

        return self._sum_building_series('cooling_demand')

    @property
    def heating_demand(self) -> np.ndarray:
        """Summed `Building.heating_demand`, in [kWh]."""

        return self._sum_building_series('heating_demand')

    @property
    def dhw_demand(self) -> np.ndarray:
        """Summed `Building.dhw_demand`, in [kWh]."""

        return self._sum_building_series('dhw_demand')

    @property
    def non_shiftable_load(self) -> np.ndarray:
        """Summed `Building.non_shiftable_load`, in [kWh]."""

        return self._sum_building_series('non_shiftable_load')

    @property
    def solar_generation(self) -> np.ndarray:
        """Summed `Building.solar_generation, in [kWh]`."""

        return self._sum_building_series('solar_generation')

    @property
    def power_outage(self) -> np.ndarray:
        """Time series of number of buildings experiencing power outage."""

        return self._sum_building_series('power_outage_signal')[:self.time_step + 1]

    @staticmethod
    def _schema_declares_dynamic_topology(schema: Any) -> bool:
        if not isinstance(schema, Mapping):
            return False

        schema_mode = str(schema.get('topology_mode', '')).strip().lower()
        if schema_mode == 'dynamic':
            return True

        events = schema.get('topology_events', [])
        return isinstance(events, list) and any(isinstance(event, Mapping) for event in events)

    @staticmethod
    def _parse_non_negative_float(value: Any, *, default: float, path: str) -> float:
        if value is None:
            return float(default)

        try:
            parsed = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f'{path} must be a non-negative finite number.') from exc

        if not np.isfinite(parsed) or parsed < 0.0:
            raise ValueError(f'{path} must be a non-negative finite number.')

        return parsed

    @schema.setter
    def schema(self, schema: Union[str, Path, Mapping[str, Any]]):
        dataset = DataSet(offline=self.offline)
        # The scenario file the schema was read from, kept so the export manifest can record its bytes.
        source_path = None

        if isinstance(schema, (str, Path)):
            schema_path = Path(schema).expanduser()

            if schema_path.is_dir():
                schema_path = schema_path / 'schema.json'

            if schema_path.is_file():
                schema = FileHandler.read_json(schema_path)
                schema['root_directory'] = str(FileHandler.resolve_schema_root(schema, schema_path))
                source_path = schema_path

            elif isinstance(schema, str):
                try:
                    dataset_names = dataset.get_dataset_names()
                except OfflineDataError as e:
                    raise UnknownSchemaError(str(e)) from e

                if schema in dataset_names:
                    schema = dataset.get_schema(schema)
                    schema['root_directory'] = '' if schema['root_directory'] is None else schema['root_directory']
                    source_path = Path(schema['root_directory']) / 'schema.json'
                else:
                    if self.offline:
                        raise UnknownSchemaError(
                            f"Schema '{schema}' was not found locally while offline mode is enabled. "
                            "Provide a local schema.json file path or place the dataset under a local datasets root."
                        )

                    raise UnknownSchemaError(_unknown_dataset_message(schema, dataset_names))

            else:
                raise UnknownSchemaError(f'Schema file path does not exist: {schema_path}')

        elif isinstance(schema, dict):
            schema = deepcopy(schema)
            schema['root_directory'] = '' if schema.get('root_directory') is None else schema['root_directory']
        
        else:
            raise UnknownSchemaError()

        self._schema_source = None

        if source_path is not None and source_path.is_file():
            from citylearn.internal.experiment import file_sha256
            source_path = source_path.resolve()
            self._schema_source = dict(path=str(source_path), sha256=file_sha256(source_path))

        self.__schema = schema

    @offline.setter
    def offline(self, value: bool):
        self.__offline = _parse_env_bool('CITYLEARN_OFFLINE') if value is None else bool(parse_bool(value, default=False, path='offline'))

    @render_enabled.setter
    def render_enabled(self, enabled: bool):
        self.__render_enabled = bool(enabled)

    @export_kpis_on_episode_end.setter
    def export_kpis_on_episode_end(self, enabled: bool):
        self.__export_kpis_on_episode_end = bool(enabled)

    @export_only_final_episode.setter
    def export_only_final_episode(self, enabled: bool):
        self.__export_only_final_episode = bool(enabled)

    @root_directory.setter
    def root_directory(self, root_directory: Union[str, Path]):
        self.__root_directory = root_directory

    @buildings.setter
    def buildings(self, buildings: List[Building]):
        self.__buildings = buildings
        version = getattr(self, '_baseline_version', None)

        for b in buildings or []:
            b.baseline_version = version
            b._baseline_ev_charging_source = BaselineEVChargingSource(self)

    @electric_vehicles.setter
    def electric_vehicles(self, electric_vehicles: List[ElectricVehicle]):
        self.__electric_vehicles = electric_vehicles

    @Environment.episode_tracker.setter
    def episode_tracker(self, episode_tracker: EpisodeTracker):
        Environment.episode_tracker.fset(self, episode_tracker)

        for b in self.buildings:
            b.episode_tracker = self.episode_tracker

    @episode_time_steps.setter
    def episode_time_steps(self, episode_time_steps: Union[int, List[Tuple[int, int]]]):
        if isinstance(episode_time_steps, list):
            # Fail at construction, not at the first reset or out of bounds mid-episode (CityLearn #308).
            self.episode_tracker.validate_episode_splits(episode_time_steps)

        self.__episode_time_steps = self.episode_tracker.simulation_time_steps if episode_time_steps is None else episode_time_steps

    @rolling_episode_split.setter
    def rolling_episode_split(self, rolling_episode_split: bool):
        self.__rolling_episode_split = False if rolling_episode_split is None else rolling_episode_split

    @episode_split_boundary.setter
    def episode_split_boundary(self, episode_split_boundary: str):
        self.__episode_split_boundary = EpisodeTracker.validate_episode_split_boundary(episode_split_boundary)

    @ev_soc_carryover.setter
    def ev_soc_carryover(self, ev_soc_carryover: bool):
        self.__ev_soc_carryover = parse_bool(ev_soc_carryover, default=False, path='ev_soc_carryover')

    @random_episode_split.setter
    def random_episode_split(self, random_episode_split: bool):
        self.__random_episode_split = False if random_episode_split is None else random_episode_split

    @reward_function.setter
    def reward_function(self, reward_function: RewardFunction):
        self.__reward_function = reward_function

    @central_agent.setter
    def central_agent(self, central_agent: bool):
        self.__central_agent = central_agent

    @shared_observations.setter
    def shared_observations(self, shared_observations: List[str]):
        self.__shared_observations = self.get_default_shared_observations() if shared_observations is None else shared_observations
        self._shared_observations_set = set(self.__shared_observations)

    @interface.setter
    def interface(self, interface: str):
        mode = 'flat' if interface is None else str(interface).strip().lower()
        if mode not in {'flat', 'entity'}:
            raise ValueError("interface must be one of {'flat', 'entity'}.")
        if mode != 'entity' and getattr(self, '_CityLearnEnv__topology_mode', 'static') == 'dynamic':
            raise ValueError("topology_mode='dynamic' requires interface='entity'.")
        self.__interface = mode

    @topology_mode.setter
    def topology_mode(self, topology_mode: str):
        mode = 'static' if topology_mode is None else str(topology_mode).strip().lower()
        if mode not in {'static', 'dynamic'}:
            raise ValueError("topology_mode must be one of {'static', 'dynamic'}.")
        if mode == 'dynamic' and getattr(self, '_CityLearnEnv__interface', 'flat') != 'entity':
            raise ValueError("topology_mode='dynamic' requires interface='entity'.")
        schema = getattr(self, '_CityLearnEnv__schema', None)
        if mode == 'static' and self._schema_declares_dynamic_topology(schema):
            raise ValueError(
                "Schema declares dynamic topology (topology_mode='dynamic' or topology_events are defined). "
                "Use topology_mode='dynamic' with interface='entity'."
            )
        self.__topology_mode = mode

    @Environment.random_seed.setter
    def random_seed(self, seed: int):
        Environment.random_seed.fset(self, seed)

        topology = getattr(self, '_topology_service', None)
        member_pool = getattr(topology, 'member_pool', None) or {}
        initial_member_pool = getattr(topology, '_initial_member_pool', None) or {}
        seen_buildings = set()
        for b in (
            *(getattr(self, 'buildings', None) or ()),
            *(getattr(self, '_all_buildings', None) or ()),
            *member_pool.values(),
            *initial_member_pool.values(),
        ):
            if b is not None and id(b) not in seen_buildings:
                seen_buildings.add(id(b))
                b.random_seed = self.random_seed

        ev_pool = getattr(topology, 'ev_pool', None) or {}
        seen_evs = set()
        for ev in (
            *(getattr(self, 'electric_vehicles', None) or ()),
            *(getattr(self, '_all_electric_vehicles', None) or ()),
            *ev_pool.values(),
        ):
            if ev is not None and id(ev) not in seen_evs:
                seen_evs.add(id(ev))
                ev.random_seed = self.random_seed

    @Environment.time_step_ratio.setter
    def time_step_ratio(self, time_step_ratio: int):
        Environment.time_step_ratio.fset(self, time_step_ratio)

        for b in self.buildings:
            b.time_step_ratio = self.time_step_ratio        

    def set_experiment_identity(self, implementation, version, parameters, observation_access='agent_payload'):
        """Declare the controller used for exported paired comparisons.

        The identity is written to the export manifest as ``controller_identity``.
        ``compare_exports()`` and ``compare_manifests()`` report ``status='unknown'``
        (``missing_evidence=['controller_identity']``) for a run without one. It stays
        on the environment across ``reset()``; set it before ``export_final_kpis()``.

        Parameters
        ----------
        implementation: str
            Controller name, for example its import path.
        version: str
            Version of the controller code or of its trained weights.
        parameters: dict
            Settings that define the controller; JSON-serializable with finite numbers.
        observation_access: str, default: 'agent_payload'
            What the controller observes. Runs with different values are incompatible.
        """
        import json
        if not implementation or not version or not isinstance(parameters, dict):
            raise ValueError('Controller implementation, version and parameter dictionary are required')
        self._controller_identity = json.loads(json.dumps(dict(implementation=implementation,
            version=version, parameters=parameters, observation_access=observation_access), allow_nan=False))

    def get_deferrable_service_audit(self):
        """Return executed appliance service, including partial and excluded requests."""
        return self._kpi_service.deferrable_service_audit()

    def get_outage_resilience_audit(self) -> Mapping[str, Any]:
        """Return per-outage-event, per-building and district service resilience metrics."""
        return self._kpi_service.outage_resilience_audit()

    def get_robustness_audit(self):
        """Return versioned fault coverage, telemetry and completed-interval counters."""
        return self._robustness_service.audit_summary()

    def get_metadata(self) -> Mapping[str, Any]:
        from citylearn.internal.deferrable_service_audit import metadata as deferrable_metadata
        from citylearn.internal.kpi_family_audit import metadata as family_metadata, reward_metadata
        from citylearn.internal.temporal import axis_metadata
        return {
            'deferrable_service_audit': deferrable_metadata(),
            'kpi_family_audit': family_metadata(),
            'reward_evidence': reward_metadata(self),
            **super().get_metadata(),
            'random_stream_version': self.random_stream_version,
            'random_stream_namespace': self.random_stream_namespace,
            'interface': self.interface,
            'topology_mode': self.topology_mode,
            'topology_version': self.topology_version,
            'topology_event_log': self.topology_event_log,
            'physics_invariant_checks': bool(getattr(self, 'physics_invariant_checks', False)),
            'physics_version': self.physics_version,
            'baseline_version': self.baseline_version,
            'episode_split_boundary': self.episode_split_boundary,
            'ev_soc_carryover': self.ev_soc_carryover,
            'time_step_ratio_mode': self.time_step_ratio_mode,
            'energy_accounting': self._provenance_service.get_metadata(),
            'temporal_reproducibility': axis_metadata(self),
            'ev_departure_within_tolerance': self.ev_departure_within_tolerance,
            'ev_departure_service_tolerance': self.ev_departure_service_tolerance,
            'business_as_usual_ev_charge_target': self.business_as_usual_ev_charge_target,
            'reward_function': self.reward_function.__class__.__name__,
            'central_agent': self.central_agent,
            'shared_observations': self.shared_observations,
            'community_market': self._community_market_service.get_metadata(),
            'demand_response': self._demand_response_service.get_metadata(),
            'robustness': self._robustness_service.get_metadata(),
            'district_electrical_service': deepcopy(self._district_electrical_service_effective),
            'evaluation_window': deepcopy(self._evaluation_window_effective),
            'entity_specs': self._entity_service.specs if self.interface == 'entity' else None,
            'buildings': [b.get_metadata() for b in self.buildings],
        }

    @staticmethod
    def get_default_shared_observations() -> List[str]:
        """Names of default common observations across all buildings i.e. observations that have the same value irrespective of the building.
        
        Notes
        -----
        May be used to assigned :attr:`shared_observations` value during `CityLearnEnv` object initialization.
        """

        return [
            'month', 'day_type', 'hour', 'minutes', 'seconds', 'daylight_savings_status',
            'outdoor_dry_bulb_temperature', 'outdoor_dry_bulb_temperature_predicted_1',
            'outdoor_dry_bulb_temperature_predicted_2', 'outdoor_dry_bulb_temperature_predicted_3',
            'outdoor_relative_humidity', 'outdoor_relative_humidity_predicted_1',
            'outdoor_relative_humidity_predicted_2', 'outdoor_relative_humidity_predicted_3',
            'diffuse_solar_irradiance', 'diffuse_solar_irradiance_predicted_1',
            'diffuse_solar_irradiance_predicted_2', 'diffuse_solar_irradiance_predicted_3',
            'direct_solar_irradiance', 'direct_solar_irradiance_predicted_1',
            'direct_solar_irradiance_predicted_2', 'direct_solar_irradiance_predicted_3',
            'carbon_intensity', 'electricity_pricing', 'electricity_pricing_predicted_1',
            'electricity_pricing_predicted_2', 'electricity_pricing_predicted_3',
        ]

    def step(self, actions: Any) -> Tuple[Any, List[float], bool, bool, dict]:
        """Apply actions and advance the environment by one transition."""

        return self._runtime_service.step(actions)

    def step_many(
        self,
        action: Any,
        repeat_steps: int = 1,
        stop_on_done: bool = True,
        return_substeps: bool = False,
    ) -> Tuple[Any, List[float], bool, bool, dict]:
        """Apply the same action for multiple internal simulator transitions."""

        return self._runtime_service.step_many(
            action,
            repeat_steps=repeat_steps,
            stop_on_done=stop_on_done,
            return_substeps=return_substeps,
        )

    def get_info(self) -> Mapping[Any, Any]:
        """Other information to return from the `citylearn.CityLearnEnv.step` function."""

        return {}

    def _maybe_log_periodic_metrics(self):
        """Lightweight periodic metrics logging for long training runs."""

        interval = max(0, int(self.metrics_log_interval))

        if interval == 0:
            return

        if self.time_step <= 0:
            return

        if self.time_step % interval != 0 and not self.terminated:
            return

        net_series = default_history(self, 'net_electricity_consumption')
        if net_series is None:
            net_series = self.net_electricity_consumption or ()
        cost_series = default_history(self, 'net_electricity_consumption_cost')
        if cost_series is None:
            cost_series = self.net_electricity_consumption_cost or ()
        emission_series = default_history(self, 'net_electricity_consumption_emission')
        if emission_series is None:
            emission_series = self.net_electricity_consumption_emission or ()

        idx = min(self.time_step - 1, len(net_series) - 1)

        if idx < 0:
            return

        LOGGER.info(
            "Episode %s Step %s/%s | net_kwh=%.5f cost=%.5f co2=%.5f",
            self.episode_tracker.episode,
            self.time_step,
            self.time_steps - 1,
            float(net_series[idx]),
            float(cost_series[idx]),
            float(emission_series[idx]),
        )

    def _parse_actions(self, actions: Any) -> List[Mapping[str, float]]:
        """Compatibility wrapper for runtime action parsing service."""

        return self._runtime_service.parse_actions(actions)

    def evaluate(self, control_condition: EvaluationCondition = None, baseline_condition: EvaluationCondition = None, comfort_band: float = None) -> pd.DataFrame:
        r"""Evaluate cost functions at current time step."""

        return self._kpi_service.evaluate_legacy(
            control_condition=control_condition,
            baseline_condition=baseline_condition,
            comfort_band=comfort_band,
            evaluation_condition_cls=EvaluationCondition,
            dynamics_building_cls=DynamicsBuilding,
        )

    def evaluate_v2(
        self,
        control_condition: EvaluationCondition = None,
        baseline_condition: EvaluationCondition = None,
        comfort_band: float = None,
        include_business_as_usual: bool = True,
        include_battery_health_audit: bool = False,
        *,
        progress_callback=None,
    ) -> pd.DataFrame:
        r"""Return the KPI table of the simulation so far, normally called at the end of an episode.

        Parameters
        ----------
        control_condition: EvaluationCondition, optional
            Which series of each building are evaluated as the controlled run. Defaults to the simulated series:
            ``EvaluationCondition.WITH_STORAGE_AND_PV``, or ``WITH_STORAGE_AND_PARTIAL_LOAD_AND_PV`` for buildings
            with LSTM thermal dynamics.
        baseline_condition: EvaluationCondition, optional
            Which counterfactual series the ``*_baseline_*`` and ``*_ratio_to_baseline_*`` KPIs use. Defaults to
            ``EvaluationCondition.WITHOUT_STORAGE_BUT_WITH_PV``, or ``WITHOUT_STORAGE_AND_PARTIAL_LOAD_BUT_WITH_PV``
            for buildings with LSTM thermal dynamics: the same buildings without storage, PV retained.
        comfort_band: float, optional
            Comfort band in degrees Celsius around the set point used by the thermal comfort KPIs. Defaults to each
            building's ``comfort_band`` series.
        include_business_as_usual: bool, default: True
            Also run, or reuse, the native business-as-usual rollout (:py:class:`citylearn.agents.baseline.BusinessAsUsualAgent`
            on the same scenario and window) and add the ``*_business_as_usual_*`` values, deltas and ratios.
            The reference is rebuilt from the schema and the constructor arguments; a `ValueError` names the
            setting when it differs from this environment as captured at its last `reset()`. See the baselines
            guide for the settings that are compared.
        include_battery_health_audit: bool, default: False
            Opt-in flag to append EV battery terminal state-of-health (SOH), capacity fade (kWh and ratio), and
            equivalent full cycles. Defaults to ``False`` so default KPI tables remain unchanged.
        progress_callback: callable, optional
            Keyword-only. Receives scalar stage events while the table is computed. A callback that raises is
            logged and disabled; the table is unaffected, and no events or timings are added to it.

        Returns
        -------
        pandas.DataFrame
            One row per KPI and scope, with the columns:

            * ``cost_function`` (str): the KPI name, ``level_family_subfamily_metric_variant_unit``. The last part
              is the unit, e.g. ``kwh``, ``kw``, ``eur``, ``kgco2``, ``hours`` or ``ratio``.
            * ``value`` (float): the value; NaN when the KPI is undefined for this run, for example a service
              ratio without any event to serve.
            * ``name`` (str): the building name for building rows, ``'District'`` for district rows.
            * ``level`` (str): ``'building'`` or ``'district'``.
            * ``unit`` (str) and ``description`` (str): the unit and English description from the KPI catalogue.
            * ``status`` (str): ``'canonical'`` for the row to report for its question, ``'legacy'`` for an older
              definition kept for comparison with earlier results, ``'deprecated'`` for an alias that returns the
              value of its canonical row, ``'current'`` otherwise.
            * ``replacement`` (str): for ``'legacy'`` and ``'deprecated'`` rows, the name of the canonical row.

            Which KPIs appear depends on the scenario's assets and services. :py:meth:`scorecard` selects the
            default subset. The KPI catalogue lists every name and the KPI reference guide defines every family.
            :py:meth:`citylearn.multi_community.MultiCommunityEnv.evaluate_v2` returns these rows for each
            community, with a ``community_id`` column, plus ``'portfolio'`` rows aggregated from the district rows.
        """

        return self._kpi_service.evaluate_v2(
            control_condition=control_condition,
            baseline_condition=baseline_condition,
            comfort_band=comfort_band,
            include_business_as_usual=include_business_as_usual,
            include_battery_health_audit=include_battery_health_audit,
            evaluation_condition_cls=EvaluationCondition,
            dynamics_building_cls=DynamicsBuilding,
            progress_callback=progress_callback,
        )

    #: KPI names of the default scorecard, in display order. :py:meth:`scorecard` selects these rows.
    SCORECARD_DEFAULT_KPIS: Tuple[str, ...] = CityLearnKPIService.SCORECARD_DEFAULT_KPIS

    def scorecard(self, kpis: pd.DataFrame = None, level: str = None, **evaluate_kwargs: Any) -> pd.DataFrame:
        r"""Return the default scorecard: the rows of :py:meth:`evaluate_v2` named in `SCORECARD_DEFAULT_KPIS`.

        Parameters
        ----------
        kpis: pandas.DataFrame, optional
            A table returned by :py:meth:`evaluate_v2`. When omitted, :py:meth:`evaluate_v2` is called with
            `evaluate_kwargs`.
        level: str, optional
            Keep only ``'district'`` or ``'building'`` rows.
        **evaluate_kwargs: Any
            Arguments of :py:meth:`evaluate_v2`, used only when `kpis` is omitted.

        Returns
        -------
        pandas.DataFrame
            The selected rows, with the columns of :py:meth:`evaluate_v2`, in the order of
            `SCORECARD_DEFAULT_KPIS` and then by building name. A KPI without a meaning in the scenario, such as an
            EV service ratio in a community without EVs, keeps its row with ``NaN`` as its value.
        """

        if kpis is None:
            kpis = self.evaluate_v2(**evaluate_kwargs)
        elif evaluate_kwargs:
            raise TypeError('Pass either kpis or evaluate_v2() arguments to scorecard(), not both.')

        if level is not None and level not in ('district', 'building'):
            raise ValueError(f"level must be 'district', 'building' or None, not {level!r}.")

        order = {name: index for index, name in enumerate(self.SCORECARD_DEFAULT_KPIS)}
        rows = kpis[kpis['cost_function'].isin(order)]

        if level is not None:
            rows = rows[rows['level'] == level]

        return (
            rows.assign(_scorecard_order=rows['cost_function'].map(order))
            .sort_values(['_scorecard_order', 'name'], kind='stable')
            .drop(columns='_scorecard_order')
            .reset_index(drop=True)
        )

    def get_kpi_family_audit(self, *, comfort_band=None, control_condition=None, baseline_condition=None):
        """Return observed populations, thermal service and equity audit evidence."""
        return self._kpi_service.family_audit(comfort_band=comfort_band,
            control_condition=control_condition, baseline_condition=baseline_condition)

    def evaluate_outage_events(self) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Return `(events_df, summary_df)` per-outage-event resilience tables for static topology."""
        return self._kpi_service.evaluate_outage_events()

    def _baseline_ev_charging(self, building: Building) -> np.ndarray:
        """EV charging that the version 2 KPI baseline keeps for `building`: its charging in the ``'full'`` BAU."""

        return self._business_as_usual_baseline_service.ev_charging(building)

    def run_business_as_usual_baseline(self, force: bool = False):
        """Run or return the cached native business-as-usual baseline."""

        return self._business_as_usual_baseline_service.run(force=force)

    def next_time_step(self):
        r"""Advance all buildings to next `time_step`."""

        return self._runtime_service.next_time_step()

    def associate_chargers_to_electric_vehicles(self):
        r"""Associate charger to its corresponding electric_vehicle based on charger simulation state."""

        return self._runtime_service.associate_chargers_to_electric_vehicles()

    def simulate_unconnected_ev_soc(self):
        """Simulate SOC changes for EVs that are not under charger control at t+1."""

        return self._runtime_service.simulate_unconnected_ev_soc()

    def export_final_kpis(
        self,
        model: 'Agent' = None,
        filepath: str = "exported_kpis.csv",
        include_business_as_usual: bool = True,
        export_business_as_usual_timeseries: bool = True,
        kpi_round_decimals: int = None,
        include_battery_health_audit: bool = False,
    ):
        """Export episode KPIs to csv (or parquet with `render_file_format='parquet'`) and their manifest.

        `include_battery_health_audit` adds the opt-in EV battery-health rows of :py:meth:`evaluate_v2`. The
        manifest (``exported_kpis.manifest.json``) records it with `include_business_as_usual` and
        `kpi_round_decimals` under ``kpi_export``. Returns the manifest.
        """

        return self._episode_exporter.export_final_kpis(
            model=model,
            filepath=filepath,
            include_business_as_usual=include_business_as_usual,
            export_business_as_usual_timeseries=export_business_as_usual_timeseries,
            kpi_round_decimals=kpi_round_decimals,
            include_battery_health_audit=include_battery_health_audit,
        )

    def plan_final_episode_exports(self, episodes: int = None):
        """Plan automatic exports for the final episode in the next ``episodes`` resets."""

        previous = getattr(self, '_final_export_episode_index', None)

        if episodes is None:
            self._final_export_episode_index = None
            return previous

        episodes = int(episodes)
        if episodes <= 0:
            raise ValueError(f'episodes must be >= 1, got {episodes}.')

        current_episode = int(getattr(self.episode_tracker, 'episode', -1))
        self._final_export_episode_index = current_episode + episodes
        return previous

    def _should_export_current_episode(self) -> bool:
        if not self.export_only_final_episode:
            return True

        final_episode_index = getattr(self, '_final_export_episode_index', None)
        if final_episode_index is None:
            return True

        current_episode = int(getattr(self.episode_tracker, 'episode', -1))
        return current_episode >= int(final_episode_index)

    def render(self):
        """Render current state of the environment to CSV outputs."""

        return self._episode_exporter.render()

    def _export_episode_render_data(self, final_index: int):
        """Export full episode render rows in one pass for `render_mode='end'`."""

        return self._episode_exporter.export_episode_render_data(final_index)

    def _save_to_csv(self, filename, data):
        """Compatibility wrapper for tests and internal legacy calls."""

        return self._episode_exporter.save_to_csv(filename, data)

    def _flush_render_buffer(self):
        """Write any buffered render rows to disk."""

        return self._episode_exporter.flush_render_buffer()

    def _write_render_rows(self, filename: str, rows: List[Mapping[str, Any]]):
        """Compatibility wrapper for tests and internal legacy calls."""

        return self._episode_exporter.write_render_rows(filename, rows)

    def _parse_render_start_date(self, start_date: Union[str, datetime.date]) -> datetime.date:
        """Return a valid start date for rendering timestamps."""

        return EpisodeExporter.parse_render_start_date(start_date)

    def _ensure_render_output_dir(self, *, ensure_exists: bool = True):
        """Prepare the render output directory and optionally create it on disk."""

        return self._episode_exporter.ensure_output_dir(ensure_exists=ensure_exists)

    def _get_iso_timestamp(self):
        return self._episode_exporter.get_iso_timestamp()

    def _override_render_time_step(self, index: int):
        return self._episode_exporter.override_render_time_step(index)

    @staticmethod
    def _restore_render_time_step(snapshot):
        return EpisodeExporter.restore_render_time_step(snapshot)

    def close(self):
        """Flush pending render rows before closing the environment."""

        if hasattr(self, '_episode_exporter'):
            self._flush_render_buffer()

        return super().close()

    def reset(self, seed: int = None, options: Mapping[str, Any] = None) -> Tuple[Any, dict]:
        r"""Reset `CityLearnEnv` to initial state.

        Parameters
        ----------
        seed: int, optional
            New :code:`citylearn.CityLearnEnv.random_seed`. The per-episode random streams (EV drift,
            occupant interactions, stochastic outages) restart at the key of episode 0. Parameters drawn
            when the environment was built keep their values and the episode window still advances, so
            only on a new environment built with the same seed does this repeat its first episode. Pass a
            seed to the first reset only; a seed at every reset repeats the same streams in every episode.
        options: Mapping[str, Any], optional
            Optional ``episode_index`` selects a specific episode split for replay.
        
        Returns
        -------
        observations: List[List[float]]
            :attr:`observations`.
        info: dict
            A dictionary that may contain additional information regarding the reason for a `terminated` signal.
            `info` contains auxiliary diagnostic information (helpful for debugging, learning, and logging).
            Override :meth"`get_info` to get custom key-value pairs in `info`.
        """

        # Taken before anything is reset: the EV SOC at the end of the episode that is ending.
        previous_episode_end = self._ev_soc_carryover_end_state()

        # object reset
        super().reset()
        self._final_kpis_exported = False
        if hasattr(self, '_business_as_usual_baseline_service'):
            self._business_as_usual_baseline_service.clear()

        # update seed
        if seed is not None:
            self.random_seed = seed
        else:
            pass

        # Gymnasium API: reset(seed=...) also seeds the environment's own `np_random` generator.
        Env.reset(self, seed=seed)

        # update time steps for time series
        self._episode_index_explicit = bool(options and 'episode_index' in options)
        if self._episode_index_explicit:
            self.episode_tracker.set_next_episode_index(options['episode_index'])
        self.episode_tracker.next_episode(
            self.episode_time_steps,
            self.rolling_episode_split,
            self.random_episode_split,
            self.random_seed,
            self.episode_split_boundary,
        )
        # Episode key of the per-episode streams: an explicit seed restarts them at the key of the first
        # episode of an env built with that seed (construction-time draws and the window are not reset);
        # the native BAU sidecar takes the key of the episode it evaluates.
        stream_episode = getattr(self, '_random_stream_episode_override', None)
        self.episode_tracker.random_stream_episode = (
            stream_episode if stream_episode is not None else 0 if seed is not None else self.episode_tracker.episode
        )

        self._trip_energy_vehicle_ids = getattr(
            self, '_schema_trip_energy_vehicle_ids', self._trip_energy_vehicle_ids,
        )
        if self.topology_mode == 'dynamic':
            self._topology_service.reset()
            self._runtime_service.refresh_trip_energy_vehicles()
            if seed is not None:
                self.random_seed = seed
        else:
            for building in self.buildings:
                building.reset()

            for ev in self.electric_vehicles:
                ev.reset()

        self._ev_soc_carryover_reset(previous_episode_end)
        self._runtime_service.reset_mobility_trace()
        self._demand_response_service.reset()
        self._robustness_service.reset()
        # External chargers start away; the mobility provider writes time step 0 before association.
        self._mobility_service.reset()
        self.associate_chargers_to_electric_vehicles()
        self._provenance_service.reset()
        from citylearn.internal.comparison import equipment, inventory, reference_configuration
        self._comparison_initial_inventory = inventory(self)
        self._comparison_initial_configuration = reference_configuration(self)
        # Taken here because the dynamic topology adds and removes devices during the episode.
        self._comparison_initial_equipment = equipment(self)
        self._last_community_market_settlement = []
        self._community_market_settlement_history = MarketSettlementHistory()
        self._community_market_service.reset()
        from citylearn.internal.market_config import market_configuration
        self._comparison_initial_market = market_configuration(self)

        # reset reward function (does nothing by default)
        self.reward_function.reset()

        # variable reset
        # Histories are preallocated for the episode; they grow by doubling if a run exceeds it.
        self._rewards_history = RowHistory(self.time_steps + 1)
        self._rewards_history.append([])
        self._net_electricity_consumption_history = ScalarHistory(self.time_steps)
        self._net_electricity_consumption_cost_history = ScalarHistory(self.time_steps)
        self._net_electricity_consumption_emission_history = ScalarHistory(self.time_steps)
        if getattr(self, 'district_electrical_service_enabled', False):
            from citylearn.internal.electrical_limits import validate_district_feeder_schedule_bounds
            validate_district_feeder_schedule_bounds(
                self._district_electrical_service_parsed,
                simulation_start_time_step=self.episode_tracker.simulation_start_time_step,
                simulation_end_time_step=self.episode_tracker.simulation_end_time_step,
                episode_start_time_step=self.episode_tracker.episode_start_time_step,
                episode_end_time_step=self.episode_tracker.episode_end_time_step,
            )
            feeder_steps = max(int(self.episode_tracker.episode_time_steps), 1)
            self._feeder_import_exceedance_kw = np.zeros(feeder_steps, dtype='float64')
            self._feeder_export_exceedance_kw = np.zeros(feeder_steps, dtype='float64')
            self._feeder_recorded_length = 0
        else:
            self._feeder_import_exceedance_kw = None
            self._feeder_export_exceedance_kw = None
            self._feeder_recorded_length = 0
        self._observations_cache = None
        self._observations_cache_time_step = -1
        self._reset_seed_explicit = seed is not None
        self._ev_drift_generators = {}

        # Each EV draws from its own stream (see `CityLearnRuntimeService.ev_drift_generator`);
        # this identifies the episode's streams in metadata and comparisons.
        self._ev_drift_seed = random_streams.stream_id(
            self.random_seed, random_streams.EV_AWAY_SOC_DRIFT, self.episode_tracker.random_stream_episode,
            *random_streams.namespace_parts(self.random_stream_namespace),
        )
        self._render_buffer.clear()
        self._episode_exporter.start_run()
        self._refresh_action_cache()
        self.update_variables()
        if hasattr(self, '_physics_invariant_service') and self._physics_invariant_service is not None:
            self._physics_invariant_service.reset()
        if bool(getattr(self, 'physics_invariant_checks', False)):
            self._physics_invariant_service.assert_step_invariants(int(self.time_step))
        if self.interface == 'entity':
            self._entity_service.reset()
        else:
            # The flat interface reads no entity tables. A baseline that does builds the layout on its first read.
            self._entity_service.invalidate()
        self._robustness_service.validate_targets()
        self.reward_function.env_metadata = self.get_metadata()

        return self.observations, self.get_info()

    def _apply_declared_inactive_observations(self, inactive_observations):
        """Ensure declared inactive observations also disable constraint-derived flat observations."""

        buildings_schema = self.schema.get('buildings', {}) if isinstance(self.schema, Mapping) else {}
        per_building_override = (
            isinstance(inactive_observations, list)
            and len(inactive_observations) > 0
            and isinstance(inactive_observations[0], list)
        )
        for idx, building in enumerate(self._all_buildings):
            if inactive_observations is not None:
                b_inactive = inactive_observations[idx] if per_building_override else inactive_observations
            else:
                b_schema = buildings_schema.get(building.name, {}) if isinstance(buildings_schema, Mapping) else {}
                b_inactive = b_schema.get('inactive_observations') if isinstance(b_schema, Mapping) else None
            inactive_set = set(b_inactive or ())
            building._declared_inactive_observations = inactive_set
            if not inactive_set:
                continue
            changed = False
            for key in inactive_set:
                if key in building.observation_metadata and building.observation_metadata[key]:
                    building.observation_metadata[key] = False
                    changed = True
            if changed:
                building.observation_space = building.estimate_observation_space(include_all=False, normalize=False)

    @staticmethod
    def _classify_charger_departure_zero_based(sim) -> bool | None:
        """Return True for 0-based, False for explicit 1-based, or None when no departure transition is observed."""

        if sim is None:
            return None
        if is_external_schedule(sim):
            return False
        states = getattr(sim, '_electric_vehicle_charger_state', None)
        departures = getattr(sim, '_electric_vehicle_departure_time', None)
        if states is None or departures is None:
            states = getattr(sim, 'electric_vehicle_charger_state', ())
            departures = getattr(sim, 'electric_vehicle_departure_time', ())
        states_arr = np.asarray(states, dtype=float)
        dep_arr = np.asarray(departures, dtype=float)
        n = min(states_arr.size, dep_arr.size)
        if n <= 0:
            return None
        states_arr = states_arr[:n]
        dep_arr = dep_arr[:n]
        valid = (states_arr == 1.0) & np.isfinite(dep_arr) & (dep_arr >= 0.0)
        if not np.any(valid):
            return None
        if bool(np.any(dep_arr[valid] <= 1.0e-9)):
            return True
        if n >= 2:
            transitions = (
                (states_arr[:-1] == 1.0)
                & (states_arr[1:] != 1.0)
                & np.isfinite(dep_arr[:-1])
                & (dep_arr[:-1] >= 0.0)
            )
            if bool(np.any(transitions)):
                return False
        return None

    @classmethod
    def _detect_ev_departure_zero_based(cls, buildings) -> bool:
        """Detect env-level 0-based EV departure countdown convention across all chargers."""

        for building in buildings or ():
            for charger in getattr(building, 'electric_vehicle_chargers', None) or ():
                if cls._classify_charger_departure_zero_based(getattr(charger, 'charger_simulation', None)) is True:
                    return True
        return False

    def _ev_soc_carryover_end_state(self) -> Union[Mapping[str, Any], None]:
        """The window and the EV SOC at the last row of the current episode, if it ran to that row."""

        tracker = self.episode_tracker
        start, end = tracker.episode_start_time_step, tracker.episode_end_time_step
        if not self.ev_soc_carryover or start is None or end is None or self.time_step != end - start:
            return None

        # Devices stop at the last control step: its SOC is the one reached at the episode's last row.
        soc = {}
        degraded_capacity = {}
        last_step = {}
        started_ev_ids = (
            set(getattr(self._topology_service, '_started_ev_ids', ()) or ())
            if getattr(self, 'topology_mode', 'static') == 'dynamic'
            else None
        )
        for ev in list(getattr(self, '_all_electric_vehicles', None) or self.electric_vehicles or []):
            if started_ev_ids is not None and ev.name not in started_ev_ids:
                continue
            index = int(ev.battery.time_step)
            if index < len(ev.battery.soc) and np.isfinite(ev.battery.soc[index]):
                soc[ev.name] = float(ev.battery.soc[index])
                last_step[ev.name] = int(start) + index
            deg = getattr(ev.battery, 'degraded_capacity', None)
            if deg is not None and np.isfinite(float(deg)):
                degraded_capacity[ev.name] = float(deg)

        carryover_ctx = getattr(self, '_ev_soc_carryover_context', None) or {}
        chain_start = int(
            carryover_ctx.get('chain_start', start)
            if carryover_ctx.get('carried_in', False)
            else start
        )
        return dict(
            start=int(start), end=int(end), soc=soc, degraded_capacity=degraded_capacity, last_step=last_step,
            chain_start=chain_start,
            trace_visits=sorted(self._runtime_service._trace_visits),
            terminal_trips=self._runtime_service.terminal_trips.copy(),
            terminal_trip_references=self._runtime_service.terminal_trip_references.copy(),
        )

    def _ev_soc_carryover_applies(self) -> bool:
        """Whether the split mode can carry EV SOC: sequential and explicit-list splits, not random or rolling ones."""

        if self.random_episode_split:
            return False
        # Rolling is ignored for explicit lists, as in `EpisodeTracker.next_episode`.
        return isinstance(self.episode_time_steps, list) or not self.rolling_episode_split

    def _ev_soc_carryover_start_after(self, end: int) -> int:
        """Row where an episode that continues one ending on row `end` starts, for the split boundary."""

        return int(end) if self.episode_split_boundary == 'shared' else int(end) + 1

    def _ev_soc_carryover_next_start(self) -> Union[int, None]:
        """First row of the episode that follows the current one when episodes are taken in order, else `None`."""

        if hasattr(self, '_inherited_next_episode_start'):
            return self._inherited_next_episode_start

        tracker = self.episode_tracker
        start = tracker.episode_start_time_step
        if self.random_episode_split:
            return None

        if isinstance(self.episode_time_steps, list):
            splits = tracker.validate_episode_splits(self.episode_time_steps)
            index = int(tracker.episode) % len(splits)
            return int(splits[index + 1][0]) if index + 1 < len(splits) else None

        if self.rolling_episode_split:
            return None

        length = int(self.episode_time_steps)
        step = max(length - 1, 1) if self.episode_split_boundary == 'shared' else length
        next_start = int(start) + step
        return next_start if next_start + length - 1 <= tracker.simulation_end_time_step else None

    def _ev_soc_carryover_reset(self, previous_episode_end: Union[Mapping[str, Any], None]):
        """Set the EV SOC carried from the previous episode and the KPI context of the new episode.

        The context says whether the episode starts from carried SOC, which sessions continue across its
        first row, and the largest departure countdown its last step counts (see
        `CityLearnKPIService._ev_last_step_countdown`). The native BAU reference takes the evaluated env's
        context, so that it starts from the same state and counts departures the same way.
        """

        if not self.ev_soc_carryover:
            self._ev_soc_carryover_context = None
            return

        if not self._ev_soc_carryover_applies() and not getattr(self, '_ev_soc_carryover_warned', False):
            self._ev_soc_carryover_warned = True
            warnings.warn(
                'ev_soc_carryover has no effect with random or rolling episode splits: every episode starts '
                'from the schedule SOC. Use sequential splits or an explicit list of episode_time_steps.',
                UserWarning,
                stacklevel=3,
            )

        inherited = getattr(self, '_ev_soc_carryover_inherited', None)
        if inherited is not None:
            context = deepcopy(inherited)
        else:
            tracker = self.episode_tracker
            start, end = int(tracker.episode_start_time_step), int(tracker.episode_end_time_step)
            # Random and rolling splits never carry, even when a pick happens to follow the previous
            # episode, so those episodes stay independent. An explicit list carries only when the window
            # starts exactly where the previous one ends for the split boundary.
            carried = (
                self._ev_soc_carryover_applies()
                and previous_episode_end is not None
                and start == self._ev_soc_carryover_start_after(previous_episode_end['end'])
                and start > previous_episode_end['start']
            )
            continuing = []
            if carried:
                kpi = self._kpi_service
                for building in self.buildings:
                    for charger in building.electric_vehicle_chargers or []:
                        sim = charger.charger_simulation
                        if kpi._ev_session_connected_before_window(sim):
                            continuing.append(str(sim.electric_vehicle_id[0]).strip())
            carried_soc = {}
            carried_degraded_capacity = {}
            boundary_unserved_trip_kwh = 0.0
            boundary_depleted_trips = 0
            chain_start = int(previous_episode_end.get('chain_start', previous_episode_end['start'])) if carried else int(start)
            chain_trace_visits = set(previous_episode_end.get('trace_visits') or ()) if carried else set()
            if carried:
                raw_soc = previous_episode_end['soc']
                raw_last = previous_episode_end.get('last_step') or {}
                terminal_trips = previous_episode_end.get('terminal_trips') or {}
                terminal_trip_references = previous_episode_end.get('terminal_trip_references') or {}
                previous_capacity = previous_episode_end.get('degraded_capacity') or {}
                default_last = int(previous_episode_end['end']) - 1
                # Apply the exact number of standby-loss steps between the last executed control step
                # and the next episode start (1 step for shared splits, 2 steps for disjoint splits).
                ev_by_name = {
                    ev.name: ev
                    for ev in list(getattr(self, '_all_electric_vehicles', None) or self.electric_vehicles or [])
                }
                for ev_name, soc_val in raw_soc.items():
                    ev = ev_by_name.get(ev_name)
                    loss = float(ev.battery.step_loss_fraction) if ev is not None else 0.0
                    ev_last = int(raw_last.get(ev_name, default_last))
                    gap_steps = max(start - ev_last, 0)
                    if ev is not None and ev_name in terminal_trips and start > int(previous_episode_end['end']):
                        # The terminal row lies outside both disjoint control windows. Apply
                        # its trip at that row, between the surrounding standby losses.
                        until_trip = max(int(previous_episode_end['end']) - ev_last, 0)
                        before_trip = float(np.float32(min(max(float(soc_val) * (1.0 - loss) ** until_trip, 0.0), 1.0)))
                        boundary_restart = chain_start > 0 and ev_name not in chain_trace_visits
                        if boundary_restart and ev_name in terminal_trip_references:
                            deg_cap = float(previous_capacity.get(ev_name, ev.battery.degraded_capacity))
                            cap = float(ev.battery.capacity)
                            ceiling = min(float(getattr(ev.battery, 'max_soc', 1.0)), deg_cap / cap) if cap > 0.0 else 1.0
                            soc_val = float(min(max(float(terminal_trip_references[ev_name]), 0.0), ceiling))
                        else:
                            soc_val, unserved_kwh, depleted_count = self._runtime_service.evaluate_trip_arrival(
                                ev.battery, before_trip, terminal_trips[ev_name], degraded_capacity=previous_capacity.get(ev_name),
                            )
                            boundary_unserved_trip_kwh += float(unserved_kwh)
                            boundary_depleted_trips += int(depleted_count)
                        chain_trace_visits.add(ev_name)
                        gap_steps -= until_trip
                    carried_soc[ev_name] = float(min(max(float(soc_val) * ((1.0 - loss) ** gap_steps), 0.0), 1.0))
                carried_degraded_capacity = {
                    ev_name: float(deg_val)
                    for ev_name, deg_val in previous_capacity.items()
                }
            next_start = self._ev_soc_carryover_next_start()
            context = dict(
                carried_in=bool(carried),
                soc=carried_soc,
                degraded_capacity=carried_degraded_capacity,
                continuing=sorted(continuing),
                chain_start=int(chain_start),
                trace_visits=sorted(chain_trace_visits),
                boundary_unserved_trip_kwh=float(boundary_unserved_trip_kwh),
                boundary_depleted_trips=int(boundary_depleted_trips),
                # A session still connected on the next episode's first row is scored there, with the
                # carried SOC, so the last step only counts those that leave before that row.
                last_step_countdown=(
                    0.0
                    if next_start is not None and next_start == self._ev_soc_carryover_start_after(end)
                    else 1.0
                ),
            )

        self._ev_soc_carryover_context = context
        carried_deg = context.get('degraded_capacity') or {}
        for ev in list(getattr(self, '_all_electric_vehicles', None) or self.electric_vehicles or []):
            if ev.name in carried_deg and hasattr(ev.battery, '_capacity_history'):
                deg_val = float(carried_deg[ev.name])
                if np.isfinite(deg_val) and deg_val >= 0.0:
                    ev.battery._capacity_history = array('d', [min(deg_val, float(ev.battery.capacity))])
                    cbs = getattr(ev.battery, 'capacity_before_step', None)
                    if cbs is not None and len(cbs) > 0:
                        cbs[0] = float(ev.battery.degraded_capacity)
            if ev.name in context['soc']:
                ev.battery.force_set_soc(context['soc'][ev.name])

    def _configure_community_market(self):
        config = {}
        if isinstance(self.schema, dict):
            config = self.schema.get('community_market', {})

        # Invalid settings raise instead of being ignored or replaced by defaults (#366).
        from citylearn.internal.market_config import parse_community_market
        known_names = self._community_market_service._known_building_names_from_schema(
            getattr(self, '_all_buildings', None) or getattr(self, 'buildings', None) or ()
        )
        parsed = parse_community_market(config, known_names if known_names else None)
        self.community_market_enabled = bool(parsed['enabled'])
        self.community_market_type = parsed['type']
        self.community_market_sell_ratio = parsed['local_price_ratio_to_grid_import']
        self.community_market_grid_export_price = parsed['grid_export_price']
        self.community_market_settlement_version = parsed['settlement_version']
        from citylearn.community_dataset import configure_tariffs
        configure_tariffs(self, parsed['tariff_files'], parsed['local_trading_enabled'])
        self.community_market_import_member_weights = parsed['import_member_weights']
        kpis_parsed = parsed['kpis']
        self.community_market_kpi_local_traded_enabled = bool(kpis_parsed['community_local_traded_enabled'])
        self.community_market_kpi_self_consumption_enabled = bool(kpis_parsed['community_self_consumption_enabled'])
        self._community_market_service.configure(
            enabled=self.community_market_enabled,
            mechanism_type=self.community_market_type,
            mechanism=parsed['mechanism'],
        )
        all_buildings = getattr(self, '_all_buildings', None) or getattr(self, 'buildings', None)
        if all_buildings:
            self._community_market_service.initialize_buildings(all_buildings)

    @property
    def community_market_mechanism(self):
        """Active or configured :class:`citylearn.market.MarketMechanism` instance (or ``None``)."""
        service = getattr(self, '_community_market_service', None)
        return None if service is None else service.mechanism

    @property
    def community_market_settlement_history(self):
        """Detached step-by-step settlement records over executed intervals."""
        history = getattr(self, '_community_market_settlement_history', None)
        if history is None:
            return []
        executed_end = max(min(int(getattr(self, 'time_step', 0) or 0), len(history)), 0)
        return history[:executed_end]

    @property
    def community_market_clearing_history(self):
        """Detached step-by-step auction clearing, bid, and order-book records over executed intervals."""
        service = getattr(self, '_community_market_service', None)
        if service is None:
            return []
        return service.clearing_history

    def update_variables(self):
        """Update district-level aggregate variables."""

        return self._runtime_service.update_variables()

    def load_agent(self, agent: Union[str, 'Agent'] = None, **kwargs) -> Union[Any, 'Agent']:
        """Return :class:`Agent` or sub class object as defined by the `schema`.

        Parameters
        ----------
        agent: Union[str, 'citylearn.agents.base.Agent], optional
            Agent class or string describing path to agent class, e.g. 'citylearn.agents.base.NoControlAgent'.
            If a value is not provided, defaults to the agent defined in the schema:agent:type.

        **kwargs : dict
            Agent initialization attributes. For most agents e.g. CityLearn and Stable-Baselines3 agents,
            an intialized :py:attr:`env` must be parsed to the agent :py:meth:`init` function.
            When `agent` is not provided, these update the schema:agent:attributes instead of replacing them.
        
        Returns
        -------
        agent: Agent
            Initialized agent.
        """

        # set agent class
        if agent is not None:
            agent_type = agent

            if not isinstance(agent_type, str):
                agent_type = [agent_type.__module__] + [agent_type.__name__]
                agent_type = '.'.join(agent_type)

            else:
                pass

        # set agent init attributes
        else:
            agent_type = self.schema['agent']['type']

        if agent is None:
            # The schema's agent keeps its schema attributes when keyword arguments, e.g. a wrapped `env`, are passed.
            agent_attributes = {**(self.schema['agent'].get('attributes') or {}), **kwargs}

        else:
            agent_attributes = dict(kwargs)

        if 'env' not in agent_attributes:
            agent_attributes['env'] = self

        agent_module = '.'.join(agent_type.split('.')[0:-1])
        agent_name = agent_type.split('.')[-1]
        agent_constructor = getattr(importlib.import_module(agent_module), agent_name)
        agent = agent_constructor(**agent_attributes)

        return agent

    def _load(self, schema: Mapping[str, Any], **kwargs) -> Tuple[Union[Path, str], List[Building], List[ElectricVehicle], Union[int, List[Tuple[int, int]]], bool, bool, float, RewardFunction, bool, List[str], EpisodeTracker]:
        """Compatibility wrapper for schema loading service."""

        return self._loading_service.load(schema, **kwargs)

    def _load_building(self, index: int, building_name: str, schema: dict, episode_tracker: EpisodeTracker, pv_sizing_data: pd.DataFrame, battery_sizing_data: pd.DataFrame, **kwargs) -> Building:
        """Compatibility wrapper for building loading service."""

        return self._loading_service.load_building(
            index,
            building_name,
            schema,
            episode_tracker,
            pv_sizing_data,
            battery_sizing_data,
            **kwargs,
        )

    def process_metadata(self, schema, building_schema, chargers_list, deferrable_appliances_list, escalators_list, index, energy_simulation: EnergySimulation, **kwargs):
        """Compatibility wrapper for metadata processing service."""

        return self._loading_service.process_metadata(
            schema,
            building_schema,
            chargers_list,
            deferrable_appliances_list,
            escalators_list,
            index,
            energy_simulation,
            **kwargs,
        )

    def _load_electric_vehicle(self, electric_vehicle_name: str, schema: dict, electric_vehicle_schema: dict, episode_tracker: EpisodeTracker, time_step_ratio) -> ElectricVehicle:
        """Compatibility wrapper for electric vehicle loading service."""

        return self._loading_service.load_electric_vehicle(
            electric_vehicle_name,
            schema,
            electric_vehicle_schema,
            episode_tracker,
            time_step_ratio,
        )

    def _load_deferrable_appliance(
        self,
        appliance_name: str,
        building_name: str,
        schema: dict,
        appliance_schema: dict,
        episode_tracker: EpisodeTracker
    ) -> DeferrableAppliance:
        """Compatibility wrapper for deferrable appliance loading service."""

        return self._loading_service.load_deferrable_appliance(
            appliance_name,
            building_name,
            schema,
            appliance_schema,
            episode_tracker,
        )

    def _load_washing_machine(self, *args, **kwargs):
        return self._loading_service.load_washing_machine(*args, **kwargs)

    def __str__(self) -> str:
        """
        Return a string representation of the current simulation state.

        Useful for logging or quick inspection of internal values.
        """
        return str(self.as_dict())

    def as_dict(self) -> dict:
        """
        Convert the current simulation state to a dictionary.

        This includes key performance indicators such as energy usage, emissions, 
        and electricity pricing at the current time step.

        Returns
        -------
        dict
            Dictionary with energy and environmental metrics for the current step.
        """
        net_series = default_history(self, 'net_electricity_consumption')
        if net_series is None:
            net_series = self.net_electricity_consumption or ()
        emission_series = default_history(self, 'net_electricity_consumption_emission')
        if emission_series is None:
            emission_series = self.net_electricity_consumption_emission or ()
        cost_series = default_history(self, 'net_electricity_consumption_cost')
        if cost_series is None:
            cost_series = self.net_electricity_consumption_cost or ()

        if len(net_series) == 0:
            idx = 0
        else:
            idx = max(0, min(self.time_step, len(net_series) - 1))

        def _safe_value(series, index: int) -> float:
            return float(series[index]) if 0 <= index < len(series) else 0.0

        self_consumption = 0.0
        stored_energy = 0.0
        total_solar_generation = 0.0

        for building in self.buildings:
            self_consumption += (
                _safe_value(building.energy_from_electrical_storage, idx)
                + _safe_value(building.energy_from_cooling_storage, idx)
                + _safe_value(building.energy_from_heating_storage, idx)
                + _safe_value(building.energy_from_dhw_storage, idx)
            )
            stored_energy += _safe_value(building.energy_to_electrical_storage, idx)
            total_solar_generation += _safe_value(building.solar_generation, idx)

        return {
            "Net Electricity Consumption-kWh": _safe_value(net_series, idx),
            "Self Consumption-kWh": self_consumption,
            "Stored energy by community- kWh": stored_energy,
            "Total Solar Generation-kWh": total_solar_generation,
            "CO2-kg_co2": _safe_value(emission_series, idx),
            "Price-$": _safe_value(cost_series, idx),
        }
def _unknown_dataset_message(name: str, dataset_names: List[str]) -> str:
    """Name the closest dataset names for a schema string that is neither a dataset name nor a file."""

    import difflib

    matches = difflib.get_close_matches(name, dataset_names, n=3, cutoff=0.6)
    suggestion = f" Did you mean {' or '.join(repr(m) for m in matches)}?" if matches else ''

    return (
        f"'{name}' is neither the name of a CityLearn dataset nor an existing schema file path.{suggestion} "
        'Call citylearn.data.DataSet().get_dataset_names() for the list of dataset names, or pass the path of a '
        'schema.json file or a schema dict.'
    )


class Error(Exception):
    """Base class for other exceptions."""

class UnknownSchemaError(Error):
    """Raised when a schema is not a data set name, dict nor filepath."""
    __MESSAGE = 'Unknown schema parsed into constructor. Schema must be name of CityLearn data set,'\
        ' a filepath to JSON representation or `dict` object of a CityLearn schema.'\
        ' Call citylearn.data.DataSet().get_dataset_names() for the list of available CityLearn data sets.'

    def __init__(self,message=None):
        super().__init__(self.__MESSAGE if message is None else message)
