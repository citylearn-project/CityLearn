# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Explicit physical and economic contracts for inventory-derived datasets.

Legacy schemas are unchanged. Prices are EUR/kWh and timeseries are indexed by
absolute dataset time, including an episode's start offset.
"""
import math
from pathlib import Path
import numpy as np
import pandas as pd
from citylearn.energy_model import Battery
from citylearn.building import Building
from citylearn.utilities import parse_bool


class InventoryBuilding(Building):
    """Versioned loader for inventory scenarios; older runtimes fail explicitly."""


class InventoryEVBuilding(InventoryBuilding):
    """Requires the EV battery loader contract introduced in version 1.8.2."""


class RuntimeEVBuilding(InventoryEVBuilding):
    """Runtime EV datasets require arrival observations fixed in version 1.8.3."""


class InventoryBattery(Battery):
    """Battery with declared asymmetric powers, SOC range and efficiencies."""
    def __init__(self, max_charge_kw, max_discharge_kw, min_soc=0.0, max_soc=1.0,
                 charging_efficiency=1.0, discharging_efficiency=1.0, **kwargs):
        values = [max_charge_kw, max_discharge_kw, min_soc, max_soc,
                  charging_efficiency, discharging_efficiency]
        if not all(math.isfinite(float(v)) for v in values):
            raise ValueError('Battery parameters must be finite')
        if max_charge_kw <= 0 or max_discharge_kw < 0 or not 0 <= min_soc < max_soc <= 1:
            raise ValueError('Invalid battery power or SOC limits')
        if not 0 < charging_efficiency <= 1 or not 0 < discharging_efficiency <= 1:
            raise ValueError('Battery efficiencies must be in (0, 1]')
        self.max_charge_kw = float(max_charge_kw)
        self.max_discharge_kw = float(max_discharge_kw)
        self.max_soc = float(max_soc)
        self.charging_efficiency = float(charging_efficiency)
        self.discharging_efficiency = float(discharging_efficiency)
        self._charging = True
        kwargs.update(nominal_power=max(max_charge_kw, max_discharge_kw),
                      depth_of_discharge=1.0-min_soc, efficiency=charging_efficiency**2)
        kwargs.setdefault('capacity_power_curve', [[0.0, 1.0], [1.0, 1.0]])
        kwargs.setdefault('power_efficiency_curve', [[0.0, charging_efficiency**2], [1.0, charging_efficiency**2]])
        kwargs.setdefault('capacity_loss_coefficient', 0.0)
        kwargs.setdefault('loss_coefficient', 0.0)
        super().__init__(**kwargs)
        if not min_soc <= self.initial_soc <= max_soc:
            raise ValueError('Initial battery SOC is outside its declared limits')

    def get_max_input_power(self, energy_init=None):
        energy_init = self.energy_init if energy_init is None else energy_init
        headroom = max(0.0, self.capacity*self.max_soc-energy_init)
        return min(self.max_charge_kw, super().get_max_input_power(energy_init),
                   headroom/self.charging_efficiency*3600/self.seconds_per_time_step)

    def get_max_output_power(self, energy_init=None):
        return min(self.max_discharge_kw, Battery.get_max_output_power(self, energy_init))

    def _step_share_power(self, charging, energy_init):
        if charging:
            # The charge power limits only: the SOC headroom limits the energy, not the transfer rate.
            return min(self.max_charge_kw, Battery.get_max_input_power(self, energy_init))
        return super()._step_share_power(charging, energy_init)

    def get_current_efficiency(self, power):
        return (self.charging_efficiency if self._charging else self.discharging_efficiency)**2

    def charge(self, energy):
        self._charging = energy >= 0
        super().charge(energy)

    def preview_charge(self, energy):
        charging = self._charging
        self._charging = energy >= 0
        try:
            return super().preview_charge(energy)
        finally:
            self._charging = charging

    def force_set_soc(self, soc):
        if np.isfinite(soc) and 0.0 <= soc <= 1.0 and float(soc) > self.max_soc:
            limit = np.float32(self.max_soc)
            if float(limit) > self.max_soc:
                limit = np.nextafter(limit, np.float32(0.0))
            soc = float(limit)
        super().force_set_soc(soc)

    def get_metadata(self):
        return {**super().get_metadata(), 'max_charge_kw': self.max_charge_kw,
                'max_discharge_kw': self.max_discharge_kw, 'max_soc': self.max_soc,
                'charging_efficiency': self.charging_efficiency,
                'discharging_efficiency': self.discharging_efficiency}


def configure_tariffs(env, tariff_files=None, local_trading_enabled=True):
    """Load portable per-building tariffs once; invalid explicit data fails closed."""
    if isinstance(tariff_files, dict) and ('tariff_files' in tariff_files or 'attributes' in tariff_files or 'enabled' in tariff_files):
        source = tariff_files.get('attributes') if isinstance(tariff_files.get('attributes'), dict) else tariff_files
        local_trading_enabled = source.get('local_trading_enabled', True)
        tariff_files = source.get('tariff_files')
    env.community_tariffs = {}
    root = Path(getattr(env, 'root_directory', None) or env.schema.get('root_directory') or '.').resolve()
    for name, filename in (tariff_files or {}).items():
        path = (root/filename).resolve()
        if root not in path.parents:
            raise ValueError('Community tariff files must be inside the dataset')
        frame = pd.read_csv(path)
        required = ['grid_export_price', 'community_buy_price', 'community_sell_price']
        if any(c not in frame for c in required):
            raise ValueError('Community tariff file lacks required columns')
        values = frame[required].to_numpy(dtype=float)
        if not len(values) or not np.isfinite(values).all():
            raise ValueError('Community tariffs must be finite and nonempty')
        env.community_tariffs[name] = values
    # parse_bool, as for 'enabled': bool('false') is True.
    # An explicit null keeps its previous meaning (bool(None) is False).
    env.community_market_local_enabled = False if local_trading_enabled is None else parse_bool(
        local_trading_enabled, default=True, path='community_market.attributes.local_trading_enabled'
    )


def settlement_price_arrays(env, name, time_steps, grid_import_prices):
    """`settlement_prices` for many steps of one member: grid export, local buy and local sell price arrays."""
    time_steps = np.asarray(time_steps, dtype='int64')
    grid_import_prices = np.asarray(grid_import_prices, dtype='float64')
    tariffs = getattr(env, 'community_tariffs', {}).get(name)
    ratio = getattr(env, 'community_market_sell_ratio', None)
    if tariffs is None and type(ratio) in (float, int, np.float64):
        local = ratio*grid_import_prices
        export = np.full(len(time_steps), float(getattr(env, 'community_market_grid_export_price', 0.0)), dtype='float64')
        return export, local, local
    if tariffs is not None:
        offset = int(getattr(getattr(env, 'episode_tracker', None), 'episode_start_time_step', 0) or 0)
        index = offset + time_steps
        if len(index) and (index.min() < 0 or index.max() >= len(tariffs)):
            raise ValueError('Community tariff series does not cover this episode')
        values = np.asarray(tariffs, dtype='float64')[index] if len(index) else np.zeros((0, 3), dtype='float64')
        return values[:, 0], values[:, 1], values[:, 2]
    # Any other ratio type keeps the scalar arithmetic of settlement_prices.
    prices = [settlement_prices(env, name, t, float(p)) for t, p in zip(time_steps.tolist(), grid_import_prices)]
    columns = list(zip(*prices)) or [(), (), ()]
    return tuple(np.array(c, dtype='float64') for c in columns)


def settlement_prices(env, name, time_step, grid_import_price):
    tariffs = getattr(env, 'community_tariffs', {}).get(name)
    if tariffs is None:
        local = env.community_market_sell_ratio*grid_import_price
        return float(getattr(env, 'community_market_grid_export_price', 0.0)), local, local
    offset = int(getattr(getattr(env, 'episode_tracker', None), 'episode_start_time_step', 0) or 0)
    index = offset + int(time_step)
    if not 0 <= index < len(tariffs):
        raise ValueError('Community tariff series does not cover this episode')
    return tuple(float(v) for v in tariffs[index])
