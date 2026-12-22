# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Offline independent balance audit using a directed physical-flow network.

No production accounting, settlement or KPI formula is used to calculate expected
values. Battery journals are physical measurements and are checked against device
terminals and stored energy. This is model-consistency evidence, not calibration.
"""

from collections import defaultdict
import csv
import math
from pathlib import Path

import numpy as np

from citylearn.internal import grid_availability
from citylearn.internal.mobility import is_external_connection_boundary
from citylearn.internal.versions import parse_version

DEFINITION_VERSION = "independent-flow-audit-v1"
DESTINATIONS = (
    "load",
    "mobility",
    "grid_export",
    "loss",
    "asset_exit",
    "external_reset",
    "curtailment",
    "stored",
)


# Each district balance residual: origin, the summary key of its source, and its unit.
RESIDUAL_SOURCES = (
    ("pv", "pv_generated_kwh", "kwh"),
    ("grid", "external_import_kwh", "kwh"),
    ("unknown", "unknown_input_kwh", "kwh"),
    ("carbon", "external_purchase_emissions_kgco2", "kgco2"),
)


class BalanceAuditError(AssertionError):
    pass


def _no_ev_charging(building):
    """Baseline EV charging of zero, for audits that check only control rows and must not run the BAU."""

    return np.zeros(len(building.net_electricity_consumption), dtype='float64')


def plus(target, values, factor=1.0):
    for key, value in values.items():
        current = target.get(key)
        scaled = np.asarray(value) * factor
        target[key] = (_ZERO if current is None else current) + scaled
    return target


_ZERO = np.zeros(2)


def total(values):
    """Energy of a bag: a mapping label -> [kWh, kgCO2], or a `LabelSpace` array of such rows."""

    if values is None:
        return 0.0
    if isinstance(values, np.ndarray):
        return float(values[:, 0].sum())
    return sum(float(v[0]) for v in values.values())


class LabelSpace:
    """Index of the (origin, producer) labels of an audit, so a bag is one (labels, 2) array.

    Labels are only added, so an array made earlier is padded with zero rows by `fit`.
    """

    def __init__(self):
        self.keys, self.index = [], {}

    def id(self, key):
        i = self.index.get(key)
        if i is None:
            i = self.index[key] = len(self.keys)
            self.keys.append(key)
        return i

    def fit(self, values):
        missing = len(self.keys) - len(values)
        return np.vstack([values, np.zeros((missing, 2))]) if missing else values

    def array(self, bag):
        """A bag as an array; `bag` is an array already or a mapping label -> [kWh, kgCO2]."""

        if isinstance(bag, np.ndarray):
            return self.fit(bag)
        ids = [self.id(key) for key in bag]
        values = np.zeros((len(self.keys), 2))
        for i, value in zip(ids, bag.values()):
            values[i] = values[i] + np.asarray(value)
        return values

    def add(self, target, key, bag, factor=1.0):
        """``target[key] += bag * factor`` on arrays, creating the entry with zeros."""

        bag = self.array(bag) * factor
        current = target.get(key)
        target[key] = bag if current is None else self.fit(current) + bag
        return target[key]

    def rows(self, values):
        """The nonzero rows of an array bag, as label -> [kWh, kgCO2]."""

        return {self.keys[i]: values[i] for i in np.flatnonzero(np.any(values != 0.0, axis=1))}


class FlowNetwork:
    """Solve concentrations from Kirchhoff balances on explicit operation nodes."""

    def __init__(self, space=None):
        """With a `LabelSpace`, inputs may be arrays and `solve` returns array bags over it."""

        self.mass, self.inputs, self.edges, self.sinks = [], [], [], []
        self.space = space

    def node(self, mass, inputs=None):
        i = len(self.mass)
        self.mass.append(float(mass))
        self.inputs.append({} if inputs is None else inputs)
        return i

    def edge(self, source, target, amount):
        self.edges.append((source, target, float(amount)))

    def sink(self, node, key, amount):
        self.sinks.append((node, key, float(amount)))

    def solve(self, check, check_many=None):
        """Solve the network and return each sink's origin bag.

        ``check_many(label, actual, expected)`` checks arrays element by element with the same rule
        as ``check``; ``label`` may be a callable that names element ``k``. Without it, ``check`` is
        called once per element. With a `LabelSpace`, each bag is an array over it and the returned
        labels are the label ids of the concentration columns.
        """

        if check_many is None:

            def check_many(label, actual, expected):
                actual = np.asarray(actual, dtype=float).ravel()
                expected = np.broadcast_to(np.asarray(expected, dtype=float), actual.shape)
                for k, (a, e) in enumerate(zip(actual, expected)):
                    check(label(k) if callable(label) else label, float(a), float(e))

        size = len(self.mass)
        mass = np.asarray(self.mass, dtype=float)
        matrix = np.diag(mass)
        incoming = np.zeros(size)
        outgoing = np.zeros(size)
        if self.space is None:
            labels = sorted({key for source in self.inputs for key in source})
            index = {key: i for i, key in enumerate(labels)}
            rhs = np.zeros((size, 2 * len(labels)))
            for node, source in enumerate(self.inputs):
                incoming[node] += total(source)
                for key, value in source.items():
                    rhs[node, 2 * index[key] : 2 * index[key] + 2] += value
        else:
            # Columns are the labels with a nonzero input; the others are zero in every equation.
            inputs = [self.space.array(source) for source in self.inputs]
            inputs = np.stack([self.space.fit(v) for v in inputs]) if inputs else np.zeros((0, 0, 2))
            incoming += inputs[:, :, 0].sum(axis=1)
            labels = np.flatnonzero(np.any(inputs != 0.0, axis=(0, 2)))
            rhs = inputs[:, labels, :].reshape(size, 2 * len(labels))
        sources = targets = np.zeros(0, dtype=int)
        flows = np.zeros(0)
        if self.edges:
            edges = np.asarray(self.edges, dtype=float).reshape(-1, 3)
            sources, targets, flows = edges[:, 0].astype(int), edges[:, 1].astype(int), edges[:, 2]
            if np.any(flows < -1e-10):
                raise BalanceAuditError("Negative physical edge")
            np.subtract.at(matrix, (targets, sources), flows)
            np.add.at(incoming, targets, flows)
            np.add.at(outgoing, sources, flows)
        for node, key, flow in self.sinks:
            outgoing[node] += flow
        # Interleaved as node_0_input, node_0_output, node_1_input, ... so the first failure is the same.
        check_many(
            lambda k: f"node_{k // 2}_{'input' if k % 2 == 0 else 'output'}",
            np.column_stack([incoming, outgoing]).ravel(),
            np.repeat(mass, 2),
        )
        active = np.flatnonzero(mass > 1e-12)
        concentrations = np.zeros_like(rhs)
        rank = len(active)
        if len(active):
            a = matrix[np.ix_(active, active)] / mass[active, None]
            b = rhs[active] / mass[active, None]
            positive = flows > 0.0
            if _acyclic(size, sources[positive], targets[positive], active):
                # a is unit lower triangular in a topological order of the nodes, so it is
                # nonsingular and LU gives the solution lstsq would, at a fraction of the cost.
                x, rank = np.linalg.solve(a, b), len(active)
            else:
                x, _, rank, _ = np.linalg.lstsq(a, b, rcond=1e-12)
            check_many("flow_network_equation", a @ x - b, 0.0)
            if x.size and float(x.min()) < -1e-7:
                raise BalanceAuditError("Negative source concentration")
            concentrations[active] = np.maximum(x, 0.0)
        output = {}
        if self.space is not None:
            width = len(self.space.keys)
            for node, key, flow in self.sinks:
                values = np.zeros((width, 2))
                values[labels] = (concentrations[node] * flow).reshape(-1, 2)
                current = output.get(key)
                output[key] = values if current is None else current + values
            return output, concentrations, labels, len(active) - rank
        for node, key, flow in self.sinks:
            bag = {
                label: concentrations[node, 2 * i : 2 * i + 2] * flow
                for i, label in enumerate(labels)
            }
            plus(output.setdefault(key, {}), bag)
        return output, concentrations, labels, len(active) - rank


def _acyclic(size, sources, targets, active):
    """Whether the edges between active nodes have no directed cycle (Kahn's algorithm)."""

    keep = np.zeros(size, dtype=bool)
    keep[active] = True
    inside = keep[sources] & keep[targets]
    sources, targets = sources[inside], targets[inside]
    if np.any(sources == targets):
        return False
    indegree = np.bincount(targets, minlength=size)
    order = np.argsort(sources, kind="stable")
    starts = np.searchsorted(sources[order], np.arange(size + 1))
    children = targets[order]
    ready = [int(i) for i in active if indegree[i] == 0]
    seen = 0
    while ready:
        node = ready.pop()
        seen += 1
        for child in children[starts[node] : starts[node + 1]]:
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(int(child))
    return seen == len(active)


def weighted_imports(demands, traded, weights):
    """Independent progressive filling at demand-saturation breakpoints."""
    demands = np.asarray(demands, dtype=float)
    weights = np.maximum(np.asarray(weights, dtype=float), 0.0)
    result = np.zeros_like(demands)
    remaining = float(traded)
    for _ in range(len(demands) + 1):
        active = demands - result > 1e-12
        if not np.any(active) or remaining <= 1e-12:
            break
        rates = (
            weights[active]
            if weights[active].sum() > 1e-9
            else np.ones(int(active.sum()))
        )
        positive = rates > 0.0
        next_cap = float(
            ((demands[active] - result[active])[positive] / rates[positive]).min()
        )
        level = min(remaining / float(rates.sum()), next_cap)
        granted = rates * level
        result[active] += granted
        remaining -= float(granted.sum())
    return result


class IndependentBalanceAudit:
    """Attach after reset at interval zero; detach before resetting the episode.

    The optional instrumentation observes both normal and no-feedback transitions.
    It adds no dispatch decisions and preserves the original runtime methods.

    Cost (#401). Each interval builds a flow network with one node per member bus and per
    storage operation, and one column pair per (origin, producer) label with a nonzero input.
    Once members trade, every bus and battery carries most labels, so the work per interval
    grows with members x labels, about quadratically with the number of members. Bags are
    arrays over a `LabelSpace`, the node, flow-equation and cohort checks are vectorised, the
    trade graph is built with array operations, and an acyclic network (the usual case: a
    battery does not charge and discharge in one interval) is solved by LU instead of the SVD
    of ``lstsq``, which is kept for networks with a cycle so that a source-free circulation is
    still counted. Checks of label columns that are zero in every equation are no longer
    counted, so ``checks`` is lower for the same evidence. Measured times are in the release
    notes (#401).
    """

    def __init__(
        self,
        env,
        *,
        absolute_tolerance=1e-5,
        relative_tolerance=1e-7,
        flow_relative_tolerance=1e-8,
    ):
        if env.time_step != 0:
            raise ValueError("Start an audit immediately after reset, before actions")
        self.env = env
        # A check passes when |actual - expected| <= atol + rtol * max(|actual|, |expected|) + flow_rtol * scale.
        # atol is the floor for short windows and values near zero. rtol bounds the rounding of a value
        # relative to itself. Neither bounds a balance residual: it is close to zero by definition, but it
        # is the difference of the window's source total and the sum of its destination flows, so it
        # carries their rounding. Its scale is the gross flow it is computed from, the sum of the absolute
        # values of those terms, which grows with the window length and with the energy that flows. On
        # citylearn_three_phase_electrical_service_demo over 168 and 336 steps, with the BAU and with seeded
        # random actions, the rounding is at most 2e-9 of that flow (1.6e-5 kWh on 8.0 MWh for the unknown
        # residual, random actions, 336 steps; 1.2e-5 kWh on 14.5 MWh for the grid residual with the BAU),
        # so flow_rtol = 1e-8 leaves a margin of at least 5, while a 1e-3 kWh imbalance still fails on any
        # window with less than 99 MWh of gross flow, some 2,000 steps of that demo.
        # The provenance cohorts, the building provenance KPIs, the local transfers and the direct PV compare
        # the audit with the ledger, which round each interval's float32 series differently; their scale is
        # the gross flow of the member bus (`gross_flows`, #488). Over a year of
        # citylearn_challenge_2022_phase_all_plus_evs and citylearn_three_phase_dynamic_topology_demo and a
        # day of citylearn_three_phase_electrical_service_demo_15s_parquet the rounding is at most 1.2e-9 of
        # that flow, a margin of at least 8.
        self.atol = float(absolute_tolerance)
        self.rtol = float(relative_tolerance)
        self.flow_rtol = float(flow_relative_tolerance)
        self.stocks = {}
        self.thermal_stocks = {}
        # Sources are kept per label; sink, transfer and stock bags are arrays over `space` (#401).
        self.space = LabelSpace()
        self.sources = {}
        self.sinks = {}
        self.transfers = {}
        self.members = defaultdict(lambda: defaultdict(float))
        # Gross flow through each member bus since the start, in kWh and in kgCO2 at the grid carbon
        # intensity: the scale of the rounding in that member's provenance cohorts (#488).
        self.gross_flows = {}
        self.intervals = []
        self.check_count = 0
        self.max_error = 0.0
        self.max_scaled_error = 0.0
        self.singular_networks = 0
        self._original = {}
        self._tariffs = {}
        root = Path(getattr(env, "root_directory", None) or env.schema.get("root_directory") or ".")
        market_cfg = env.schema.get("community_market") or {}
        market_service = getattr(env, "_community_market_service", None)
        mech = getattr(market_service, "mechanism", None)
        mech_meta = mech.get_metadata() if mech is not None else {}
        mech_tariffs = getattr(mech, "tariff_files", None) or {}
        market_attrs = (
            market_cfg.get("attributes")
            if isinstance(market_cfg.get("attributes"), dict)
            else mech_meta
        )
        for name, filename in (
            (market_attrs.get("tariff_files") or mech_tariffs or market_cfg.get("tariff_files") or {}).items()
        ):
            with (root / filename).open() as stream:
                self._tariffs[name] = list(csv.DictReader(stream))
        self.boundary()
        self.initial_inventory = {
            str(k): total(s["mix"]) for k, s in self.stocks.items()
        }

    def check(self, label, actual, expected, scale=0.0):
        """Check that `actual` equals `expected`; `scale` is the gross flow a residual is computed from."""

        if expected is None:
            self.check_count += 1
            if actual is not None and np.isfinite(float(actual)):
                raise BalanceAuditError(label + ": expected undefined value")
            return
        actual, expected = float(actual), float(expected)
        error = abs(actual - expected)
        limit = (
            self.atol
            + self.rtol * max(abs(actual), abs(expected))
            + self.flow_rtol * abs(float(scale))
        )
        self.check_count += 1
        self.max_error = max(self.max_error, error)
        self.max_scaled_error = max(self.max_scaled_error, error / limit)
        if not np.isfinite(actual) or not np.isfinite(expected) or error > limit:
            raise BalanceAuditError(
                f"{label}: actual={actual:.12g}, expected={expected:.12g}, tolerance={limit:.3g}"
            )

    def check_many(self, label, actual, expected, scale=0.0):
        """Apply ``check`` to every element of ``actual`` against ``expected`` in one vectorised pass.

        The rule, the tolerance and the check count are those of ``check``, and the first failing
        element (in order) is reported. ``label`` is a string or a callable that names element ``k``.
        """

        actual = np.asarray(actual, dtype=float).ravel()
        if not actual.size:
            return
        expected = np.broadcast_to(np.asarray(expected, dtype=float).ravel(), actual.shape)
        # `scale` is one gross flow for every element or one per element.
        scale = np.broadcast_to(np.abs(np.asarray(scale, dtype=float)).ravel(), actual.shape)
        with np.errstate(invalid="ignore", over="ignore"):
            error = np.abs(actual - expected)
            limit = (
                self.atol
                + self.rtol * np.maximum(np.abs(actual), np.abs(expected))
                + self.flow_rtol * scale
            )
            bad = ~np.isfinite(actual) | ~np.isfinite(expected) | (error > limit)
        if bad.any():
            k = int(np.flatnonzero(bad)[0])
            if k:
                self.check_many(label, actual[:k], expected[:k], scale[:k])
            self.check(label(k) if callable(label) else label, actual[k], expected[k], scale[k])
        self.check_count += actual.size
        self.max_error = max(self.max_error, float(error.max()))
        self.max_scaled_error = max(self.max_scaled_error, float((error / limit).max()))

    def _assets(self):
        result = {}
        for b in self.env.buildings:
            candidates = []
            if b.electrical_storage is not None and b.electrical_storage.capacity > 0:
                candidates.append((b.electrical_storage, "stationary", None))
            for charger in b.electric_vehicle_chargers or []:
                ev = charger.connected_electric_vehicle
                if ev is not None:
                    candidates.append((ev.battery, "ev", charger))
            for battery, kind, connection in candidates:
                if id(battery) in result:
                    raise BalanceAuditError(
                        "One battery appears on multiple active ports"
                    )
                result[id(battery)] = dict(
                    battery=battery, owner=b.name, kind=kind, connection=connection
                )
        return result

    def _pending(self, stock):
        battery = stock["battery"]
        if stock["step"] != battery.time_step:
            stock["step"], stock["cursor"] = battery.time_step, 0
        return battery.energy_provenance_events[stock["cursor"] :]

    def _source(self, key, amount, carbon=0.0):
        bag = {key: np.array([amount, carbon])}
        plus(self.sources, bag)
        return self.space.array(bag)

    def _sink(self, owner, destination, bag):
        self.space.add(self.sinks, (owner, destination), bag)

    def boundary(self):
        for building in self.env.buildings:
            self.members[building.name]
        assets = self._assets()
        chargers = {
            id(c) for b in self.env.buildings for c in b.electric_vehicle_chargers or []
        }
        for key, stock in list(self.stocks.items()):
            if key not in assets or stock["owner"] != assets[key]["owner"]:
                destination = (
                    "mobility"
                    if stock["kind"] == "ev" and id(stock["connection"]) in chargers
                    else "asset_exit"
                )
                self._sink(stock["owner"], destination, stock["mix"])
                del self.stocks[key]
        for key, asset in assets.items():
            battery = asset["battery"]
            owner = asset["owner"]
            if key not in self.stocks:
                self.stocks[key] = dict(
                    asset,
                    mix=self._source(("unknown", owner), float(battery.energy_init)),
                    step=battery.time_step,
                    cursor=len(battery.energy_provenance_events),
                )
                continue
            stock = self.stocks[key]
            stock["connection"] = asset["connection"]
            for event in self._pending(stock):
                if event["kind"] == "transfer":
                    raise BalanceAuditError(
                        "Unobserved transfer at an interval boundary"
                    )
                self.check(
                    "boundary stored energy", total(stock["mix"]), event["before"]
                )
                if event["kind"] == "external":
                    if is_external_connection_boundary(asset["connection"], battery.time_step):
                        before, after = event["before"], event["after"]
                        if after < before:
                            ratio = after / before
                            self._sink(owner, "mobility", stock["mix"] * (1 - ratio))
                            stock["mix"] = stock["mix"] * ratio
                        elif after > before:
                            stock["mix"] += self._source(("unknown", owner), after - before)
                    else:
                        self._sink(owner, "external_reset", stock["mix"])
                        stock["mix"] = self._source(("unknown", owner), event["after"])
                else:
                    loss = float(getattr(battery, "step_loss_fraction", 0.0) or 0.0)
                    expected_after = min(
                        max(float(event["before"]) * (1.0 - loss), 0.0),
                        float(battery.capacity),
                    )
                    self.check(
                        f"battery standby loss ({owner})",
                        float(event["after"]),
                        expected_after,
                        scale=float(battery.capacity),
                    )
                    ratio = (
                        event["after"] / event["before"] if event["before"] > 0 else 0.0
                    )
                    self._sink(owner, "loss", stock["mix"] * (1 - ratio))
                    stock["mix"] = stock["mix"] * ratio
                stock["cursor"] += 1
            self.check("boundary inventory", total(stock["mix"]), battery.energy_init)
        self._boundary_thermal_stocks()
        self._check_cohorts()

    def _boundary_thermal_stocks(self):
        """Track thermal storage standby decay across interval boundaries (#510)."""
        active = {}
        for b in self.env.buildings:
            for attr in ("cooling_storage", "heating_storage", "dhw_storage"):
                storage = getattr(b, attr, None)
                if storage is not None and float(getattr(storage, "capacity", 0.0) or 0.0) > 0.0:
                    active[id(storage)] = (b.name, attr, storage)
        for key in list(self.thermal_stocks):
            if key not in active:
                del self.thermal_stocks[key]
        for key, (owner, attr, storage) in active.items():
            label = f"thermal storage {owner}.{attr}"
            if key not in self.thermal_stocks:
                self.thermal_stocks[key] = dict(
                    storage=storage,
                    owner=owner,
                    attr=attr,
                    energy=float(storage.energy_init),
                    step=storage.time_step,
                    cursor=len(storage.energy_provenance_events),
                )
                continue
            stock = self.thermal_stocks[key]
            for event in self._pending_storage(stock):
                if event["kind"] == "transfer":
                    raise BalanceAuditError(f"Unobserved transfer at an interval boundary ({label})")
                self.check(f"{label} boundary energy", stock["energy"], event["before"])
                if event["kind"] == "external":
                    stock["energy"] = float(event["after"])
                else:
                    loss = float(getattr(storage, "step_loss_fraction", 0.0) or 0.0)
                    expected_after = min(max(stock["energy"] * (1.0 - loss), 0.0), float(storage.capacity))
                    self.check(
                        f"{label} standby loss",
                        float(event["after"]),
                        expected_after,
                        scale=float(storage.capacity),
                    )
                    stock["energy"] = float(event["after"])
                stock["cursor"] += 1
            self.check(
                f"{label} boundary inventory",
                stock["energy"],
                float(storage.energy_init),
                scale=float(storage.capacity),
            )

    @staticmethod
    def _pending_storage(stock):
        storage = stock["storage"]
        if stock["step"] != storage.time_step:
            stock["step"], stock["cursor"] = storage.time_step, 0
        return storage.energy_provenance_events[stock["cursor"] :]

    def _check_thermal_stocks_record(self, t: int):
        """Verify thermal storage transfer conservation and capacity bounds at step ``t`` (#510)."""
        step_hours = max(float(getattr(self.env, "seconds_per_time_step", 3600.0) or 3600.0), 1.0e-9) / 3600.0
        for stock in self.thermal_stocks.values():
            storage = stock["storage"]
            cap = float(storage.capacity)
            one_way = max(float(getattr(storage, "one_way_efficiency", 1.0) or 1.0), 1.0e-12)
            label = f"thermal storage {stock['owner']}.{stock['attr']}"
            current = stock["energy"]
            transferred = 0.0
            in_kwh = 0.0
            out_kwh = 0.0
            for event in self._pending_storage(stock):
                self.check(f"{label} initial energy", current, event["before"], scale=cap)
                after = float(event["after"])
                if event["kind"] == "external":
                    current = after
                elif event["kind"] == "transfer":
                    term = float(event["terminal"])
                    transferred += term
                    if term > 0.0:
                        in_kwh += term
                    elif term < 0.0:
                        out_kwh += -term
                    expected_delta = term * one_way if term >= 0.0 else term / one_way
                    self.check(
                        f"{label} transfer energy",
                        after - current,
                        expected_delta,
                        scale=max(cap, abs(expected_delta)),
                    )
                    current = after
                else:
                    loss = float(getattr(storage, "step_loss_fraction", 0.0) or 0.0)
                    expected_after = min(max(current * (1.0 - loss), 0.0), cap)
                    self.check(f"{label} standby energy", after, expected_after, scale=cap)
                    current = after
                self.check(f"{label} capacity lower bound", max(-current, 0.0), 0.0, scale=cap)
                self.check(f"{label} capacity upper bound", max(current - cap, 0.0), 0.0, scale=cap)
                stock["cursor"] += 1
            stock["energy"] = current
            self.check(f"{label} final inventory", current, float(storage.energy_init), scale=cap)
            balance = float(storage.energy_balance[t]) if t < len(storage.energy_balance) else 0.0
            self.check(f"{label} terminal balance", balance, transferred, scale=cap)
            max_in_kw = getattr(storage, "max_input_power", None)
            max_out_kw = getattr(storage, "max_output_power", None)
            duty = 0.0
            has_both_limits = True
            if max_in_kw is not None and math.isfinite(float(max_in_kw)):
                in_lim_kw = max(float(max_in_kw), 0.0)
                self.check(
                    f"{label} charge power bound",
                    max(in_kwh - in_lim_kw * step_hours, 0.0),
                    0.0,
                    scale=max(cap, in_kwh),
                )
                if in_kwh > 0.0:
                    if in_lim_kw <= 0.0:
                        raise BalanceAuditError(f"Thermal storage charged with zero max_input_power ({label})")
                    duty += in_kwh / in_lim_kw
            else:
                has_both_limits = False
            if max_out_kw is not None and math.isfinite(float(max_out_kw)):
                out_lim_kw = max(float(max_out_kw), 0.0)
                self.check(
                    f"{label} discharge power bound",
                    max(out_kwh - out_lim_kw * step_hours, 0.0),
                    0.0,
                    scale=max(cap, out_kwh),
                )
                if out_kwh > 0.0:
                    if out_lim_kw <= 0.0:
                        raise BalanceAuditError(f"Thermal storage discharged with zero max_output_power ({label})")
                    duty += out_kwh / out_lim_kw
            else:
                has_both_limits = False
            if has_both_limits and in_kwh > 0.0 and out_kwh > 0.0:
                self.check(f"{label} interval nameplate duty", max(duty - step_hours, 0.0), 0.0)

    def _check_electrical_service_limits(self, b, t: int):
        """Verify three-phase and single-phase electrical-service limit enforcement (#510)."""
        if not getattr(b, "_electrical_service_enabled", False) or bool(getattr(b, "power_outage", False)):
            return
        allocation = getattr(b, "_electrical_service_allocation", None)
        if allocation is None or allocation[0] != t:
            return

        step_hours = max(float(getattr(b, "seconds_per_time_step", 3600.0) or 3600.0), 1.0e-9) / 3600.0
        three_phase = getattr(b, "_electrical_service_mode", "single_phase") == "three_phase"
        phase_names = ("L1", "L2", "L3") if three_phase else ("L1",)
        split_mode = str(getattr(b, "_electrical_service_default_split", "balanced")).strip().lower()

        def _add_conn(target, value, conn):
            if not three_phase:
                target["L1"] += value
                return
            if conn in ("L1", "L2", "L3"):
                target[conn] += value
            elif conn == "all_phases":
                share = value / 3.0
                target["L1"] += share
                target["L2"] += share
                target["L3"] += share
            elif split_mode in ("l1", "l2", "l3"):
                target[split_mode.upper()] += value
            else:
                share = value / 3.0
                target["L1"] += share
                target["L2"] += share
                target["L3"] += share

        total_kw = float(b.net_electricity_consumption[t]) / step_hours
        storage_kw = float(b.electrical_storage_electricity_consumption[t]) / step_hours
        phase_kw = {p: 0.0 for p in phase_names}
        ctrl_imp_phase = {p: 0.0 for p in phase_names}
        ctrl_exp_phase = {p: 0.0 for p in phase_names}

        storage_conn = getattr(b, "electrical_storage_phase_connection", None)
        _add_conn(phase_kw, storage_kw, storage_conn)
        if storage_kw > 0.0:
            _add_conn(ctrl_imp_phase, storage_kw, storage_conn)
        elif storage_kw < 0.0:
            _add_conn(ctrl_exp_phase, -storage_kw, storage_conn)

        assigned_kw = storage_kw
        ctrl_imp_total = max(storage_kw, 0.0)
        ctrl_exp_total = max(-storage_kw, 0.0)
        charger_phase_map = getattr(b, "_charger_phase_map", {}) or {}
        for charger in b.electric_vehicle_chargers or []:
            c_kw = float(charger.electricity_consumption[t]) / step_hours
            assigned_kw += c_kw
            conn = charger_phase_map.get(charger.charger_id)
            _add_conn(phase_kw, c_kw, conn)
            if c_kw > 0.0:
                ctrl_imp_total += c_kw
                _add_conn(ctrl_imp_phase, c_kw, conn)
            elif c_kw < 0.0:
                ctrl_exp_total += -c_kw
                _add_conn(ctrl_exp_phase, -c_kw, conn)

        _add_conn(phase_kw, total_kw - assigned_kw, None)

        self.check(
            "electrical service phase sum " + b.name,
            sum(phase_kw.values()),
            total_kw,
            scale=abs(total_kw),
        )

        service_limits = getattr(b, "_electrical_service_limits", {}) or {}
        total_limits = service_limits.get("total", {}) or {}
        if getattr(b, "_available_grid_power", None) is not None:
            total_limits = grid_availability.total_limits_at(b, total_limits, t)
        per_phase_limits = service_limits.get("per_phase", {}) or {}

        scopes = [
            (
                "total",
                total_kw,
                ctrl_imp_total,
                ctrl_exp_total,
                total_limits.get("import_kw"),
                total_limits.get("export_kw"),
            )
        ]
        for phase in phase_names:
            limits = per_phase_limits.get(phase, {}) or {}
            scopes.append((
                "phase " + phase,
                phase_kw[phase],
                ctrl_imp_phase[phase],
                ctrl_exp_phase[phase],
                limits.get("import_kw"),
                limits.get("export_kw"),
            ))

        # Power tolerance scales from energy tolerance divided by step_hours (at least 5e-4 kW).
        power_tol = max(self.atol / step_hours, 5.0e-4)
        for scope_label, power_kw, ctrl_imp, ctrl_exp, raw_imp, raw_exp in scopes:
            if raw_imp is not None and math.isfinite(float(raw_imp)):
                imp_lim = float(raw_imp)
                tol = power_tol + 1.0e-5 * max(abs(power_kw), abs(imp_lim))
                if power_kw > imp_lim + tol and ctrl_imp > tol:
                    raise BalanceAuditError(
                        f"electrical service {scope_label} import limit exceeded for {b.name}: "
                        f"power={power_kw:.6f} kW, limit={imp_lim:.6f} kW, controllable_import={ctrl_imp:.6f} kW"
                    )
            if raw_exp is not None and math.isfinite(float(raw_exp)):
                exp_lim = float(raw_exp)
                tol = power_tol + 1.0e-5 * max(abs(power_kw), abs(exp_lim))
                if -power_kw > exp_lim + tol and ctrl_exp > tol:
                    raise BalanceAuditError(
                        f"electrical service {scope_label} export limit exceeded for {b.name}: "
                        f"power={power_kw:.6f} kW, limit={-exp_lim:.6f} kW, controllable_export={ctrl_exp:.6f} kW"
                    )

    def __enter__(self):
        runtime = self.env._runtime_service
        if getattr(runtime, "_independent_audit_attached", False):
            raise ValueError("An audit is already attached")
        runtime._independent_audit_attached = True
        for name in ("update_variables", "_step_once", "step_without_feedback"):
            original = getattr(runtime, name)
            self._original[name] = original
            if name == "update_variables":

                def wrapper(*args, _original=original, **kwargs):
                    value = _original(*args, **kwargs)
                    self.record()
                    return value
            else:

                def wrapper(*args, _original=original, **kwargs):
                    value = _original(*args, **kwargs)
                    self.boundary()
                    return value

            setattr(runtime, name, wrapper)
        return self

    def __exit__(self, *args):
        for name, method in self._original.items():
            setattr(self.env._runtime_service, name, method)
        self.env._runtime_service._independent_audit_attached = False

    def prices(self, building, t):
        price = float(building.pricing.electricity_pricing[t])
        if building.name in self._tariffs:
            row = self._tariffs[building.name][
                self.env.episode_tracker.episode_start_time_step + t
            ]
            return (
                price,
                float(row["grid_export_price"]),
                float(row["community_buy_price"]),
                float(row["community_sell_price"]),
            )
        config = self.env.schema.get("community_market") or {}
        market_service = getattr(self.env, "_community_market_service", None)
        mech_meta = (
            market_service.mechanism.get_metadata()
            if getattr(market_service, "mechanism", None) is not None
            else {}
        )
        attrs = config.get("attributes") if isinstance(config.get("attributes"), dict) else (mech_meta or config)
        if bool(getattr(market_service, "uses_bids", False)):
            export = float(getattr(getattr(market_service, "mechanism", None), "grid_export_price", 0.0) or 0.0)
            return price, export, 0.0, 0.0
        ratio = min(
            max(
                float(
                    attrs.get(
                        "local_price_ratio_to_grid_import",
                        0.8,
                    )
                ),
                0.0,
            ),
            1.0,
        )
        export = (
            float(attrs.get("grid_export_price", 0.0))
            if parse_version(attrs.get("settlement_version"), (1, 2), "community_market.attributes.settlement_version",
                             default=1) == 2
            else 0.0
        )
        return price, export, ratio * price, ratio * price

    def record(self):
        env = self.env
        t = int(env.time_step)
        if t != len(self.intervals):
            raise BalanceAuditError("Repeated/missing interval or reset during audit")
        graph = FlowNetwork(self.space)
        buses = {}
        rows = {}
        transfers = defaultdict(float)
        throughput = defaultdict(float)
        for key, stock in self.stocks.items():
            movements = [
                e["bus"] for e in self._pending(stock) if e["kind"] == "transfer"
            ]
            transfers[stock["owner"]] += sum(movements)
            throughput[stock["owner"]] += sum(abs(v) for v in movements)
            if stock["kind"] == "stationary":
                bat = stock["battery"]
                nom_p = float(bat.nominal_power)
                max_ch = min(nom_p, float(getattr(bat, "max_charge_kw", nom_p))) if nom_p > 0.0 else 0.0
                max_dis = min(nom_p, float(getattr(bat, "max_discharge_kw", nom_p))) if nom_p > 0.0 else 0.0
                duty = 0.0
                for v in movements:
                    if not v:
                        continue
                    if v > 0.0:
                        if max_ch <= 0.0:
                            raise BalanceAuditError(
                                f"Stationary battery charged with zero charge power ({stock['owner']})"
                            )
                        duty += v / max_ch
                    else:
                        if max_dis <= 0.0:
                            raise BalanceAuditError(
                                f"Stationary battery discharged with zero discharge power ({stock['owner']})"
                            )
                        duty += -v / max_dis
            else:
                port = stock["connection"]
                duty = 0.0
                for v in movements:
                    if not v:
                        continue
                    if v > 0.0:
                        if port.max_charging_power <= 0.0:
                            raise BalanceAuditError(
                                f"EV charger charged with zero max_charging_power ({stock['owner']}:{port.charger_id})"
                            )
                        duty += v / port.max_charging_power
                    else:
                        if port.max_discharging_power <= 0.0:
                            raise BalanceAuditError(
                                f"EV charger discharged with zero max_discharging_power ({stock['owner']}:{port.charger_id})"
                            )
                        duty += -v / port.max_discharging_power
            self.check(
                "interval nameplate duty",
                max(duty - float(env.seconds_per_time_step) / 3600.0, 0.0),
                0.0,
            )
        for b in env.buildings:
            unique_thermal = {
                id(d): d
                for d in (
                    getattr(b, "cooling_device", None),
                    getattr(b, "heating_device", None),
                    getattr(b, "dhw_device", None),
                )
                if d is not None
            }
            thermal_load = sum(float(dev.electricity_consumption[t]) for dev in unique_thermal.values())
            load = thermal_load + sum(
                float(getattr(b, name)[t])
                for name in (
                    "non_shiftable_load_electricity_consumption",
                    "deferrable_appliances_electricity_consumption",
                    "escalators_electricity_consumption",
                )
            )
            pv = max(-float(b.solar_generation[t]), 0.0)
            measured_ac = float(
                b.electrical_storage_electricity_consumption[t]
            ) + float(b.chargers_electricity_consumption[t])
            self.check("device terminal journal", transfers[b.name], measured_ac)
            # The bus balance uses the journal, which the network also charges and discharges, not the float32
            # terminal series: with the series, each interval's bus was out of balance by its rounding, and the
            # network lost that energy between sources and destinations over a long window (#488).
            net = load + transfers[b.name] - pv
            curtailed = max(-net, 0.0) if bool(b._power_outage_at(t)) else 0.0
            self.check(
                "curtailment cannot exceed available PV", max(curtailed - pv, 0.0), 0.0
            )
            net += curtailed
            if hasattr(b, "pv_curtailment"):
                self.check(
                    "physical PV curtailment", float(b.pv_curtailment[t]), curtailed
                )
            self.check(
                "physical building bus " + b.name,
                float(b.net_electricity_consumption[t]),
                net,
            )
            self._check_electrical_service_limits(b, t)
            rows[b.name] = dict(
                load=load,
                pv=pv,
                curtailed=curtailed,
                net=net,
                building=b,
                charge=0.0,
                discharge=0.0,
            )
        names = list(rows)
        imports = np.maximum([rows[n]["net"] for n in names], 0.0)
        exports = np.maximum([-rows[n]["net"] for n in names], 0.0)
        config = env.schema.get("community_market") or {}
        market_service = getattr(env, "_community_market_service", None)
        mech_meta = (
            market_service.mechanism.get_metadata()
            if getattr(market_service, "mechanism", None) is not None
            else {}
        )
        attrs = config.get("attributes") if isinstance(config.get("attributes"), dict) else (mech_meta or config)
        financial = bool(env.community_market_enabled)
        uses_bids = financial and bool(getattr(market_service, "uses_bids", False))
        physical_trading = (not financial) or uses_bids or bool(
            getattr(env, "community_market_local_enabled", attrs.get("local_trading_enabled", True))
        )
        traded = (
            min(float(imports.sum()), float(exports.sum())) if physical_trading else 0.0
        )
        weights = [
            (attrs.get("import_member_weights") or {}).get(n, 1.0) for n in names
        ]
        local_in = weighted_imports(imports, traded, weights)
        local_out = (
            exports * (traded / exports.sum())
            if exports.sum() > 0
            else np.zeros_like(exports)
        )
        if uses_bids:
            from citylearn.market import UniformDoubleAuction
            observed_all = env._last_community_market_settlement
            self.check(
                "auction contractual balance",
                sum(float(r["local_import_kwh"]) - float(r["local_export_kwh"]) for r in observed_all),
                0.0,
            )
            if isinstance(getattr(market_service, "mechanism", None), UniformDoubleAuction):
                self.check(
                    "auction operator balance zero-sum",
                    sum(float(r["operator_balance_eur"]) for r in observed_all),
                    0.0,
                )
        for i, name in enumerate(names):
            row = rows[name]
            b = row["building"]
            grid_in = max(float(imports[i] - local_in[i]), 0.0)
            grid_out = max(float(exports[i] - local_out[i]), 0.0)
            ci = float(b.carbon_intensity.carbon_intensity[t])
            origin = "grid" if np.isfinite(ci) else "grid_unknown_carbon"
            # Every term of the bus balance once: load, PV, net exchange and storage terminal movements.
            gross = row["load"] + row["pv"] + abs(row["net"]) + throughput[name]
            self.gross_flows[name] = self.gross_flows.get(name, np.zeros(2)) + np.array(
                [gross, gross * abs(ci) if np.isfinite(ci) else 0.0]
            )
            inputs = {}
            available = self._source(("pv", name), row["pv"])
            self.space.add(
                inputs,
                "bus",
                available,
                (row["pv"] - row["curtailed"]) / row["pv"] if row["pv"] > 0 else 0.0,
            )
            if row["curtailed"] > 0:
                self._sink(
                    name,
                    "curtailment",
                    {("pv", name): np.array([row["curtailed"], 0.0])},
                )
            self.space.add(
                inputs,
                "bus",
                self._source(
                    (origin, name), grid_in, grid_in * ci if np.isfinite(ci) else 0.0
                ),
            )
            inputs = inputs["bus"]
            discharge = sum(
                -e["bus"]
                for s in self.stocks.values()
                if s["owner"] == name
                for e in self._pending(s)
                if e["kind"] == "transfer" and e["bus"] < 0.0
            )
            supply = row["pv"] - row["curtailed"] + discharge + imports[i]
            buses[name] = graph.node(supply, inputs)
            graph.sink(buses[name], (name, "load"), row["load"])
            graph.sink(buses[name], (name, "grid_export"), grid_out)
            row.update(
                grid_import=grid_in,
                grid_export=grid_out,
                local_import=float(local_in[i]),
                local_export=float(local_out[i]),
            )
            member = self.members[name]
            for field, value in [
                ("pv_generated_kwh", row["pv"]),
                ("pv_curtailment_kwh", row["curtailed"]),
                ("import_kwh", imports[i]),
                ("export_kwh", exports[i]),
                ("net_kwh", row["net"]),
                ("external_import_kwh", grid_in),
                ("load_kwh", row["load"]),
                (
                    "external_purchase_emissions_kgco2",
                    grid_in * ci if np.isfinite(ci) else 0.0,
                ),
            ]:
                member[field] += float(value)
            member["appliance_kwh"] += float(
                b.deferrable_appliances_electricity_consumption[t]
            )
            p, pe, pb, ps = self.prices(b, t)
            if uses_bids:
                observed = {
                    r["building"]: r for r in env._last_community_market_settlement
                }[name]
                self.check(
                    "auction residual conservation " + name,
                    (float(observed["local_import_kwh"]) - float(observed["local_export_kwh"]))
                    + (float(observed["grid_import_kwh"]) - float(observed["grid_export_kwh"])),
                    row["net"],
                )
                row["contractual_grid_import"] = float(observed["grid_import_kwh"])
                row["contractual_grid_export"] = float(observed["grid_export_kwh"])
                cost = (
                    float(observed["operator_balance_eur"])
                    + float(observed["grid_import_kwh"]) * p
                    - float(observed["grid_export_kwh"]) * pe
                )
                operator = float(observed["operator_balance_eur"])
                member["cost_eur"] += float(cost)
                member["operator_balance_eur"] += float(operator)
                self.check(
                    "member settled cost " + name,
                    float(b.net_electricity_consumption_cost[t]),
                    cost,
                )
                self.check("market " + name + " settled_cost_eur", observed["settled_cost_eur"], cost)
                self.check("market " + name + " grid_import_price", observed["grid_import_price"], p)
                self.check("market " + name + " grid_export_price", observed["grid_export_price"], pe)
            else:
                cost = (
                    grid_in * p + local_in[i] * pb - local_out[i] * ps - grid_out * pe
                    if financial
                    else imports[i] * p
                )
                operator = local_in[i] * pb - local_out[i] * ps if financial else 0.0
                member["cost_eur"] += float(cost)
                member["operator_balance_eur"] += float(operator)
                self.check(
                    "member settled cost " + name,
                    float(b.net_electricity_consumption_cost[t]),
                    cost,
                )
                if financial:
                    observed = {
                        r["building"]: r for r in env._last_community_market_settlement
                    }[name]
                    for field, expected in [
                        ("grid_import_kwh", grid_in),
                        ("grid_export_kwh", grid_out),
                        ("local_import_kwh", local_in[i]),
                        ("local_export_kwh", local_out[i]),
                        ("grid_import_price", p),
                        ("grid_export_price", pe),
                        ("local_buy_price", pb),
                        ("local_sell_price", ps),
                        ("operator_balance_eur", operator),
                        ("settled_cost_eur", cost),
                    ]:
                        self.check(
                            "market " + name + " " + field, observed[field], expected
                        )
        # Trade is a complete bipartite graph between net sellers and buyers:
        # trade[i, j] = local_out[i] * local_in[j] / traded is what seller i sends to buyer j.
        bus_index = np.array([buses[n] for n in names], dtype=int)
        trade = (
            np.outer(local_out, local_in) / traded
            if traded > 0
            else np.zeros((len(names), len(names)))
        )
        for i, j in zip(*np.nonzero(trade)):
            graph.edge(bus_index[i], bus_index[j], trade[i, j])
        final_nodes = {}
        for key, stock in self.stocks.items():
            owner = stock["owner"]
            mix = stock["mix"]
            current = total(mix)
            for event in self._pending(stock):
                if event["kind"] == "transfer":
                    self.members[owner][stock["kind"] + "_charge_kwh"] += max(
                        event["bus"], 0.0
                    )
                    self.members[owner][stock["kind"] + "_discharge_kwh"] += max(
                        -event["bus"], 0.0
                    )
            previous = graph.node(current, mix)
            for event in self._pending(stock):
                self.check("operation initial energy", current, event["before"])
                after = float(event["after"])
                if event["kind"] == "external":
                    graph.sink(previous, (owner, "external_reset"), current)
                    previous = graph.node(
                        after, self._source(("unknown", owner), after)
                    )
                    current = after
                else:
                    ac = float(event["bus"]) if event["kind"] == "transfer" else 0.0
                    if event["kind"] == "transfer" and stock["kind"] == "ev":
                        port = stock["connection"]
                        dc = float(event["terminal"])
                        step_seconds = max(float(getattr(port, "seconds_per_time_step", env.seconds_per_time_step)), 1.0e-9)
                        if ac >= 0.0:
                            max_p = float(port.max_charging_power)
                            norm_p = (abs(ac) * 3600.0 / step_seconds) / max(max_p, 1.0e-12) if max_p > 0.0 else 0.0
                            eff = float(port.get_efficiency(norm_p, True))
                            self.check(
                                "ev charger ac/dc conversion " + owner,
                                dc,
                                ac * eff,
                                scale=abs(ac),
                            )
                        else:
                            max_p = float(port.max_discharging_power)
                            norm_p = (abs(ac) * 3600.0 / step_seconds) / max(max_p, 1.0e-12) if max_p > 0.0 else 0.0
                            eff = float(port.get_efficiency(norm_p, False))
                            self.check(
                                "ev charger dc/ac conversion " + owner,
                                ac,
                                dc * eff,
                                scale=abs(dc),
                            )
                    loss = current + ac - after
                    if loss < -self.atol:
                        raise BalanceAuditError(
                            "Physical operation creates stored energy"
                        )
                    # Conversion loss is upstream of mixing on charge. Old
                    # inventory must not inherit the fresh input's charge losses.
                    stored = max(after - current, 0.0) if ac >= 0 else 0.0
                    node = graph.node(current + stored)
                    graph.edge(previous, node, current)
                    # A negative loss within the tolerance is rounding of the stored energy, which the SOC keeps
                    # in float32. An edge moves at most the energy its operation can supply (the AC input of a
                    # charge, the stored energy removed by a discharge), so the network does not create that
                    # rounding: an EV discharge that delivered 4e-7 kWh more than it removed made the audit's
                    # destinations exceed its sources over a long window (#488).
                    if ac >= 0:
                        graph.edge(buses[owner], node, min(stored, ac))
                        graph.sink(buses[owner], (owner, "loss"), max(loss, 0.0))
                    else:
                        graph.edge(node, buses[owner], min(-ac, max(current - after, 0.0)))
                        graph.sink(node, (owner, "loss"), max(loss, 0.0))
                    previous = node
                    current = after
                stock["cursor"] += 1
            graph.sink(previous, ("inventory", key), current)
            final_nodes[key] = previous
            self.check(
                "operation final inventory", current, stock["battery"].energy_init
            )
        self._check_thermal_stocks_record(t)
        result, concentrations, labels, singular = graph.solve(self.check, self.check_many)
        self.singular_networks += int(singular > 0)
        for (owner, destination), bag in result.items():
            if owner == "inventory":
                self.stocks[destination]["mix"] = bag
            else:
                self._sink(owner, destination, bag)
        # A buyer's import mix is the trade-weighted sum of the sellers' bus concentrations; a seller's
        # export mix is its own bus concentration.
        imported = trade.T @ concentrations[bus_index] if len(names) else None
        width = len(self.space.keys)
        for i, name in enumerate(names):
            for direction, values in [
                ("local_import", imported[i]),
                ("local_export", concentrations[bus_index[i]] * local_out[i]),
            ]:
                mix = np.zeros((width, 2))
                mix[labels] = values.reshape(-1, 2)
                self.space.add(self.transfers, (name, direction), mix)
        # A second network tracks fresh PV without carrying it through storage.
        direct_matrix = np.diag([graph.mass[buses[n]] for n in names]) - trade.T
        direct_rhs = np.array([rows[n]["pv"] - rows[n]["curtailed"] for n in names])
        direct = (
            np.linalg.lstsq(direct_matrix, direct_rhs, rcond=1e-12)[0] if names else []
        )
        for i, name in enumerate(names):
            self.members[name]["pv_load_direct_kwh"] += float(
                direct[i] * rows[name]["load"]
            )
        external_cash = sum(
            r.get("contractual_grid_import", r["grid_import"]) * self.prices(r["building"], t)[0]
            - r.get("contractual_grid_export", r["grid_export"]) * self.prices(r["building"], t)[1]
            for r in rows.values()
        )
        if uses_bids:
            from citylearn.market import UniformDoubleAuction
            if isinstance(getattr(market_service, "mechanism", None), UniformDoubleAuction):
                step_operator_sum = sum(
                    float(r["operator_balance_eur"])
                    for r in env._last_community_market_settlement
                )
                self.check("auction zero-sum operator balance", step_operator_sum, 0.0)
        if financial:
            self.check(
                "operator/member/external cash conservation",
                sum(v["cost_eur"] for v in self.members.values())
                - sum(v["operator_balance_eur"] for v in self.members.values()),
                sum(x["external_cash_eur"] for x in self.intervals) + external_cash,
            )
        self.intervals.append(
            dict(
                time_step=t,
                names=names,
                external_cash_eur=external_cash,
                net_kwh=sum(r["net"] for r in rows.values()),
                cost_eur=sum(
                    float(r["building"].net_electricity_consumption_cost[t])
                    for r in rows.values()
                ),
            )
        )

    def expected_rows(self):
        rows = {}
        bags = dict(self.sinks)
        for stock in self.stocks.values():
            self.space.add(bags, (stock["owner"], "stored"), stock["mix"])
        keys = self.space.keys
        for (recipient, destination), bag in bags.items():
            for i in np.flatnonzero(np.abs(bag[:, 0]) > 1e-10):
                origin, producer = keys[i]
                rows[origin, producer, recipient, destination] = bag[i]
        return rows

    def _check_cohorts(self):
        observed = {}
        for row in self.env._provenance_service.source_destinations():
            key = tuple(
                row[k] for k in ("origin", "producer", "recipient", "destination")
            )
            observed[key] = np.array([row["energy_kwh"], row["carbon_kgco2"]])
        expected = self.expected_rows()
        keys = list(set(expected) | set(observed))
        zero = np.zeros(2)
        # The ledger and the audit round each interval's float32 series differently (the ledger derives the
        # load from the net exchange, the audit sums the devices), so a cohort's rounding grows with the
        # gross flow of the recipient's bus, not with the cohort itself (#488).
        self.check_many(
            lambda k: "provenance " + str(keys[k // 2]) + " " + ("kwh", "kgco2")[k % 2],
            np.array([observed.get(key, zero) for key in keys]).ravel(),
            np.array([expected.get(key, zero) for key in keys]).ravel(),
            scale=np.array([self.gross_flows.get(key[2], zero) for key in keys]).ravel(),
        )

    def finish(self, *, check_kpis=True):
        self.boundary()
        expected = self.expected_rows()
        source = defaultdict(lambda: np.zeros(2))
        destination = defaultdict(lambda: np.zeros(2))
        for (origin, producer), value in self.sources.items():
            source[origin] += value
        for (origin, producer, recipient, dest), value in expected.items():
            destination[origin] += value
        for origin in set(source) | set(destination):
            for i, unit in enumerate(("kwh", "kgco2")):
                self.check(
                    "global source/destination " + origin + " " + unit,
                    source[origin][i],
                    destination[origin][i],
                )
        actual_members, actual_district = self.env._provenance_service.summary()
        for name, values in self.members.items():
            self.check(
                "direct PV " + name,
                actual_members[name]["pv_load_direct_kwh"],
                values["pv_load_direct_kwh"],
                scale=self.provenance_scale("pv_load_direct_kwh", name),
            )
        for direction in ("local_import", "local_export"):
            for name in self.members:
                bag = self.transfers.get((name, direction))
                # The ledger shares the float32 net exchange, the audit its own net: scaled as the cohorts.
                self.check(
                    "local transfer " + name + " " + direction,
                    actual_members[name][direction + "_kwh"],
                    total(bag),
                    scale=self.provenance_scale(direction + "_kwh", name),
                )
        if check_kpis:
            # Only control rows are checked, and they do not depend on the baseline. The baseline is given no BAU
            # EV charging, so no BAU run is needed and the audit also works on envs whose devices changed after
            # loading.
            env = getattr(self.env, 'unwrapped', self.env)
            # Departed and not yet joined members too: the KPIs read their series.
            pool = getattr(getattr(env, '_topology_service', None), 'member_pool', None) or {}
            buildings = list({id(b): b for b in [
                *(env.buildings or []), *pool.values(), *(getattr(env, '_all_buildings', None) or []),
            ]}.values())
            sources = [b.__dict__.get('_baseline_ev_charging_source') for b in buildings]
            for b in buildings:
                b._baseline_ev_charging_source = _no_ev_charging
            try:
                frame = env.evaluate_v2(include_business_as_usual=False)
            finally:
                for b, source in zip(buildings, sources):
                    if source is None:
                        b.__dict__.pop('_baseline_ev_charging_source', None)
                    else:
                        b._baseline_ev_charging_source = source
            values = {(r.name, r.cost_function): r.value for r in frame.itertuples()}
            for name, row in self.members.items():
                for suffix, key in [
                    ("cost_total_control_eur", "cost_eur"),
                    ("energy_grid_total_import_control_kwh", "import_kwh"),
                    ("energy_grid_total_export_control_kwh", "export_kwh"),
                    ("solar_self_consumption_total_generation_kwh", "pv_generated_kwh"),
                ]:
                    self.check(
                        "KPI " + name + " " + suffix,
                        values[name, "building_" + suffix],
                        row[key],
                    )
                for kind, prefix in [("stationary", "battery"), ("ev", "ev")]:
                    for direction in ("charge", "discharge"):
                        suffix = (
                            "v2g_export"
                            if kind == "ev" and direction == "discharge"
                            else direction
                        )
                        self.check(
                            "equipment KPI " + name + " " + kind + " " + direction,
                            values[
                                name, "building_" + prefix + "_total_" + suffix + "_kwh"
                            ],
                            row.get(kind + "_" + direction + "_kwh", 0.0),
                        )
            appliance_audit = self.env.get_deferrable_service_audit()
            for name, row in self.members.items():
                self.check(
                    "appliance physical service " + name,
                    appliance_audit["buildings"]
                    .get(name, {})
                    .get("served_energy_kwh", 0.0),
                    row.get("appliance_kwh", 0.0),
                )
            summaries = self.expected_summary()
            scales = self.residual_scales(summaries["District"])
            for name, summary in summaries.items():
                level = "district" if name == "District" else "building"
                for key, expected_value in summary.items():
                    if name == "District" and key in scales:
                        scale = scales[key]
                    else:
                        scale = self.provenance_scale(key, None if name == "District" else name)
                    self.check(
                        "provenance KPI " + name + " " + key,
                        values[name, level + "_energy_provenance_" + key],
                        expected_value,
                        scale=scale,
                    )
            for key, suffix in [
                ("net_kwh", "energy_grid_total_net_exchange_control_kwh"),
                ("cost_eur", "cost_total_control_eur"),
            ]:
                self.check(
                    "district KPI " + suffix,
                    values["District", "district_" + suffix],
                    sum(r[key] for r in self.members.values()),
                )
        return dict(
            definition_version=DEFINITION_VERSION,
            status="pass",
            completed_intervals=len(self.intervals),
            checks=self.check_count,
            max_absolute_error=self.max_error,
            max_tolerance_fraction=self.max_scaled_error,
            absolute_tolerance=self.atol,
            relative_tolerance=self.rtol,
            flow_relative_tolerance=self.flow_rtol,
            source_free_circulation_intervals=self.singular_networks,
            members={k: dict(v) for k, v in self.members.items()},
            carbon_boundary="acquisition_carbon; unknown input energy remains in explicit unknown cohorts",
            initial_inventory_kwh=sum(self.initial_inventory.values()),
            final_inventory_kwh=sum(total(s["mix"]) for s in self.stocks.values()),
            expected_provenance=self.expected_summary(),
            source_destinations=[
                dict(
                    origin=k[0],
                    producer=k[1],
                    recipient=k[2],
                    destination=k[3],
                    energy_kwh=float(v[0]),
                    carbon_kgco2=float(v[1]),
                )
                for k, v in sorted(expected.items())
            ],
        )

    def expected_summary(self):
        rows = {}
        expected = self.expected_rows()
        for name, stats in self.members.items():
            summary = {
                key: stats[key]
                for key in (
                    "pv_generated_kwh",
                    "external_import_kwh",
                    "external_purchase_emissions_kgco2",
                    "pv_load_direct_kwh",
                )
            }
            summary["unknown_input_kwh"] = sum(
                v[0]
                for (origin, producer), v in self.sources.items()
                if producer == name and origin == "unknown"
            )
            summary["external_purchase_unknown_carbon_kwh"] = sum(
                v[0]
                for (origin, producer), v in self.sources.items()
                if producer == name and origin == "grid_unknown_carbon"
            )
            for dest in DESTINATIONS:
                entries = [
                    (key[0], v)
                    for key, v in expected.items()
                    if key[2] == name and key[3] == dest
                ]
                for prefix, origins in [
                    ("pv", {"pv"}),
                    ("grid", {"grid", "grid_unknown_carbon"}),
                    ("unknown", {"unknown"}),
                ]:
                    summary[prefix + "_" + dest + "_kwh"] = sum(
                        v[0] for origin, v in entries if origin in origins
                    )
                summary["carbon_" + dest + "_kgco2"] = sum(
                    v[1] for origin, v in entries
                )
                summary["carbon_unknown_" + dest + "_kwh"] = sum(
                    v[0]
                    for origin, v in entries
                    if origin in {"unknown", "grid_unknown_carbon"}
                )
            for direction in ("local_import", "local_export"):
                bag = self.space.rows(self.space.fit(self.transfers.get((name, direction), np.zeros((0, 2)))))
                summary[direction + "_kwh"] = total(bag)
                summary["pv_" + direction + "_kwh"] = sum(
                    v[0] for (origin, _), v in bag.items() if origin == "pv"
                )
                summary["grid_" + direction + "_kwh"] = sum(
                    v[0]
                    for (origin, _), v in bag.items()
                    if origin in {"grid", "grid_unknown_carbon"}
                )
            summary["pv_load_after_storage_kwh"] = max(
                summary["pv_load_kwh"] - summary["pv_load_direct_kwh"], 0.0
            )
            rows[name] = summary
        district = {
            key: sum(r[key] for r in rows.values())
            for key in next(iter(rows.values()), {})
        }
        for origin, source_key, unit in RESIDUAL_SOURCES:
            district[origin + "_balance_residual_" + unit] = district.get(
                source_key, 0.0
            ) - sum(
                district.get(origin + "_" + dest + "_" + unit, 0.0)
                for dest in DESTINATIONS
            )
        pv = district.get("pv_generated_kwh", 0.0)
        district["pv_useful_building_ratio"] = (
            district.get("pv_load_kwh", 0.0) / pv if pv > 0 else None
        )
        district["pv_useful_with_mobility_ratio"] = (
            (district.get("pv_load_kwh", 0.0) + district.get("pv_mobility_kwh", 0.0))
            / pv
            if pv > 0
            else None
        )
        rows["District"] = district
        return rows

    def provenance_scale(self, key, member=None):
        """Gross bus flow that scales the rounding of provenance KPI `key` of `member` (the district if None).

        Energies (``*_kwh``) use the gross energy flow and emissions (``*_kgco2``) the gross flow weighted by
        the grid carbon intensity; ratios and other values have no flow scale.
        """

        unit = 0 if key.endswith("_kwh") else 1 if key.endswith("_kgco2") else None
        if unit is None:
            return 0.0
        flows = self.gross_flows.values() if member is None else [self.gross_flows.get(member, np.zeros(2))]
        return float(sum(flow[unit] for flow in flows))

    @staticmethod
    def residual_scales(district):
        """Return the gross flow of each district balance residual: |source| plus the |destination flows|."""

        return {
            origin + "_balance_residual_" + unit: abs(district.get(source_key, 0.0))
            + sum(
                abs(district.get(origin + "_" + dest + "_" + unit, 0.0))
                for dest in DESTINATIONS
            )
            for origin, source_key, unit in RESIDUAL_SOURCES
        }
