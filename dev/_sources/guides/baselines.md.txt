# Baselines reference

What each baseline does with each piece of equipment, its settings, and how
the KPIs compute it. [Baselines](https://www.citylearn.net/overview/baselines.html)
explains the idea and the ladder from the simplest reference to the best
informed.

CityLearn has three kinds of reference, for three questions: business as usual
for comparing controllers, the counterfactual without storage behind the
`baseline` KPIs, and a reference power for demand-response settlement.

## Business as usual: the operational reference

`BusinessAsUsualAgent` represents day-to-day equipment operation without
learning, forecasts or price optimization. It runs the configured community,
including its demand, generation, devices, schedules and electrical constraints.
It is not a scenario with all equipment switched off.

| Equipment or service | BAU behaviour |
|---|---|
| EVs | Requests maximum charging power as soon as an EV is connected, until 100% SOC by default, or until the user's requested departure SOC (see below). Ignores deadlines, prices and solar forecasts and never requests V2G. Electrical limits share the available power proportionally between simultaneous requests. |
| Stationary batteries | Requests charging from estimated local PV surplus and discharging to cover estimated local demand. The dispatch budget accounts for EV charging and appliance starts before the stationary battery. |
| Flexible appliances | Requests the next pending cycle at its first feasible start opportunity. |
| Electrical connection | The simulator applies the configured total and per-phase import/export limits; equipment and simulator constraints determine the applied energy. |
| Local sharing | The scenario's settlement rules value the resulting trajectory. BAU does not optimize the allocation or local-market price. |
| Demand response | Runs under the scenario, but has no policy that optimizes an activation target, payment or penalty. |
| HVAC (`heating_device`, `cooling_device`, `cooling_or_heating_device`) | Requests the action that delivers the dataset's own heating or cooling demand at each step (see [HVAC and the baseline version](baselines.md#hvac-and-the-baseline-version)). CityLearn 3.6.0 requested zero, so in buildings with temperature dynamics its BAU neither heated nor cooled. |
| Other active actions | Requests zero, clipped to the action bounds. This is not a dedicated thermal-storage or escalator policy; the effect of zero follows each device's action contract. |

### Choosing the BAU charging target

`BusinessAsUsualAgent` has two EV charging targets:

| `ev_charge_target` | Definition | EV behaviour |
|---|---|---|
| `'full'` (default) | `immediate-full-charge-v4` | Charges to 100%, as the BAU of CityLearn 3.1–3.3. |
| `'requested'` | `immediate-user-target-v3` | Charges up to the user's requested departure SOC. The last command is limited to the remaining energy gap; if that command would fall below the charger's minimum power, the last step charges at the minimum power and crosses the target slightly, as the rule-based baselines do, so the EV does not leave below it. Unlike the default, it does not charge above the requested SOC, apart from that small crossing. |

Everything else is the same. Select the BAU used as the KPI reference by
`evaluate_v2()` with the environment setting
`business_as_usual_ev_charge_target`, as a constructor argument or a schema key:

```python
env = CityLearnEnv(schema, business_as_usual_ev_charge_target='requested')
agent = BusinessAsUsualAgent(env, ev_charge_target='requested')
```

The exported metadata records the selected definition. Compare results only
against references with the same definition.

All baselines in `citylearn.agents.baseline` read the same named, unnormalized
entity observations (current state, schedules and the simulator's published
forecasts). They work with the flat and the entity interface and return flat
action vectors in `env.action_names` order.

With robustness observation events (see the
[Robustness reference](robustness_reference.md)), a baseline run as a controller reads the corrupted observations under both interfaces and takes the
same actions. Under the flat interface the env corrupts only the flat vectors, so
`predict(observations)` applies the step's events to the entity observations the
baseline reads, as the entity interface does. The native BAU sidecar of
`evaluate_v2()` receives the same robustness observation view when robustness is
enabled, so it matches an external `BusinessAsUsualAgent(env)` rollout on the
same scenario under observation, forecast, action and asset faults.

When robustness is disabled and a baseline builds these entity observations
itself (under the flat interface, or in the native BAU sidecar via
`predict([])`), `BusinessAsUsualAgent` leaves out the groups its rule engine
does not read: the derived forecasts, the temporal features, the building and
community flexible capacities and the action feedback of the chargers and
deferrable appliances. Their columns stay zero, the observation names and every
other value are unchanged, and so are its actions. With robustness enabled, it
builds the observation payload in full so observation and forecast events apply
as on the entity interface.

### HVAC and the baseline version

In the datasets whose buildings have temperature dynamics (an LSTM model), the
HVAC is an action: `heating_device`, `cooling_device` or
`cooling_or_heating_device`, the fraction of the device's nominal power made
available. The bundled datasets with an active HVAC action are
`quebec_neighborhood_with_demand_response_set_points`,
`quebec_neighborhood_without_demand_response_set_points`,
`tx_travis_county_neighborhood`, `vt_chittenden_county_neighborhood`,
`ca_alameda_county_neighborhood`, `baeda_3dem` and the
`citylearn_challenge_2023_*` datasets.

The BAU runs the HVAC as a building without optimisation does. At each step it requests the action that delivers
the dataset's own heating or cooling demand, the as-simulated `heating_demand`
and `cooling_demand` of the building file (the energy simulation's
`*_demand_without_control` series):

    action = device input energy for the demand / (nominal power × dataset step in hours)

clipped to the action bounds. The device limits apply as for any other action:
the nominal power, the heat pump COP at the outdoor temperature and, during an
outage, the local supply. A service is used only in the steps whose `hvac_mode`
allows it; with `cooling_or_heating_device` the larger of the two demands sets
the sign. The BAU does not pre-heat, pre-cool, follow prices or use the thermal
storage, which still receives zero.

CityLearn 3.6.0 requested zero for those actions, so once the LSTM warm-up
ended its BAU buildings were neither heated nor cooled. Indoor temperatures
drifted away from the set points and every `*_business_as_usual` row compared
the controller with unheated (or uncooled) houses
([#362](https://github.com/citylearn-project/CityLearn/issues/362)).
`baseline_version` 1, which kept that BAU, was removed in CityLearn 3.8.1.

| `baseline_version` | KPI baseline | BAU HVAC | BAU definition |
|---|---|---|---|
| `2` | EV charging of the `'full'` BAU added back | delivers the dataset heating and cooling demand | `immediate-full-charge-v4+hvac-dataset-demand-v1` on datasets with HVAC actions, `immediate-full-charge-v4` on the others |

(With `business_as_usual_ev_charge_target='requested'` the definition starts
with `immediate-user-target-v3` instead.)

The HVAC rule changes the `*_business_as_usual` rows, and the
`*_delta_to_business_as_usual_*` and `*_ratio_to_business_as_usual_*` values,
on datasets with HVAC actions only. On datasets without HVAC actions the BAU,
its definition and identity, and every KPI are the same, bit for bit, as before
the HVAC rule was added.
Comparisons report runs with different baseline versions, such as an export of
an earlier release made with version 1, as incompatible.

On Quebec (`quebec_neighborhood_without_demand_response_set_points`, steps
0–335), the default BAU now heats the houses:

| Quebec, steps 0–335 | Before (BAU HVAC at zero) | Now (default) |
|---|---|---|
| BAU mean / minimum indoor temperature (°C) | 3.4 / −12.8 | 20.6 / 17.2 |
| BAU `district_comfort_resilience_discomfort_overall_ratio` | 0.183 | 0.026 |
| `district_cost_total_business_as_usual_eur` | 631.8 | 4,403.8 |
| `RBCSmartPolicy` `district_cost_ratio_to_business_as_usual_total_ratio` | 6.970 | 1.000 |
| `ZeroActionAgent` `district_cost_ratio_to_business_as_usual_total_ratio` | 1.000 | 0.143 |

```python
env = CityLearnEnv('quebec_neighborhood_without_demand_response_set_points')
agent = BusinessAsUsualAgent(env)  # hvac='dataset_demand', from the env
off = BusinessAsUsualAgent(env, hvac='off')  # HVAC at zero
```

`BusinessAsUsualAgent(env, hvac=...)` overrides the default for that agent:
`'off'` sends zero, `'dataset_demand'` delivers the dataset demand. The native
BAU of `evaluate_v2()` always delivers the dataset demand on datasets with HVAC
actions.

**The rule-based baselines run the HVAC the same way.** `RBCBasicPolicy`,
`RBCSmartPolicy`, `RBCCommunityPolicy` and `RBCMarketPolicy` deliver the dataset
heating and cooling demand with the same rule as the BAU
(see [HVAC of the rule-based baselines](baselines.md#hvac-of-the-rule-based-baselines)).
Their ratios to the BAU therefore compare houses
that are heated and cooled alike. `ZeroActionAgent` still sends zero, and so
does any controller of your own that does not drive the HVAC: its
`*_ratio_to_business_as_usual_*` values look much better only because the BAU
pays for heating and cooling and it does not. Read the ratios to the BAU
together with the comfort KPIs (`*_comfort_resilience_discomfort_*`).
`evaluate_v2()` has no `*_business_as_usual` comfort rows, so to see the BAU
comfort, run `BusinessAsUsualAgent` as the controller and read its comfort
KPIs.

### Known limits

Since CityLearn 3.9.0 ([#523](https://github.com/citylearn-project/CityLearn/issues/523)), `BusinessAsUsualAgent`, `RBCBasicPolicy`, `RBCSmartPolicy`, `RBCCommunityPolicy` and `RBCMarketPolicy` (as well as the `evaluate_v2()` BAU sidecar) all operate strictly on the same causal `t - 1` settled observations as learned controllers (`_use_current_step_load = False`). At `t = 0`, settled load and PV observations are `0.0`, so dispatch relies on decision-time inputs (SOC, prices, forecasts, connected EV requests and announced deferrables) until the first interval settles. Because settled `t - 1` load and PV can differ from step `t` realizations (especially on hourly datasets or steps with sudden thermal/PV ramps), actual PV surplus can be smaller than the causal estimate and a charge request can increase grid import; the simulator still enforces all configured electrical limits. (Between CityLearn 3.7.0 and 3.8.5, [#400](https://github.com/citylearn-project/CityLearn/issues/400) temporarily used step `t` non-shiftable load and PV before [#523](https://github.com/citylearn-project/CityLearn/issues/523) enforced strict `t - 1` causality.)

The BAU battery serves only the EV power the
EV can still accept: the `available_charge_power_kw` observation of the
`entity_core_electrical` bundle, or, without that bundle, an estimate from the
observed SOC, battery capacity, charger power and charger efficiency and the
step length. The observation also divides by the EV battery's one-way
efficiency, which is not observable without the bundle, so the estimate
reserves slightly less power than the observation. Neither
includes the EV battery's capacity-power curve, so at steps of a few seconds
near 100% SOC the battery can still discharge more than the EV takes. The
estimate also omits the electrical-service import limit, which the bundle
includes, and capacity fade: under physics version 2 the observation stops at
the EV battery's degraded capacity, where charging stops, but without the bundle
no observation shows the fade, so the estimate stops at the nominal capacity and
can reserve power for a faded EV that is already full. The rule-based baselines
reserve the EV power they command.

Without that bundle the baselines also do not observe the building's import and
export, so they take PV generation above the observed load as the surplus the
battery may store. Export alone is not counted as surplus, because it can come
from a battery discharge that overshot the load in the last step; counting it
made the battery recharge from the grid in the next step.

### Default parameters

Keyword arguments override the policy hyperparameters. Unknown names raise a
`ValueError`. The main BAU parameters are:

| Parameter | Default | Meaning |
|---|---:|---|
| `ev_normal_charge_rate` | `1.0` | EV charge command while below the target, as a fraction of maximum charger power. |
| `storage_min_soc` | `0.20` | Stop requesting battery discharge below this SOC. |
| `storage_max_soc` | `0.90` | Stop requesting battery charge above this SOC. |
| `storage_charge_rate` | `1.0` | Maximum battery charge command for PV surplus. |
| `storage_discharge_rate` | `1.0` | Maximum battery discharge command for local import. |
| `pv_surplus_threshold_kw` | `0.05` | PV surplus that triggers battery charging. |
| `normal_storage_discharge_import_threshold_kw` | `0.05` | Local import that triggers battery discharge. |
| `deferrable_start_action` | `1.0` | Start command for a ready flexible appliance. |

The storage thresholds decide whether to request charge or discharge; they are
not hard SOC constraints. Physical battery limits are applied by the simulator.

See [Run your first simulation](https://www.citylearn.net/quickstart.html) for a
complete run using these defaults. A customized BAU is created explicitly:

```python
from citylearn.agents.baseline import BusinessAsUsualAgent

agent = BusinessAsUsualAgent(env, storage_min_soc=0.10, storage_max_soc=0.95)
```

Label customized runs with their parameter values. The automatic comparison
described below instantiates the native default BAU; it does not inherit
parameters from a separate agent created by the user.

## Rule-based baselines

Four rule-based controllers give progressively better-informed references
between BAU and a learned controller. Run them on the same members, files,
windows, seeds and market conditions as the candidate.

| Agent | Policy |
|---|---|
| `RBCBasicPolicy` | Uses the current price and service urgency for EVs and flexible appliances. EVs receive the minimum charge that meets their departure target, raised when the price is cheap. Appliances start when urgent or cheap. The battery performs self-consumption. |
| `RBCSmartPolicy` | Uses price forecasts and the forecast local PV surplus to schedule EV charging and appliance starts. The battery combines self-consumption, price arbitrage and a service reserve. It uses only building-local and public observations. |
| `RBCCommunityPolicy` | Adds energy shareable between community members. When the community market is enabled, the batteries can support expensive periods once community import reaches `community_import_threshold_kw` (15 kW by default). This value triggers an action; the observed peak can exceed it. Without a community market it shares no energy and follows Smart's economic rules, but, unlike Smart, it is not restricted to building-local observations. |
| `RBCMarketPolicy` | Extends `RBCSmartPolicy` with causal step-ahead peer-to-peer market bidding and delivery tracking when `community_market` uses a bid-clearing mechanism (`type: "uniform_double_auction"` or custom `MarketMechanism`). At step `t`, it adjusts battery dispatch toward the building's locked P2P contract `market_cleared_quantity_kwh` when `deliver_cleared_contracts=True`, and submits step-ahead `market_bid_quantity` / `market_bid_price` curves (`bid_levels >= 1`) from forecast `t + 1` load/PV surplus, battery SOC headroom and price/SOC thresholds (`surplus_sell_price_ratio=0.08`, `deficit_buy_price_ratio=0.92`, `battery_buy_price_ratio=0.35`, `battery_sell_price_ratio=0.68`, `battery_buy_soc_threshold=0.85`, `battery_sell_soc_threshold=0.45`). When `uses_bids` is `false`, it behaves identically to `RBCSmartPolicy`. |

All four stop charging an EV 0.001 SOC below its target. In the last interval before departure they may draw up to 25% more AC energy than the battery-side gap (`EV_LAST_INTERVAL_LOSS_ALLOWANCE`), to cover the charger and battery losses they cannot observe, and at least the charger's minimum power. Their own required charging rate is battery-side, with a deadline buffer and a service margin for those losses; with the `entity_core_electrical` observations they also take the AC-side `min_required_action_normalized`, which already includes the losses at full charger power, and use the larger of the two without adding the margin to it.

### HVAC of the rule-based baselines

The engines dispatch the batteries, EV chargers and flexible appliances. The
HVAC actions (`heating_device`, `cooling_device`, `cooling_or_heating_device`)
follow `hvac`:

| `hvac` | HVAC actions |
|---|---|
| `'dataset_demand'` (default) | Deliver the dataset's own heating and cooling demand at each step, with the rule of the default BAU (see [HVAC and the baseline version](baselines.md#hvac-and-the-baseline-version)): a thermostat that meets the load, without optimisation. |
| `'off'` | Zero, as before. On datasets with temperature dynamics the houses are neither heated nor cooled. |

On datasets without HVAC actions both give the same results, bit for bit, and
the same `comparison_identity()`. On datasets with HVAC actions the identity
records `hvac='dataset_demand'` and the definition version gets the suffix
`+hvac-dataset-demand-v1`, so these runs are not mixed with runs from earlier
releases. Thermal storage still receives zero.

On Quebec (`quebec_neighborhood_without_demand_response_set_points`, steps
0–335), `RBCBasicPolicy`, `RBCSmartPolicy` and `RBCCommunityPolicy` heat the
houses as the default BAU does. The mean indoor temperature is 20.6 °C instead of 3.4 °C, the minimum
17.2 °C instead of −12.8 °C, and
`district_comfort_resilience_discomfort_overall_ratio` goes from 0.183 to
0.026. Quebec has no batteries or EVs, so they then run exactly as the BAU:
cost 4,403.8 EUR and a cost ratio of 1.000. With `hvac='off'` they cost
631.8 EUR, a ratio of 0.143. Against the BAU of CityLearn 3.6.0, which did
not heat, their cost ratio was 6.970.

```python
smart = RBCSmartPolicy(env)               # HVAC meets the dataset demand
legacy = RBCSmartPolicy(env, hvac='off')  # HVAC at zero, as before
```

Smart and Community use the entity observation bundles when the schema enables
them: `entity_core_electrical` for measured import and export,
`entity_forecasts_existing` and `entity_forecasts_derived` for price and PV
forecasts, and `entity_community_operational` for community import and surplus.
The simulator leaves them off unless the schema turns them on; some bundled
datasets do (for example `citylearn_challenge_2022_phase_all_plus_evs` and the
dynamic-topology demo), others do not (for example
`citylearn_three_phase_electrical_service_demo`). Without the community bundle, Community cannot
observe community import or surplus; without the forecast bundles, Smart and
Community fall back to the current price and PV.
Enable them in the schema, for example
`"observation_bundles": {"entity_community_operational": true}`.

Smart and Community charge the battery from the grid at a cheap price only when
no local PV surplus is forecast. With `entity_forecasts_derived` that forecast is
`forecast_net_next_*_kw`. Without it, the solar forecast stands in: a building with
PV does not charge from the grid at a cheap price while its PV forecast, or an
irradiance forecast (`*_solar_irradiance_predicted_*`) above 100 W/m², says that
PV is coming. Without any solar forecast the cheap-price grid charge works as
before. Up to `smart-local-v3` and `community-v3`, the missing surplus forecast
read as zero, so on datasets such as `citylearn_challenge_2022_phase_all` the
batteries filled from the grid before sunrise and then exported the PV they could
not store ([#400](https://github.com/citylearn-project/CityLearn/issues/400)).

`RBCBasicPolicy` compares the current price with fixed thresholds,
`basic_cheap_price_eur_kwh=0.0765` and `basic_expensive_price_eur_kwh=0.1078`.
They are the terciles of the 2023 Portuguese day-ahead price used to calibrate
the policy. For another tariff, set both thresholds in the dataset's price unit,
or use `basic_price_policy='forecast_relative'` to compare the current price
with the price forecast:

```python
from citylearn.agents.baseline import RBCBasicPolicy, RBCCommunityPolicy

basic = RBCBasicPolicy(env, basic_cheap_price_eur_kwh=0.20, basic_expensive_price_eur_kwh=0.35)
community = RBCCommunityPolicy(env, community_import_threshold_kw=10.0)
```

These policies are ported from the Soft-CPS Algorithms baselines (commit
`725a72a`) and keep their rules and defaults, with two CityLearn extensions. The
HVAC rule above is CityLearn's own (`hvac='off'` gives the zero HVAC of the
port). Since CityLearn 3.9.0 ([#523](https://github.com/citylearn-project/CityLearn/issues/523)),
`basic-v4`, `smart-local-v4` and `community-v4` plan strictly from the causal
settled observations of step `t - 1` (`_use_current_step_load = False`), as the
BAU and the Soft-CPS port do (between 3.7.0 and 3.8.5 they temporarily used
step `t` load and PV under [#400](https://github.com/citylearn-project/CityLearn/issues/400)).
The solar forecast that stands in for a missing PV-surplus forecast is also
CityLearn's own; it never acts where `entity_forecasts_derived` is enabled, as on
`pt_rec_*` and `citylearn_challenge_2022_phase_all_plus_evs`.
`agent.comparison_identity()` records the class, the definition version and the
resolved parameters for experiment manifests.

The rule baselines can also guide the exploration of `SACRBC` and `MARLISARBC`.
Pass an instance built on the same environment, the class or its import path as
`rbc`. On datasets with HVAC actions the exploration then runs the HVAC at the
dataset demand, as the rule baseline does; pass `hvac='off'` to keep the zero
HVAC. With a class or an import path, the learner's own hyperparameters stay
with the learner, and the remaining keyword arguments go to the baseline:

```python
from citylearn.agents.baseline import RBCBasicPolicy
from citylearn.agents.sac import SACRBC

agent = SACRBC(env, rbc=RBCBasicPolicy, lr=3e-4, batch_size=256, basic_price_policy='forecast_relative')
agent = SACRBC(env, rbc=RBCBasicPolicy(env, basic_price_policy='forecast_relative'), lr=3e-4)
```

The reinforcement learning controllers (`SAC`, `SACRBC`, `MARLISA`,
`MARLISARBC`, `TabularQLearning`) read flat observation vectors and require
`interface='flat'`; on the entity interface they raise a `ValueError`, and so do
the hour-based controllers of `citylearn.agents.rbc` (`BasicRBC`,
`OptimizedRBC`, `BasicBatteryRBC`). The baselines of `citylearn.agents.baseline`,
`ZeroActionAgent` included, and the random `Agent` work with both interfaces.

The baselines of `citylearn.agents.baseline` and the default schedules of
`BasicRBC`, `OptimizedRBC`, `BasicBatteryRBC` and
`BasicElectricVehicleRBC_ReferenceController` return actions in the units of
`CityLearnEnv`, where 0 leaves a battery idle. These wrappers read 0 as the
lower bound of an action, which is full discharge for a battery:
`NormalizedActionWrapper`, `NormalizedSpaceWrapper`, `DiscreteActionWrapper`,
`DiscreteSpaceWrapper`, `TabularQLearningActionWrapper` and
`TabularQLearningWrapper`. The controllers therefore raise a `ValueError` on an
environment with such a wrapper, also as the guide of `SACRBC` or `MARLISARBC`.
The check has these exceptions:

- The normalizing wrappers are accepted where the bounds of every action are 0
  and 1, or both 0, because they then leave the actions as they are.
- An `action_map` that you pass to `HourRBC` or its subclasses can hold
  normalized values for `NormalizedActionWrapper`.
- A subclass that converts its actions for the wrapper itself sets the class
  attribute `converts_action_units = True`, which turns the check off. If a
  subclass of `SACRBC` converts the actions of its guide, set the attribute
  there and build the guide on `env.unwrapped`, as in the example below. For
  `MARLISARBC`, convert the actions in a subclass of the guide, because
  `MARLISA` predicts the demand of the buildings from the actions before the
  learner returns them.
- A wrapper of your own that converts actions, and every wrapper inside it, is
  not checked, because your wrapper can restore the units. CityLearn recognizes
  it if it is a `gymnasium.ActionWrapper`, if it changes the values of
  `action_space`, or if it has its own `step()` and `action_space`. A wrapper
  that converts the actions in `step()` must therefore state the action space
  that it accepts. A subclass of one of the wrappers above is recognized if it
  replaces `action()`, or `step()` and `action_space`.
- An hour-based controller that was saved with CityLearn 3.10.3 or older is not
  checked. Build it again.

This learner scales the actions of its guide to the range from 0 to 1, which
`NormalizedSpaceWrapper` expects:

```python
import numpy as np
from citylearn.agents.baseline import RBCBasicPolicy
from citylearn.agents.sac import SACRBC
from citylearn.citylearn import CityLearnEnv
from citylearn.wrappers import NormalizedSpaceWrapper

class ScaledGuideSACRBC(SACRBC):
    converts_action_units = True

    def get_exploration_prediction(self, observations):
        actions = super().get_exploration_prediction(observations)
        spaces = self.env.unwrapped.action_space
        return [((np.array(a) - s.low)/(s.high - s.low)).tolist() for a, s in zip(actions, spaces)]

env = NormalizedSpaceWrapper(CityLearnEnv('citylearn_challenge_2022_phase_1', central_agent=False))
agent = ScaledGuideSACRBC(env, rbc=RBCBasicPolicy(env.unwrapped))
```

The baselines of `citylearn.agents.baseline` read the state of their own
environment, so they can guide a learner behind any wrapper. The hour-based
controllers read the hour from the observations of the learner. They are
therefore no guide for this example, because `NormalizedSpaceWrapper` also
changes the observations. Behind `NormalizedActionWrapper` alone they work.

### Automatic BAU evaluation

`env.evaluate_v2()` runs or reuses a separate BAU simulation up to the current
evaluation timestep. That simulation is rebuilt from the source schema, selected
members/EVs, episode window, timestep, topology mode and seed. It also re-applies
the environment's constructor overrides `simulate_power_outage`,
`solar_generation`, `active_actions`/`inactive_actions` and
`active_observations`/`inactive_observations`, so the reference simulates the
same equipment, generation and outages. It loads the buildings in the evaluated
environment's order, so per-building override lists reach the same buildings
when `buildings=[1, 0]` selects them in another order than the schema. It uses
entity mode when dynamic topology or demand response requires it. Rendering is
disabled for this internal comparison.

The reference reproduces what the schema and these constructor arguments define.
It cannot follow buildings, devices or chargers changed after loading, for
example a new charger `max_charging_power` or building `simulate_power_outage`.
Before it runs, it is compared with the evaluated environment as captured at its
last `reset()`: the building order, each building's `simulate_power_outage` and
active actions, the sizes and parameters of every device (heat pumps, heaters,
storage tanks, PV, batteries, chargers, appliances and EV batteries), and the
capacity and initial energy of batteries and EVs. A difference raises a
`ValueError` that names the setting; evaluate with
`include_business_as_usual=False` in that case. A change made after `reset()`
is not detected: the comparison covers the configuration captured at reset.

For stochastic power outages, CityLearn uses the model's explicit
`random_seed` when provided. Otherwise the built-in models derive their
seed from the environment seed, episode window and building name. The
controller and its native BAU reference therefore face the same outages
when they use the same model configuration.

Results are cached for the current episode and timestep. The output adds
`business_as_usual` values, `delta_to_business_as_usual` differences and
`ratio_to_business_as_usual` ratios for supported metrics:

```python
kpis = env.evaluate_v2()
reference_rows = kpis.loc[
    (kpis["level"] == "district")
    & kpis["cost_function"].str.contains("business_as_usual"),
    ["cost_function", "value"],
]
print(reference_rows.to_string(index=False))
```

Use `include_business_as_usual=False` to evaluate only the current run and
conventional counterfactual. `env.run_business_as_usual_baseline(force=True)`
recomputes the cached BAU reference.

## Conventional evaluation counterfactual

Names containing `baseline` rather than `business_as_usual` refer to the
evaluation conditions selected through `baseline_condition`. The default uses
the simulator's counterfactual series without storage and, for dynamic building
models, without partial-load control, while retaining PV.

"Without storage" removes the battery, the thermal storage and the EV charging
of the controlled run, and adds back the EV charging of the native BAU with the
`'full'` target: each car is charged on arrival at maximum power until it is
full, and never discharged. The cars get the energy they need, without V2G, and
the baseline does not depend on how the controller charged them, so a controller
that leaves the cars short does not lower its own baseline. The deferrable
appliances stay as the controller ran them. So does the HVAC, except in buildings
with temperature dynamics (LSTM): there the default condition uses the dataset's
ideal-load heating and cooling demand instead of the HVAC the controller ran. The
`baseline` rows therefore credit the controller with its storage dispatch, its
EV charging and its V2G against charging on arrival, and in buildings with
temperature dynamics also with its HVAC control. CityLearn 3.6.0 added nothing
back, so on EV datasets its baseline was a community whose cars never charged.

Apart from that EV charging, this is a counterfactual calculation from the run's
own series, not a second `BusinessAsUsualAgent` run. On datasets with EV
chargers the charging comes from the BAU sidecar, which every evaluation then
runs, also the legacy `evaluate()` and `evaluate_v2(include_business_as_usual=False)`,
with the `'full'` target whatever `business_as_usual_ev_charge_target` is. Without
the BAU rows the sidecar loads only the members with chargers and the EVs that
visit them (all of them with dynamic topology, demand response, robustness
events, EV SOC carry-over or per-member constructor arguments) and runs without the physics invariant checks, the energy
provenance ledger and the forecast, temporal and market observation bundles, which do
not change its actions; only the charger series are kept, until the next
`reset()`, and the sidecar is released. With `include_business_as_usual=True`
the BAU rows and the EV charging come from the same sidecar run. The run reports
its progress to the `progress_callback` of `evaluate_v2()` as the
`business_as_usual_sidecar` stage. Like the BAU rows, it cannot be built when
inputs, buildings or devices changed after loading, and evaluation then raises
`ValueError`.
`EvaluationCondition` also exposes alternatives, including removing PV.
Choose the same evaluation condition when comparing controllers. During a
simulated power outage the counterfactual, like the controlled run, exchanges
no energy with the grid: its net, cost and emission values are zero at those
time steps.

With the community market enabled under `type: "settlement"`, both the control and the counterfactual
costs are settled with the scenario's ex-post sharing rules, in the legacy, v2 and
equity-audit KPIs alike. When `community_market` uses a bid-clearing mechanism (`type: "uniform_double_auction"` or custom `MarketMechanism`), the default counterfactual without storage submits no bids (`q_i = 0`) and settles at the grid tariff, while the `BusinessAsUsualAgent` sidecar also submits zero bids (`q_i = 0`), so both `cost_ratio_to_baseline` and `cost_ratio_to_business_as_usual` credit an active controller for its equipment dispatch and its P2P market participation together.

For example, `district_cost_ratio_to_baseline_total_ratio` and
`district_cost_ratio_to_business_as_usual_total_ratio` have different
denominators. A value below one means lower cost than the named reference.

## Demand-response baseline

DR delivery is measured against mean net power in the configured pre-event
history window. The reference is frozen for each request, then used to measure
movement in the requested direction during its activation.

This reference is neither the conventional counterfactual nor a BAU rollout.
Configure `demand_response.baseline_window_seconds` and inspect baseline
validity alongside requested, delivered and credited response. See the
[DR schema](schema_reference.md#demand-response) and
[demand-response KPIs](kpis_reference.md#demand-response).

## A reference run selected in the UI

When comparing imported runs, the UI labels the first included simulation
in its imported list as **Compare baseline**. That is a user-selected run; it need not be the native
BAU. The `business_as_usual` columns inside each exported KPI table retain
their simulator-defined meaning.

Read [How to read the scorecard](scorecard.md) for matched-controller comparisons and
[CityLearn UI](https://www.citylearn.net/ui.html) for the visual workflow.

From 3.4.0, the BAU still charges EVs to 100% by default, now decided from the
entity observations like the other baselines; `ev_charge_target='requested'`
charges only to the requested departure SOC. Every native reference records
its definition version. References computed with another definition version
are not comparable. A release can also change the actions of a baseline and
keep its version, as 3.9.0 did, so compare a controller only with a reference
computed by the same CityLearn release; when in doubt, rerun both.
