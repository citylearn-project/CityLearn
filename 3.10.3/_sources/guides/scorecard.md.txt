# How to read the scorecard

The scorecard is a short selection of the KPIs of a finished run, chosen to
compare controllers. `env.scorecard()` returns it as a table. For the dataset of
the Get started guide it has 44 rows for the community and 28 for each
building. `env.scorecard(level="district")` keeps only the rows
of the community.

## What the table holds

| Column | What it holds |
|---|---|
| `cost_function` | The name of the KPI. |
| `value` | Its value. Empty (NaN) when it has no meaning in the run, for example a service ratio when no car left. |
| `name` | The building, or `District` for the whole community. |
| `level` | `building` or `district`. |
| `unit` | The unit of the value. |
| `description` | One sentence on what the KPI measures. |
| `status` | `current` or `canonical` for the names to use; `legacy` or `deprecated` for older names. |
| `replacement` | For an older name, the name that replaces it. |

## Read it row by row

| Question | Rows | How to read them |
|---|---|---|
| What did it cost? | Total cost, the cost of business as usual and the difference | Lower is better when the services were the same. A negative difference is a saving. |
| Did the cars leave ready? | Minimum acceptable departure service | Higher is better. The *feasible* variant counts only the cars that could have reached that charge before leaving. |
| Did the cars leave with the charge asked for, not more? | Departures within tolerance | Higher means closer to the target. Charging well above the target meets the minimum service but fails this one. |
| Were the electrical limits kept? | Violation energy | Lower is better; 0 means no excess after the limits were applied. |
| How much did the limits have to cut? | Requested-pressure energy | What the controller asked for above the limits. It is not a violation: the limits were applied. |
| How much were the batteries used? | Battery throughput and V2G export | Neither higher nor lower is better on its own. Read it with the cost and the service. |
| How much solar energy stayed local? | Solar self-consumption ratio | Higher means more of the solar energy was used inside the community. |
| How much energy crossed the connection to the grid? | Import, export and net exchange | Read the three together: a small net exchange can hide large imports and exports. |
| How sharp were the peaks? | Peak and load-factor ratios to business as usual | Below 1 is better than business as usual. The rules for peaks are in the [grid energy and load shape](kpis_reference.md#grid-energy-and-load-shape) family. |

Read the cost together with the service rows. A controller that lowers the
bill by leaving the cars without charge has not done better.

## Two references

Two references appear in the names, and they answer different questions:

- `business_as_usual`: the same community run by `BusinessAsUsualAgent`, the
  realistic reference. `evaluate_v2()` runs it in the background.
- `baseline`: the same run without the batteries and the thermal storage, with
  each car charged at full power when it arrives.

[Baselines](https://www.citylearn.net/overview/baselines.html) explains both.
Do not compare a `ratio_to_baseline` row with a `ratio_to_business_as_usual`
row: they divide by different references. When a reference is zero or very
small, a ratio can be 1 or empty; the [shared rules](kpis_reference.md#shared-rules)
of the KPIs reference give the exact rule.

## Service and accuracy for EVs

The two EV rows differ. With a target of 80% charge and a tolerance of 5 points:

- a car that leaves at 76% meets the minimum service and is within the band;
- a car that leaves at 90% meets the minimum service but is outside the band;
- a car that leaves at 70% meets neither.

Report the number of departures with these ratios, so that a reader knows how
many cars they describe.

## Keep your own selection

A study usually reports fewer rows. This keeps seven rows of the community and
saves them:

```python
kpis = env.evaluate_v2()
selected = [
    "district_cost_total_control_eur",
    "district_cost_total_business_as_usual_eur",
    "district_energy_grid_total_import_control_kwh",
    "district_ev_departure_audit_min_acceptable_service_feasible_ratio",
    "district_ev_departure_audit_within_tolerance_service_feasible_ratio",
    "district_electrical_service_phase_violations_energy_total_kwh",
    "district_electrical_service_phase_requested_pressure_energy_total_kwh",
]
scorecard = kpis.loc[
    (kpis["level"] == "district") & kpis["cost_function"].isin(selected),
    ["cost_function", "value"],
]
print(scorecard.to_string(index=False))
scorecard.to_csv("scorecard.csv", index=False)
```

When you build your own selection from the full table, keep the rows whose
`status` is `current` or `canonical`.

## Compare two controllers

Run each controller on the same community, the same days and the same random
seed. Put a column with the name of the controller in each table, join the
tables, and compare row by row. Keep empty values empty: an empty row means the
KPI does not apply, not that it is zero.

For several communities run together in a `MultiCommunityEnv` called `mc`,
`mc.scorecard(level="portfolio")` gives the same rows for all of them together
(`portfolio_*`), and `mc.scorecard()` adds the rows of each community.

## Add rows for your study

The default selection leaves out rows that only some studies need:

| Study | Rows to add |
|---|---|
| Emissions | `district_emissions_total_control_kgco2` |
| Flexible appliances | `district_deferrable_appliance_audit_resolved_completion_ratio` |
| Energy sharing | `district_energy_grid_community_market_grid_import_after_local_total_kwh`, `district_energy_grid_community_market_grid_export_after_local_total_kwh`, `district_cost_community_market_savings_total_eur` |
| Peaks | The peaks themselves, in kW: `district_energy_grid_shape_quality_peak_all_time_average_control_kw` and `district_energy_grid_shape_quality_peak_all_time_average_business_as_usual_kw` |
| Peer-to-peer market | `district_community_market_clearing_rate_ratio`, `district_community_market_clearing_price_volume_weighted_eur_per_kwh`, `district_community_market_traded_volume_total_kwh`, `district_community_market_backed_export_total_kwh` |
| Comfort | How far the rooms were too cold or too hot, in degree-hours: `district_thermal_service_audit_cold_degree_hours` and `district_thermal_service_audit_hot_degree_hours` |
| Demand response | The rows of the [demand response](kpis_reference.md#demand-response) family: requests, delivery, compliance, shortfall and net revenue |
| Faults | The rows of the [robustness](kpis_reference.md#robustness) family |

## Next

[Names in the default scorecard](https://www.citylearn.net/guides/scorecard_kpi_names.html):
the full list of rows that `env.scorecard()` returns.
