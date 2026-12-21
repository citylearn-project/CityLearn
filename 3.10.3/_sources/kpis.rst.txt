====
KPIs
====

A KPI (key performance indicator) is a number that describes a finished
simulation: what it cost, how much energy came from the grid, whether the cars
left with the charge they needed. CityLearn computes all of them with one call,
``env.evaluate_v2()``, which returns a table with one row for each KPI of each
building and of the community.

CityLearn has more than 1,200 KPI names, in 21 families. The rows of a run
depend on its community: a community without a peer-to-peer market has no
market rows, and the service rows of equipment that it does not have, such as
EVs, are empty. Nobody reads them all. Start with the scorecard below, then
open the family that answers your question. Each family page lists its KPIs
and gives the formulas.

A scorecard to start from
*************************

This is the selection that the project uses to compare controllers. It is a
suggestion, not a rule: a study reports the KPIs that answer its own question.
All of these rows are for the whole community. ``env.scorecard()`` returns
them with more rows: the values of the reference controller, the differences
from it, and rows for each building.

.. list-table::
   :header-rows: 1
   :widths: 30 50 20

   * - Question
     - KPI
     - Better when
   * - What did it cost?
     - ``district_cost_total_control_eur``
     - Lower
   * - How much less than without smart control?
     - ``district_cost_total_delta_to_business_as_usual_eur``
     - Negative
   * - How much energy came from the grid?
     - ``district_energy_grid_total_import_control_kwh``
     - Lower
   * - How high was the daily peak, against the reference?
     - ``district_energy_grid_shape_quality_peak_daily_average_to_business_as_usual_ratio``
     - Below 1
   * - How much carbon did the purchased energy carry?
     - ``district_energy_provenance_external_purchase_emissions_kgco2``
     - Lower
   * - How much of the solar energy was used locally?
     - ``district_solar_self_consumption_ratio_self_consumption_ratio``
     - Higher
   * - Did the cars leave with the charge they needed?
     - ``district_ev_departure_audit_min_acceptable_service_feasible_ratio``
     - 1.0
   * - Were the homes comfortable?
     - ``district_thermal_service_audit_discomfort_ratio``
     - Lower
   * - Were the electrical limits kept?
     - ``district_electrical_service_phase_violations_energy_total_kwh``
     - 0
   * - How much were the batteries used?
     - ``district_battery_total_throughput_kwh``
     - Read it beside the cost

Read the first two rows together with the service rows. A controller that
lowers the bill by leaving the cars without charge has not done better. A
service row is empty when the community has no such equipment.

.. citylearn-cards::
   :columns: 2

   guides/scorecard | How to read the scorecard | Each row explained, and how to compare two controllers with it.
   guides/scorecard_kpi_names | Names in the default scorecard | The full list of KPIs that the scorecard shows.

How a KPI is named
******************

The name of a KPI says what it measures. ``district_cost_total_control_eur``
reads:

* ``district``: the whole community. ``building`` is one member.
* ``cost``: the family.
* ``total``: the whole episode. ``daily_average`` is the mean of the days.
* ``control``: the controller that you ran. ``business_as_usual`` is the
  reference controller on the same community, ``baseline`` is the community
  without storage, and ``delta`` is the difference between your run and a
  reference.
* ``eur``: the unit.

:doc:`read_results` explains these parts with an example, and
:doc:`guides/baselines` describes the two references.

The families
************

Each family has its own page, with every KPI of the family, its unit, its
meaning and the formulas that compute it.

.. rubric:: Cost, energy and carbon

.. citylearn-cards::
   :columns: 3

   guides/kpi_family_cost | Cost | The electricity bill of each member and of the community.
   guides/kpi_family_energy_grid | Grid energy and load shape | Imports, exports, peaks, ramping and load factor.
   guides/kpi_family_emissions | Emissions | The carbon emissions of the energy imported from the grid.

.. rubric:: Local energy

.. citylearn-cards::
   :columns: 3

   guides/kpi_family_solar_self_consumption | Solar self-consumption | PV generation and the share that is used locally.
   guides/kpi_family_community_market | Community market | Energy traded between members, the bill with and without it, and the saving.
   guides/kpi_family_energy_provenance | Energy provenance | Where PV, grid and stored energy went, and the carbon it carried.

.. rubric:: Equipment and comfort

.. citylearn-cards::
   :columns: 3

   guides/kpi_family_battery | Batteries | Charge, discharge, full cycles and loss of capacity.
   guides/kpi_family_ev | Electric vehicles | Departure service, energy charged and energy given back.
   guides/kpi_family_deferrable_appliance | Flexible appliances | Cycles completed and missed, delay and energy served.
   guides/kpi_family_escalator | Escalators | Passengers served, changes of state and energy used.
   guides/kpi_family_electrical_service_phase | Electrical service and phases | Energy above the limits, and the load and the peak of each phase.
   guides/kpi_family_comfort_resilience | Comfort and resilience | Time outside the comfort band, and service during outages.

.. rubric:: Grid services, fairness and faults

.. citylearn-cards::
   :columns: 3

   guides/kpi_family_demand_response | Demand response | Response asked, delivered and paid, and the penalties.
   guides/kpi_family_equity | Equity | How the benefits are divided between the members.
   guides/kpi_family_robustness | Robustness | How many faults of each kind were applied.

.. rubric:: Audits and checks

An audit family answers the same question as the family it is named after, and
it also counts every case: how many cars left, how many could be served at all,
how many could not be judged. Use the audit rows when you compare controllers.

.. citylearn-cards::
   :columns: 3

   guides/kpi_family_ev_departure_audit | EV departure audit | Every departure, by whether the car could be served.
   guides/kpi_family_deferrable_appliance_audit | Flexible-appliance audit | Every cycle, from the metered energy.
   guides/kpi_family_thermal_service_audit | Thermal-service audit | Discomfort and unserved heat, over the occupied time of all members.
   guides/kpi_family_equity_audit | Equity audit | The division of benefits, with the members that were counted.
   guides/kpi_family_demand_response_audit | Demand-response audit | Every request, by its purpose and by whether its reference was valid.
   guides/kpi_family_topology | Dynamic topology | A row for the members that never joined.

Which KPI to use
****************

Some quantities have more than one row. Use these for comparisons:

* **Discomfort:** ``district_thermal_service_audit_discomfort_ratio``, which pools
  occupied steps over the members. ``district_comfort_resilience_*`` rows are
  plain means of the building values.
* **Benefit inequality:** ``district_equity_audit_positive_benefit_gini_ratio``.
  It has the same value as ``district_equity_distribution_gini_benefit_ratio``, but its name
  states that negative benefits are clipped, and its coverage counts are reported
  with it.
* **Local share of demand:** ``district_solar_self_consumption_community_market_import_share_ratio``.
  ``district_solar_self_consumption_community_market_local_share_of_demand_ratio``
  has the same formula and is kept as an alias; at building level,
  ``local_share_of_demand`` is the only demand-share row.
* **EV and flexible-appliance service:** the audit rows count every departure or
  cycle and classify its feasibility; the :doc:`guides/kpis_reference` explains
  when to read the service rows instead.

List the KPIs of your run
*************************

After an episode ends:

.. code-block:: python

   kpis = env.evaluate_v2()
   print(kpis[["cost_function", "value", "unit", "description"]].to_string(index=False))
   kpis.to_csv("kpis.csv", index=False)

The column ``cost_function`` holds the name of the KPI. ``level`` is
``building`` or ``district``, and ``name`` is the building, or ``District`` for
the community. A KPI that has no meaning in a run, such as a service ratio when
no car left, is empty (NaN), not 0 or 1.

``env.scorecard()`` returns the short selection instead of the whole table.

Reference pages
***************

* :doc:`guides/kpis_reference`: the formulas of every family on one page, with the rules that all the families share.
* :doc:`guides/KPI_V2_TREE`: every KPI name on one page, to search.

Next
****

:doc:`guides/scorecard`, the table that sums up a run.

.. toctree::
   :hidden:
   :maxdepth: 1

   guides/scorecard
   guides/scorecard_kpi_names
