=================================
Charge electric vehicles by price
=================================

This example controls the electric vehicle (EV) chargers of a dataset with one
simple rule, and compares the result with the business-as-usual (BAU) run.
Save it as ``ev_charging.py`` and run ``python ev_charging.py``. It uses the
public dataset ``citylearn_challenge_2022_phase_all_plus_evs`` and the flat
interface, and two episodes of one week (168 one-hour time steps) run in a few
seconds.

.. literalinclude:: ../../../examples/ev_charging.py
   :language: python

It prints:

.. literalinclude:: ../../../examples/ev_charging.out
   :language: text

The rule
********

``CheapPriceEVAgent`` takes the actions of ``BusinessAsUsualAgent`` and changes
only the actions of the chargers. A connected vehicle charges only what it still
needs for the state of charge that its driver asked for:

- The missing energy is ``(required_soc_departure - soc) * battery_capacity /
  0.9``, where 0.9 leaves room for the charging losses.
- The missing energy divided by the ``max_charging_power`` of the charger gives
  the hours of charging that are left.
- The charger runs with the action ``min(hours, 1.0)`` when the electricity price
  now is no higher than each of the three forecast prices, or when
  ``hours >= departure_time - 1``, so that the vehicle is ready in time.
  Otherwise it stays idle (action ``0.0``).

The agent reads the price from ``electricity_pricing`` and
``electricity_pricing_predicted_1`` to ``_3``. In this dataset, those three
forecasts are the prices 6, 12 and 24 hours ahead, not the next three hours.
The agent reads the state of each charger from
``electric_vehicle_charger_<charger>_connected_state``, and the vehicle from the
``connected_electric_vehicle_at_charger_<charger>_`` observations:
``departure_time``, ``required_soc_departure``, ``soc`` and ``battery_capacity``.

Both runs use ``ev_charge_target="requested"``, so business as usual also stops
at the state of charge that the driver asked for. By default it charges every
vehicle to 100%, and a rule that charges less would look better only for that.

Read the result
***************

The script prints one row for each KPI and one column for each run:

- ``district_ev_total_charge_kwh``: the energy drawn by the chargers, in kWh,
  including charger losses. It is not the energy delivered to the vehicles.
- ``district_ev_departure_audit_min_acceptable_service_feasible_ratio``: the
  share of departures at which the vehicle reached its minimum acceptable state
  of charge (the required state of charge minus the service tolerance). It
  counts only the departures where charging at full power could reach it.
- ``district_cost_total_control_eur``: the electricity cost of the community, in euros.

In this week, every vehicle leaves with its minimum acceptable state of charge
in both runs, and the community pays about 13 euros (2.4%) less with the rule.
The chargers draw about 4% less energy, and the average price that they pay for
each kWh is about 4% lower.

The result depends on the period. In the second week of the dataset the average
price is almost the same in both runs, and in the first two days alone the
community saves about 11%. Run a longer period before you draw a conclusion
about a rule.

Next, read :doc:`../guides/mobility_modes` for how vehicles arrive and leave,
:doc:`custom_controller` to write a controller from scratch, and
:doc:`../guides/kpis_reference` for every EV KPI. For how electric vehicles and
chargers work in CityLearn, read :doc:`../guides/feature_electric_vehicles`.
