=================================
Charge electric vehicles by price
=================================

This example controls the electric vehicle (EV) chargers of a dataset with one
simple rule, and compares the result with the business-as-usual (BAU) run.
Save it as ``ev_charging.py`` and run ``python ev_charging.py``. It uses the
public dataset ``citylearn_challenge_2022_phase_all_plus_evs`` and the flat
interface, and two episodes of 48 one-hour time steps run in a few seconds.

.. literalinclude:: ../../../examples/ev_charging.py
   :language: python

It prints:

.. literalinclude:: ../../../examples/ev_charging.out
   :language: text

The rule
********

``CheapPriceEVAgent`` takes the actions of ``BusinessAsUsualAgent`` and changes
only the chargers, so the two runs differ in EV charging alone. A connected
vehicle charges at full power (action ``1.0``) when the electricity price now is
no higher than each of the three forecast prices, or when it leaves within
``DEPARTURE_MARGIN_STEPS`` time steps. Otherwise its charger stays idle (action
``0.0``). The agent reads the price from ``electricity_pricing`` and
``electricity_pricing_predicted_1`` to ``_3``. In this dataset, those three
forecasts are the prices 6, 12 and 24 hours ahead, not the next three hours.
The agent reads the state of each charger from
``electric_vehicle_charger_<charger>_connected_state``, and the time steps left
before departure from
``connected_electric_vehicle_at_charger_<charger>_departure_time``.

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

With ``DEPARTURE_MARGIN_STEPS = 8``, every vehicle still leaves with its
minimum acceptable state of charge, and the community pays about 16 euros less.

Most of that saving comes from charging less energy, not from a lower price.
Business as usual charges every connected vehicle at full power until it is
full (100%), which is more than a vehicle needs to leave. The rule leaves a
charger idle outside the cheap hours, so it draws about 11% less energy. The
average price that it pays for each kWh is only about 4% lower.

A smaller margin saves more, but the saving is not fair to compare. With
``DEPARTURE_MARGIN_STEPS = 2``, the chargers draw about 26% less energy at an
average price only about 7.5% lower, and some vehicles leave before they reach
their minimum acceptable state of charge.

Next, read :doc:`../guides/mobility_modes` for how vehicles arrive and leave,
:doc:`custom_controller` to write a controller from scratch, and
:doc:`../guides/kpis_reference` for every EV KPI. For how electric vehicles and
chargers work in CityLearn, read :doc:`../guides/feature_electric_vehicles`.
