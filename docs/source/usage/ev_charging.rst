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

The rule
********

``CheapPriceEVAgent`` takes the actions of ``BusinessAsUsualAgent`` and changes
only the chargers, so the two runs differ in EV charging alone. A connected
vehicle charges at full power (action ``1.0``) when the electricity price now is
no higher than each of the next three forecast prices, or when it leaves within
``DEPARTURE_MARGIN_STEPS`` time steps. Otherwise its charger stays idle (action
``0.0``). The agent reads the price from ``electricity_pricing`` and
``electricity_pricing_predicted_1`` to ``_3``, the state of each charger from
``electric_vehicle_charger_<charger>_connected_state``, and the time steps left
before departure from
``connected_electric_vehicle_at_charger_<charger>_departure_time``.

Read the result
***************

The script prints one row for each KPI and one column for each run:

- ``district_ev_total_charge_kwh``: the energy delivered to the vehicles, in kWh.
- ``district_ev_performance_departure_success_ratio``: the share of departures
  at which the vehicle reached its required state of charge.
- ``district_cost_total_control_eur``: the electricity cost of the district, in euros.

Charging only in cheap hours lowers the cost, but some vehicles leave before
the next cheap hour comes, so fewer of them reach their required state of
charge. Raise ``DEPARTURE_MARGIN_STEPS`` to trade part of the saving for more
vehicles charged on time.

Next, read :doc:`../guides/mobility_modes` for how vehicles arrive and leave,
:doc:`custom_controller` to write a controller from scratch, and
:doc:`../guides/kpis_reference` for every EV KPI.
