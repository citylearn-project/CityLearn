=======
Actions
=======

An action is what a controller asks a device to do during the next time step:
charge a battery, charge a car more slowly, start a washing machine. There is
one action for each device that can be controlled. A device that receives no
action stays idle.

How it works
************

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Action
     - What it asks
   * - ``electrical_storage``
     - Charge or discharge the battery of a building.
   * - ``electric_vehicle_storage``
     - Charge the car at a charger, or discharge it where the charger allows.
   * - ``deferrable_appliance``
     - Start the next cycle of a flexible appliance.
   * - ``cooling_storage``, ``heating_storage``, ``dhw_storage``
     - Charge or discharge a storage tank.
   * - ``cooling_device``, ``heating_device``, ``cooling_or_heating_device``
     - In a building with a temperature model, how much the heat pump cools
       or heats.
   * - ``escalator``
     - Choose standby, slow or normal operation.
   * - ``market_bid_quantity``, ``market_bid_price``
     - Buy or sell in the peer-to-peer market for the next time step.

Most actions are a number from -1 to 1, a share of the power of the device.
For a battery, a tank or a car, a positive value charges and a negative value
discharges. CityLearn applies
each action as far as the device can: a battery that is full cannot charge
more, and a request above an electrical limit is reduced. What was asked and
what was applied can therefore differ, and CityLearn records both.

In code
*******

The actions that a community accepts are listed in
``env.entity_specs["actions"]``:

.. literalinclude:: ../../../examples/core_concepts.py
   :language: python
   :start-after: # [actions]
   :end-before: # [/actions]

It prints:

.. literalinclude:: ../../../examples/core_concepts.out
   :language: text
   :start-at: Action table building
   :end-at: Action table deferrable_appliance

In the entity tables the flexible-appliance action is called ``start``. A
controller answers with a dictionary that names each device by its kind and
its row, for example
``{"map": {"charger:Building_1/charger_1_1": {"electric_vehicle_storage": 0.5}}}``.
:doc:`../usage/custom_controller` builds such a controller step by step.

In the schema
*************

The section ``actions`` turns each kind of action on or off for the whole
community, and ``inactive_actions`` turns one off for a single building.

What it is not
**************

* **Not a guarantee.** The action is a request; the equipment and the limits
  decide what happens.
* **Not available for everything.** The PV generation, the loads that cannot
  wait, the weather and the prices have no action. The controller works around
  them.

All the options
***************

* :doc:`../guides/actions_reference`: every action, its range and how it
  becomes power.

Next
****

:doc:`agents`
