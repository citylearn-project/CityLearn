============
Observations
============

An observation is what a controller can read at a time step: the hour, the
weather and its forecast, the price, the load of each building, the state of
charge of each battery, whether a car is connected and when it leaves. Some
values come from the data files; others come from the state of the equipment,
which depends on the actions of the steps before.

How it works
************

A controller can receive the observations in one of two forms.

**Tables.** One table for each kind of thing, and one row for each building,
charger, car, battery, PV system or appliance. This is the *entity* interface,
which the examples of these pages use. It suits a community whose equipment
differs from building to building.

**Vectors.** One list of numbers for each building, or one for the whole
community, always in the same order.
This is the *flat* interface, which standard reinforcement learning libraries
expect. It is the default.

The option ``interface`` of the schema or of ``CityLearnEnv`` chooses
between ``"entity"`` and ``"flat"``. A few features work with one of them only:
demand response and members that join or leave need the entity interface. :doc:`../guides/interfaces_flat_entity` compares
the two.

In code
*******

``reset()`` starts the episode and returns the first observations:

.. literalinclude:: ../../../examples/core_concepts.py
   :language: python
   :start-after: # [observations]
   :end-before: # [/observations]

It prints the size of each table of the Get started dataset, in rows and
values:

.. literalinclude:: ../../../examples/core_concepts.out
   :language: text
   :start-at: Observation table district
   :end-at: Observation table deferrable_appliance

The ``building`` table has 17 rows, one for each building, and the
``district`` table holds what is the same for every member, such as the hour,
the weather and the price. ``env.entity_specs["tables"]`` gives the name
of each value and the identifier of each row.

In the schema
*************

The section ``observations`` turns each value on or off, and
``observation_bundles`` adds groups of values for the features that need them,
such as the room left under an electrical limit. A value that is off is not
sent to the controller.

What it is not
**************

* **Not the future, except through forecasts.** The forecasts are columns of
  the dataset, or estimates that CityLearn makes from simple rules, such as the
  load of the same hour the day before. Some see the real future: if the
  dataset has perfect forecasts, or the computed price forecast keeps its
  default, the controller sees the real future price.
* **Not always true.** With faults turned on, a value can be missing, noisy or
  late; see :doc:`../guides/feature_faults`.
* **Not everything CityLearn knows.** The KPIs are computed from the full
  record of the simulation, not from what the controller observed.

All the options
***************

* :doc:`../guides/observations_reference`: every observation, with its unit.
* :doc:`entity_v1_contract`: the exact form of the tables, the links between
  them and when each value is measured.

Next
****

:doc:`actions`
