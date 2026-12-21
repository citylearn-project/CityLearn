=========================
Write your own controller
=========================

On the previous pages you ran two controllers that come with CityLearn. On this
page you write your own, in about twenty lines, and you measure it against the
same reference.

The rule
********

The reference controller charges each EV at full power as soon as it is plugged
in. Most cars stay plugged in for many hours, so there is no need to hurry.
Your controller will charge each car only as fast as it needs to be ready when
it leaves.

To keep the example short, the rest stays simple: a flexible appliance starts
as soon as it may, and the batteries are not used.

The complete example
********************

Save the following code as ``custom_controller.py`` and run
``python custom_controller.py``:

.. literalinclude:: ../../../examples/custom_controller.py
   :language: python

It prints:

.. literalinclude:: ../../../examples/custom_controller.out
   :language: text

The day costs 90.40 euros with your rule and 127.66 euros with the reference:
37.25 euros less, about 29%. The EV row is 1.0, so every EV still left with
at least its minimum charge. The controller of the previous page,
``RBCBasicPolicy``, cost 90.93 euros on the same day.

As on the previous page, one day flatters a controller that charges later. Use
a longer window before you draw a conclusion.

How the controller reads the observations
*****************************************

A controller is a class with a ``predict`` method. It receives the observations
and returns the actions, once for each time step.

The observations are a set of tables, one for each kind of thing in the
community: ``observations["tables"]["charger"]`` has one row for each charger
and one column for each value that describes it. The tables of this community
are:

.. list-table::
   :header-rows: 1

   * - Table
     - One row for each
     - Examples of columns
   * - ``district``
     - community
     - ``hour``, ``electricity_pricing``, ``carbon_intensity``
   * - ``building``
     - building
     - ``load_power_kw``, ``pv_power_kw``, ``pv_surplus_power_kw``
   * - ``storage``
     - battery
     - ``soc``, ``capacity_kwh``
   * - ``pv``
     - PV system
     - ``generation_power_kw``, ``installed_power_kw``
   * - ``charger``
     - EV charger
     - ``connected_state``, ``required_average_power_kw``
   * - ``ev``
     - electric vehicle
     - ``soc``, ``battery_capacity_kwh``
   * - ``deferrable_appliance``
     - flexible appliance
     - ``can_start``, ``hours_until_deadline``

A table is an array of numbers. The names are in ``env.entity_specs["tables"]``:
``ids`` names the rows and ``features`` names the columns. The ``rows`` method
of the example joins the two, so that the rule reads
``charger["connected_state"]`` instead of a position in an array.

The rule uses three columns of the ``charger`` table:

* ``connected_state`` is 1 when a car is plugged in.
* ``required_average_power_kw`` is the constant power that takes the car to the
  charge it asked for by the time it leaves.
* ``max_charging_power_kw`` is the most the charger can deliver.

The :doc:`../guides/observations_reference` describes every column.

How it sends the actions
************************

The actions are a dictionary under the key ``"map"``. Each entry names one
device and gives it a value:

.. code-block:: python

   {"map": {"charger:Building_1/charger_1_1": {"electric_vehicle_storage": 0.3}}}

The name is the kind of device, a colon and the name of the row. This community
has three kinds of device to control:

.. list-table::
   :header-rows: 1

   * - Kind
     - Action
     - Value
   * - ``building``
     - ``electrical_storage``
     - From -1 to 1. Positive charges the battery and negative discharges it.
   * - ``charger``
     - ``electric_vehicle_storage``
     - The share of the maximum power of the charger, from 0 to 1. A negative
       value discharges the car, where the charger allows it.
   * - ``deferrable_appliance``
     - ``start``
     - 1 starts the appliance.

``env.entity_specs["actions"]`` lists the devices and the actions of any
community. A device that receives no action stays idle for that time step,
which is why the batteries do nothing in this example. CityLearn keeps every
value inside its range.

The :doc:`../guides/actions_reference` describes every action.

Change the rule
***************

The example is a starting point. Two changes to try:

* **Use the batteries.** The ``building`` table says when a building has more
  solar power than it uses (``pv_surplus_power_kw``). Charge the battery then,
  and discharge it in the evening.
* **Follow the price.** The ``district`` table has the current price
  (``electricity_pricing``) and its forecasts. Charge the cars faster when
  energy is cheap.

After each change, run the script again and read the cost together with the EV
row, as :doc:`../read_results` explains.

Add a reward for a learning controller
**************************************

A controller with fixed rules, like the one above, does not need a reward. A
learning controller does: the *reward* is a number that the environment returns
after each step, and the controller uses it to improve. The KPIs at the end of
the episode do not depend on the reward.

A reward is a class with a ``calculate`` method. It receives the observations
of each building and returns one number for each building, or their sum when a
single controller operates the whole community (``central_agent=True``):

.. literalinclude:: ../../../examples/custom_reward.py
   :language: python

It prints:

.. literalinclude:: ../../../examples/custom_reward.out
   :language: text

``GridImportReward`` returns a penalty for the energy that each building
imports from the grid. Its ``required_observation_names`` tells CityLearn which
observations the reward needs, so that it receives only those. CityLearn also
prints a note that the settings of the reward of the dataset do not apply to
yours, which is expected.

There are two ways to use a reward:

* Pass the class to ``CityLearnEnv``, as the example does.
* Name it in the schema, under ``reward_function.type``, with the path of the
  class. Python must be able to import that path where the simulation runs.

To train a learning controller, see the notebooks in :doc:`index`.

Next step
*********

You installed CityLearn, ran a community, read its results and wrote a
controller. If a step did not work, :doc:`../getting_help`, the last page of
this guide, says where to look and how to ask. Otherwise continue with
:doc:`../how_it_works` for the ideas behind the simulation. Later, :doc:`../features` shows what a
community can contain, and :doc:`../datasets` lists the public communities and
explains how to build your own.
