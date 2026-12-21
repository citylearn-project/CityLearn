=========
Rewards
=========

A reward is a number that CityLearn gives the controller after each time step:
higher is better. A learning controller changes its behaviour to raise the sum
of its rewards. A controller that follows rules ignores it.

The reward and the KPIs are different things. The reward guides the learning,
step by step. The KPIs judge the finished episode. A study can train on one
quantity, such as the energy bought from the grid, and report several others,
such as cost, emissions and comfort.

The rewards that come with CityLearn
************************************

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Reward
     - What it rewards
   * - ``RewardFunction``
     - The base reward: minus the energy that each building buys from the grid.
   * - ``CostReward``
     - Minus the electricity bill of the time step, including the sharing or
       the market of the community.
   * - ``ComfortReward``
     - Staying close to the set point of the indoor temperature.
   * - ``SolarPenaltyReward``
     - Using the solar energy and the storage instead of the grid.
   * - ``SolarPenaltyAndComfortReward``
     - The two above, added.
   * - ``MARL``
     - Less energy from the grid, with a larger penalty when the whole
       community draws a lot, for several buildings learning together.
   * - ``IndependentSACReward``
     - Minus the energy bought from the grid, for buildings that learn
       independently with ``SAC``.
   * - ``Electric_Vehicles_Reward_Function``
     - The ``MARL`` reward plus terms for the cars: leaving with the charge
       they need.
   * - ``OutageUnservedEnergyReward``
     - Another reward minus a penalty for the energy left unserved during
       power outages.

With one controller for each building, each building gets its own reward. With
one controller for the community, the rewards of the buildings are added into
one.

In code
*******

``step()`` returns the reward of each building with the next observations:

.. literalinclude:: ../../../examples/core_concepts.py
   :language: python
   :start-after: # [reward]
   :end-before: # [/reward]

It prints:

.. literalinclude:: ../../../examples/core_concepts.out
   :language: text
   :start-at: Rewards after one time step

In the schema
*************

The section ``reward_function`` names the reward and its settings:

.. code-block:: json

   {
     "reward_function": {
       "type": "citylearn.reward_function.RewardFunction"
     }
   }

It can also be given when the simulation is created, with
``CityLearnEnv(schema, reward_function=...)``.

Write your own
**************

A reward of your own is a class that inherits ``RewardFunction`` and computes
the reward in ``calculate(observations)``. It returns one value for each
building, or one value for the community when there is a single controller.
:doc:`../usage/custom_controller` writes one step by step.

What it is not
**************

* **Not a KPI.** A higher reward does not mean a better result on every KPI.
  Read the KPIs of the finished episode.
* **Not used by rule-based controllers.** The reference controllers ignore it.
* **Not part of the physics.** Changing the reward changes what a learning
  controller learns, never the energy flows of the simulation.

All the options
***************

* :doc:`../rewards_reference`: the settings of each reward, a different reward
  for each building, the penalty for power outages and the earlier versions.
* :py:mod:`citylearn.reward_function`: the formula of each reward.

Next
****

:doc:`baselines`
