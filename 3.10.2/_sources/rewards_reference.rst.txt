=================
Rewards reference
=================

The settings of every reward that comes with CityLearn, and the less common
ways to use them. :doc:`overview/reward_function` explains what a reward is and
when to use each one. The formulas are in the documentation of
:py:mod:`citylearn.reward_function`.

The rewards and their settings
******************************

The settings go in ``attributes`` of the ``reward_function`` section of the
schema, or as keyword arguments when the reward is created. A setting that the
reward does not know raises a ``TypeError``, so a misspelt name is not ignored.

.. list-table::
   :header-rows: 1
   :widths: 34 66

   * - Reward
     - Settings, with their defaults
   * - ``RewardFunction``
     - ``exponent`` (1.0): the power of the energy bought from the grid.
   * - ``CostReward``
     - ``scale`` (1.0): a positive factor on the cost;
       ``charging_constraint_penalty_coefficient`` (1.0): the penalty per kWh
       of ``charging_constraint_violation_kwh``.
   * - ``ComfortReward``
     - ``band`` (from the building file, else 2.0 C), ``lower_exponent`` (2.0),
       ``higher_exponent`` (2.0), ``version`` (2).
   * - ``SolarPenaltyReward``
     - None.
   * - ``SolarPenaltyAndComfortReward``
     - The settings of ``ComfortReward``, and ``coefficients`` ((1.0, 1.0)):
       the weights of the solar-penalty part and the comfort part, in that
       order.
   * - ``MARL``
     - None.
   * - ``IndependentSACReward``
     - None.
   * - ``Electric_Vehicles_Reward_Function``
     - ``weights`` (``no_car_charging`` -5, ``battery_limits`` -2,
       ``soc_impossible`` -10, ``soc_under`` -5, ``close_soc`` 10,
       ``self_ev_consumption`` 5, ``extra_self_production`` 5),
       ``charging_constraint_penalty_coefficient`` (1.0), ``version`` (2).
   * - ``OutageUnservedEnergyReward``
     - ``coefficient`` (1.0) and ``base_reward`` (``RewardFunction``). Any
       other setting goes to the base reward. See below.

A reward of your own
********************

Subclass ``RewardFunction`` and implement ``calculate(observations)``.
Return one reward per building for decentralized control, or one aggregate
reward for centralized control. The inherited ``central_agent`` property
exposes the environment setting.

The existing emissions-based example is:

.. literalinclude:: ../../examples/custom_reward_function.py
   :language: python
   :start-at: from typing

A reward can declare the observations it needs, so that it receives only
those: as a class attribute ``required_observation_names`` (or its other name,
``required_observations``), or as a method ``get_required_observation_names()``
that returns them. A reward that declares nothing receives every observation.
:doc:`usage/custom_controller` shows this in a complete simulation.

A different reward for each building
************************************

The schema's ``reward_function.type`` can map building names to reward
classes, with an optional ``default`` entry for the buildings it does not name
(without one, the first entry is the default). ``attributes`` can do the same:

.. code-block:: json

   {
     "reward_function": {
       "type": {
         "default": "citylearn.reward_function.RewardFunction",
         "Building_1": "citylearn.reward_function.SolarPenaltyReward"
       },
       "attributes": {}
     }
   }

Each building's function receives that building's observations and the
environment metadata with ``buildings`` reduced to that building, so rewards
that read building metadata, such as
:py:class:`citylearn.reward_function.SolarPenaltyReward`, use that building's
storage capacities. Functions are paired with buildings by name, also when
members join or leave under a dynamic topology. Up to CityLearn 3.6.0 every
function read the first building's metadata and the functions were paired by
position, so per-building rewards that read metadata differ from earlier runs.

Penalise unserved energy during power outages
*********************************************

When ``simulate_power_outage`` is on, a building cannot import from the grid during an outage, so its net
electricity consumption is zero and rewards built on grid imports give no signal about load left unserved.
:py:class:`citylearn.reward_function.OutageUnservedEnergyReward` wraps a base reward and subtracts a penalty for
that shortfall. It reads the ``power_outage_unserved_energy`` observation, the energy in kWh that the building
left unserved at the step (zero without an outage). That energy has the same definition as in the outage
unserved-energy KPI, ``comfort_resilience_resilience_unserved_energy_outage_normalized_ratio``
(``power_outage_normalized_unserved_energy_total`` in the legacy ``evaluate()``). The reward can be set in the
schema like any other:

.. code-block:: json

   {
     "reward_function": {
       "type": "citylearn.reward_function.OutageUnservedEnergyReward",
       "attributes": {
         "coefficient": 1.0,
         "base_reward": {"type": "citylearn.reward_function.ComfortReward"}
       }
     }
   }

``coefficient`` is the penalty per unserved kWh in the units of the base reward. ``base_reward`` can also be an
import path or, in Python, a reward object. Without it, the base reward is
:py:class:`citylearn.reward_function.RewardFunction`.

Earlier versions of the rewards
*******************************

The EV and comfort rewards follow version 2 of their definitions, the only
version. Version 1, the reward of CityLearn 3.6.0 and earlier, had the defects
listed below; it was removed in CityLearn 3.8.1, and selecting it raises a
``ValueError``. CityLearn 3.7 reproduces a run made with it. Keeping a single
definition avoids comparing policies that were trained on different rewards. The
environment metadata records the version in
``reward_evidence.effective_public_parameters`` (under ``per_building`` when each
building has its own reward), and the manifest of every export keeps the same
record under ``reward``, so the definition behind a run stays identifiable.

.. list-table::
   :header-rows: 1

   * - Reward
     - CityLearn 3.6.0 (version 1, removed)
     - Version 2
   * - :py:class:`citylearn.reward_function.Electric_Vehicles_Reward_Function`
     - The reward of CityLearn 3.6.0 and earlier. A building with chargers gets only its EV terms, and a
       building without chargers gets 0. Leaving 0.25 or more below the required departure SOC adds
       ``weights['soc_under'] ** 2`` (+25 with the default weights), so it scores better than a moderate
       deficit (-10).
     - Each building gets its MARL base reward plus its EV terms. A deficit of 0.25 or more adds
       ``min(2 * w, -(w ** 2))`` (-25 with the default weights). The EV terms are scaled by the building's
       own base reward, with or without a central agent.
   * - :py:class:`citylearn.reward_function.ComfortReward` and the comfort term of
       :py:class:`citylearn.reward_function.SolarPenaltyAndComfortReward`
     - The reward of CityLearn 3.6.0 and earlier. In cooling and heating mode, the side of the set point
       penalized within the comfort band, and the exponent above it, follow whether the heating demand exceeds
       the cooling demand at that step.
     - Follow the HVAC mode: heating when ``hvac_mode`` is 2, cooling when it is 1. In heating mode at
       21.5 C with a 20 C set point the reward is -1.5 whether the heater runs or not; version 1 gave 0
       while the heater was off.

The bundled schemas that use these rewards set ``"version": 2``.

Simulated energy flows and KPIs do not depend on the reward, so the version
changes only the learning signal.
