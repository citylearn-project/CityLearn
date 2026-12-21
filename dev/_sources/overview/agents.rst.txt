===========
Controllers
===========

The controller is the part that decides. At each time step it reads the
observations and returns the actions. In the code of CityLearn a controller is
called an *agent*. CityLearn simulates the community; the controller is what a
study compares.

How it works
************

**One or many.** A single controller can decide for the whole community, or
each building can have its own. The schema key ``central_agent`` chooses
between the two. With one controller for each building, whether they share
information is up to the controllers.

**The controllers that come with CityLearn** are references and examples, not
the goal of a study:

.. list-table::
   :header-rows: 1
   :widths: 36 64

   * - Controller
     - What it is for
   * - ``BusinessAsUsualAgent``
     - The realistic reference: the equipment works the way it does without a
       smart controller. :doc:`baselines` describes it.
   * - ``RBCBasicPolicy``, ``RBCSmartPolicy``, ``RBCCommunityPolicy``,
       ``RBCMarketPolicy``
     - Rules that use more and more information: the price, forecasts, the
       community and the market.
   * - ``SAC``, ``MARLISA``
     - Reinforcement learning, for one building at a time or for buildings that
       coordinate. They need the flat interface; the rule controllers above
       work with both.
   * - Your own
     - Any class with a ``predict`` method. Controllers from Stable Baselines3
       or RLlib connect through the wrappers of CityLearn.

In code
*******

A controller is created for a simulation, and its ``predict`` method returns
the actions for the observations it receives:

.. literalinclude:: ../../../examples/core_concepts.py
   :language: python
   :start-after: # [controller]
   :end-before: # [/controller]

:doc:`../usage/custom_controller` writes a controller from a rule, and
:doc:`../usage/index` has examples that train learning controllers.

What it is not
**************

* **Not part of the simulation.** The same community can be run with any
  controller, and the KPIs compare them on equal terms.
* **Not able to see the future.** A controller knows only its observations,
  forecasts included.
* **Not the one that scores itself.** The reward is chosen separately from the
  controller, and the KPIs judge the finished episode.

Next
****

:doc:`reward_function`
