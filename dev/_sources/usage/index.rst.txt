======================
Examples and tutorials
======================

Complete examples that run as they are: open one, run it, then change the part
that matters to your study. They are in the ``examples`` folder of the
repository, and the automatic checks of the project run each of them, except
the part that needs EnergyPlus, so they work with the current version. The
last entry is a longer tutorial published elsewhere.

If you have not run a simulation yet, begin with :doc:`../get_started`. The
last column names what to install besides CityLearn; :doc:`../installation`
explains how.

.. list-table::
   :header-rows: 1
   :widths: 28 52 20

   * - Example
     - What it shows
     - Needs
   * - :doc:`load_environment`
     - The three ways to create a community: by the name of a public dataset,
       from a schema file and from a schema in memory.
     - Nothing more
   * - :doc:`read_kpis`
     - Six rows of the KPI table and the scorecard of one run: what a ratio
       means and when a number is good.
     - Nothing more
   * - :doc:`custom_controller`
     - A controller of your own, written from a simple rule. Part of the Get
       started guide.
     - Nothing more
   * - :doc:`agents`
     - The controllers that come with CityLearn, from no control to
       multi-agent reinforcement learning, how to use other libraries and how
       to build a new dataset.
     - The ``rl`` extra; Stable Baselines3 for one section; EnergyPlus and
       the ``end_use_load_profiles`` extra for the last one
   * - :doc:`p2p_market`
     - The peer-to-peer market: run the built-in auction and write your own
       clearing rule.
     - Nothing more
   * - :doc:`ev_charging`
     - Charge electric vehicles when electricity is cheap, and compare their
       KPIs with business as usual.
     - Nothing more
   * - :doc:`../guides/mobility_modes`
     - Take the trips of electric vehicles from the traffic simulator SUMO
       (Simulation of Urban MObility): recorded once, or live beside CityLearn.
     - SUMO; the ``sumo`` and ``parquet`` extras
   * - :doc:`changing_members`
     - Add a building to a community partway through an episode and watch the
       observation tables change.
     - Nothing more
   * - :doc:`rl_training`
     - Train a reinforcement learning controller with Stable Baselines3, test
       it on days it has not seen and compare it with business as usual.
     - The ``rl`` extra and Stable Baselines3
   * - :doc:`rllib_training`
     - Train controllers with Ray RLlib, one for the whole community or one
       for each building.
     - The ``rl`` extra and ``ray[rllib]``
   * - :doc:`cli`
     - The ``citylearn`` command and its help.
     - Nothing more
   * - :doc:`tutorials`
     - A longer tutorial on the ideas behind building control and
       reinforcement learning.
     - Its own instructions

.. toctree::
   :hidden:
   :maxdepth: 1

   load_environment
   read_kpis
   agents
   p2p_market
   ev_charging
   changing_members
   rl_training
   rllib_training
   cli
   tutorials
