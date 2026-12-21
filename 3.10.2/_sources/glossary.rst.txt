========
Glossary
========

The terms below have one meaning throughout the documentation. Where the code
uses a word in more than one sense, the entry says which sense each name
carries.

.. glossary::
   :sorted:

   Agent
   Controller
      The policy that chooses actions at each control step. CityLearn ships rule-based
      controllers (:term:`Business as usual` and the other :term:`reference controllers <Reference controller>`) and
      reinforcement-learning agents; :doc:`usage/custom_controller` shows how to write your own.

   Business as usual
   BAU
      The operational reference controller, :py:class:`citylearn.agents.baseline.BusinessAsUsualAgent`.
      It charges connected EVs at full power until 100% SOC by default, starts flexible appliances as
      soon as they are ready and uses stationary batteries for PV self-consumption. On datasets with HVAC
      actions it runs the HVAC so that it delivers the dataset's heating and cooling demand. ``evaluate_v2()``
      runs it on the same scenario and window and reports it in the ``*_business_as_usual_*`` KPIs.
      See :doc:`guides/baselines`.

   Baseline
      A reference run that a controller is compared with. :doc:`overview/baselines` lists them,
      from the run without storage to the rule-based :term:`reference controllers <Reference controller>`. In KPI names,
      ``baseline`` means one of them, always the same: the run without storage. It keeps the buildings
      and their PV but has no batteries or thermal storage (and no partial-load control for buildings
      with a learned temperature model), and it is computed from the simulator's own series. Its EVs
      charge on arrival until full, as the :term:`Business as usual` controller charges them, whatever
      the controller did. The ``baseline_condition`` of ``evaluate_v2()`` selects it. The KPIs of the
      :term:`Business as usual` controller carry ``business_as_usual`` instead. Two older agent classes
      have new names, and CityLearn 3.8.1 removed the old ones: ``BaselineAgent`` is now
      :py:class:`citylearn.agents.base.NoControlAgent`, which disables every active action, and
      ``ZeroActionBaselineAgent`` is now :py:class:`citylearn.agents.baseline.ZeroActionAgent`, which
      requests zero for every action. In :term:`Demand response`, the baseline of a request is its
      reference power before the event.

   Reference controller
      A controller whose run is a comparison point for a new controller. The KPIs compare every run
      with the :term:`Business as usual` controller. The rule-based controllers ``RBCBasicPolicy``,
      ``RBCSmartPolicy``, ``RBCCommunityPolicy`` and ``RBCMarketPolicy`` in
      :py:mod:`citylearn.agents.baseline` are stronger references, which you run yourself.
      :doc:`overview/baselines` places them among the other references, and :doc:`guides/baselines`
      describes each one.

   Community market
      The optional local electricity exchange configured under ``schema['community_market']``. With
      ``type='settlement'`` (:py:class:`~citylearn.market.SettlementMechanism`), realized member exports
      and imports are matched ex post without bids. With ``type='uniform_double_auction'``
      (:py:class:`~citylearn.market.UniformDoubleAuction`) or a custom
      :py:class:`~citylearn.market.MarketMechanism` subclass, controllers submit step-ahead buy and sell
      bids cleared inside ``env.step()``. See :doc:`guides/feature_energy_sharing` and
      :doc:`guides/community_market_modes`.

   Dataset
      A folder with a ``schema.json`` and the data files it names: building loads, weather, prices,
      carbon intensity, EV schedules and events. Public datasets are resolved by name and downloaded
      on first use; the :doc:`guides/dataset_catalogue` lists them.

   Schema
      The JSON file that describes a :term:`Dataset`: its buildings and assets, observations, actions,
      reward, time window and enabled services. Constructor arguments of ``CityLearnEnv`` override the
      matching schema keys. See :doc:`guides/schema_reference`.

   Scenario
      One configuration of a :term:`Dataset`: the schema plus the constructor arguments, such as the
      time window, services, physics version and random seed. Results are comparable only between runs
      of the same scenario.

   Community
   District
      The set of buildings simulated together, which share a grid connection and, when enabled, a
      local market. District KPIs (``level == 'district'``) describe the community as a whole.

   Member
      A building of the :term:`Community`. With dynamic topology, members can join and leave during
      an episode.

   Portfolio
      Several communities run in step by ``MultiCommunityEnv``; portfolio KPIs aggregate them. See
      :doc:`guides/multi_community_reference`.

   Time step
      One row of the dataset, and one simulated interval of ``seconds_per_time_step`` seconds. Energy
      series are in kWh per time step: at a 15-minute step, 1 kW for one step is 0.25 kWh.

   Episode
      The run from ``reset()`` until the environment terminates. An episode of N time steps (states)
      executes N - 1 control steps, because its last state is only the observation after the last
      action: the 24 hourly states of a day give 23 transitions. ``episode_time_steps=25`` gives
      24 control steps, one for each hour of a day.

   Episode split
      How a long time window is divided into episodes: consecutive episodes (the default), rolling
      episodes that start at every time step, random episodes, or an explicit list of
      ``(start, end)`` windows. Consecutive episodes share their boundary row, so every interval is
      simulated once.

   KPI
   Key performance indicator
      A number that describes a completed simulation, such as cost, imported energy or EV service.
      ``evaluate_v2()`` returns one row per KPI and scope; the KPI name (``cost_function`` column)
      reads ``level_family_subfamily_metric_variant_unit``. See :doc:`kpis`.

   Scorecard
      The default selection of KPIs for comparing controllers, returned by ``env.scorecard()``. See
      :doc:`guides/scorecard`.

   Evaluation condition
      Which series of a building ``evaluate_v2()`` reads: with or without storage, partial load and
      PV. The defaults evaluate the simulated run as the control and the :term:`Baseline` as the
      reference.

   Entity interface
   Flat interface
      The two forms in which a controller receives observations and sends actions. The entity interface
      exchanges tables of buildings, chargers, EVs and other devices with their relations; the flat
      interface exchanges one vector per agent. See :doc:`guides/interfaces_flat_entity`.

   Observation bundle
      A group of entity-interface columns that the schema key ``observation_bundles`` turns on together,
      such as ``entity_core_electrical``. ``entity_base`` is always on. See :doc:`guides/schema_reference`.

   State of charge
   SOC
      The energy in a battery, a thermal storage tank or an EV as a fraction of its nominal capacity, from
      0 to 1.

   Dynamic topology
      ``topology_mode='dynamic'``: members and assets join or leave the community during the
      episode, following the schema's ``topology_events``. Requires the :term:`Entity interface`.

   Electrical service
      The total and per-phase import and export limits of a building's grid connection, set under
      ``electrical_service``, and the KPIs that measure violations of them. The limits of the community's
      shared feeder, the line that connects the community to the grid, are set under
      ``district_electrical_service``.

   Demand response
      Requests from a grid operator to change the community's power during an activation window, with
      a direction, a target power, a payment and a shortfall penalty. Delivery is measured against the
      mean power before the event. See :doc:`guides/feature_demand_response`.

   Deferrable appliance
   Flexible appliance
      A flexible load, such as a washing machine, whose cycle must run once between its earliest start
      and its deadline. The controller chooses when it starts. See
      :doc:`guides/feature_flexible_appliances`.

   EV departure service
      Whether an EV leaves with at least its minimum acceptable charge. Target accuracy, a separate KPI,
      measures how close the departure SOC is to the requested SOC in both directions.

   Physics version
      The version of the device and building physics a run uses. Only ``2``, the default, is accepted:
      version 1, the physics of CityLearn 3.6.0, was removed in CityLearn 3.8.1. See
      :doc:`guides/schema_reference`.

   Reward
      The number that the environment returns after each control step to tell a learning controller
      how well it did. The schema names the reward function under ``reward_function``. The reward
      does not change the KPIs, which are computed from the simulated series. See
      :doc:`overview/reward_function` and :doc:`rewards_reference`.

   Energy sharing
      The :term:`Community market` with ``type='settlement'``: after each time step, the solar surplus
      of some members goes to the members that need energy at the same moment, before any of it goes
      to the grid. Nobody bids. See :doc:`guides/feature_energy_sharing`.

   Peer-to-peer market
      The :term:`Community market` with ``type='uniform_double_auction'``: at each time step every
      building bids to buy or sell energy for the next time step, and an auction sets one local price.
      See :doc:`guides/community_market_modes` and :doc:`usage/p2p_market`.

   Extra
      An optional group of dependencies, installed with ``pip install "citylearn[<extra>]"``, such as
      ``rl`` for the learning agents or ``parquet`` for Parquet files. See :doc:`installation`.
