==========
Python API
==========

This page lists the modules of the supported Python API and what each one is
for. A change to their documented classes, functions or arguments is announced
in the release notes, with the steps to follow in the
:doc:`migration guide <guides/migration>`.
:doc:`how_it_works` explains how the parts fit together.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Module
     - Use it for
   * - :py:mod:`citylearn`
     - Top-level exports: ``CityLearnEnv``, ``MultiCommunityEnv``,
       ``compare_exports``, ``compare_manifests``, the market classes
       ``MarketMechanism``, ``SettlementMechanism``, ``UniformDoubleAuction`` and
       ``MarketClearingResult``, and ``__version__``.
   * - :py:mod:`citylearn.citylearn`
     - ``CityLearnEnv``, the environment: ``reset``, ``step``, ``evaluate_v2``,
       ``scorecard`` and the exports. ``EvaluationCondition`` selects the series
       ``evaluate_v2`` reads. ``set_experiment_identity`` declares the controller
       recorded in the export manifest, which ``compare_exports`` needs to pair two runs.
   * - :py:mod:`citylearn.comparison`
     - ``compare_exports`` and ``compare_manifests``, to pair two exported KPI
       runs or experiment manifests and check whether their difference can be
       attributed to the controller or to local sharing.
   * - :py:mod:`citylearn.multi_community`
     - ``MultiCommunityEnv``, several communities run in step, with portfolio KPIs.
   * - :py:mod:`citylearn.market`
     - Community market mechanisms: ``MarketMechanism`` (base class for custom
       mechanisms), ``SettlementMechanism`` (ex-post sharing),
       ``UniformDoubleAuction`` (step-ahead P2P double auction),
       ``MarketClearingResult``, ``build_price_grid`` and ``clear_price_grid``.
   * - :py:mod:`citylearn.agents`
     - Controllers: ``Agent``, ``NoControlAgent``, ``BusinessAsUsualAgent``,
       ``ZeroActionAgent`` and the reference rule-based policies (``RBCBasicPolicy``, ``RBCSmartPolicy``,
       ``RBCCommunityPolicy`` and ``RBCMarketPolicy``) from
       :py:mod:`citylearn.agents.baseline`, the flat-interface rule-based
       controllers from :py:mod:`citylearn.agents.rbc`, and the
       reinforcement-learning agents in their submodules.
   * - :py:mod:`citylearn.reward_function`
     - Built-in rewards (including ``CostReward`` for settled tariff and P2P
       market costs) and the ``RewardFunction`` base class.
   * - :py:mod:`citylearn.wrappers`
     - Gymnasium wrappers: normalised and discrete spaces, Stable Baselines3 and RLlib adapters.
   * - :py:mod:`citylearn.data`
     - ``DataSet``: list, download and cache the public datasets.
   * - :py:mod:`citylearn.mobility.sumo_trace`
     - ``convert``: charger schedules with fixed trip energy from a zero-power
       SUMO run, also available as ``citylearn convert_sumo_trace``.
   * - :py:mod:`citylearn.mobility`
     - ``MobilityProvider`` and ``MobilityInterface``: a running mobility
       simulator writes the schedules of external chargers during an episode
       and reads the settled charger energy and vehicle SOC.
   * - :py:mod:`citylearn.building`, :py:mod:`citylearn.energy_model`,
       :py:mod:`citylearn.electric_vehicle`, :py:mod:`citylearn.electric_vehicle_charger`
     - The simulated buildings and devices, for reading their state and series
       during and after an episode.
   * - :py:mod:`citylearn.cost_function`
     - The legacy cost functions behind ``evaluate()``.
   * - :py:mod:`citylearn.random_streams`
     - The random stream versions selected by ``random_stream_version``.

Other modules are documented for reference but are not a stable interface:
``citylearn.utilities`` and ``citylearn.utils`` hold helpers the package uses
itself, and the remaining modules support the classes above.
``citylearn.internal`` holds the environment's private services. It is not
published here, and it can change in any release without notice.

.. toctree::
   :maxdepth: 1

   All modules <api/modules>
