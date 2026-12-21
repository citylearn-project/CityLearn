============
Plan a study
============

A study runs one or more controllers on a community and compares their
results. This page lists the choices to make, in order, and the page that
explains each one. You need a first simulation behind you; if you have none,
begin with :doc:`../get_started`.

1. **Choose the community.** Start from a public dataset of the
   :doc:`../guides/dataset_catalogue`, or build your own, as
   :doc:`../overview/dataset` describes. :doc:`../overview/schema` explains the
   file that describes it.
2. **Choose the equipment and the services.** Solar panels, batteries, EVs,
   flexible appliances, heating and cooling, energy sharing or a local market,
   electrical limits, faults. :doc:`../features` has one page for each, with
   the part of the schema that turns it on.
3. **Choose the days and the time step.** Pick the rows of the data and split
   them into episodes, for example one week to train and another to evaluate;
   see `Choose the episode window
   <https://www.citylearn.net/guides/running_simulations.html#choose-the-episode-window>`__.
   :doc:`../guides/feature_time_resolution` explains what the length of a time
   step changes.
4. **Choose what the controller sees and does.** :doc:`../overview/observations`
   and :doc:`../overview/actions` describe the two sides. The entity interface
   gives them as named tables; see :doc:`../guides/interfaces_flat_entity`.
5. **Choose the controller.** A rule, an optimisation or a learning controller;
   see :doc:`../overview/agents`. A learning controller also needs a reward:
   see :doc:`../overview/reward_function`.
6. **Choose how you judge the results.** Every controller is compared with a
   reference on the same days; see :doc:`../overview/baselines`. Pick the KPIs
   that answer your question before you run; :doc:`../kpis` and
   :doc:`../guides/scorecard` help.
7. **Run, save and compare.** :doc:`../guides/running_simulations` runs the
   study from Python or from the command line, saves the results and checks
   that two runs differ only by their controller.

Next
****

:doc:`../guides/running_simulations`
