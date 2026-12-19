=========
CityLearn
=========

CityLearn is an open-source Gymnasium environment for building energy coordination,
demand response and reinforcement learning :cite:p:`https://doi.org/10.48550/arxiv.2012.10504, 10.1145/3360322.3360998, doi:10.1080/19401493.2024.2418813`.
It provides a common environment in which controllers can be tested using the
same scenarios, interfaces and performance indicators.

It began with multi-agent reinforcement learning and now serves every kind of
controller, from simple rules to model predictive control and learning agents,
at every scale: one device, one building, a community or several communities.

.. raw:: html

   <div class="citylearn-doors">
     <a class="citylearn-door citylearn-door-primary" href="installation.html">
       <strong>Get started</strong>
       <span>New here? Install CityLearn and run a first simulation in a few minutes.</span>
     </a>
     <a class="citylearn-door" href="guides/features.html">
       <strong>See the features</strong>
       <span>What a community can contain and what you can turn on.</span>
     </a>
     <a class="citylearn-door" href="overview/index.html">
       <strong>How it works</strong>
       <span>Each part explained: the schema, the observations, the actions and the KPIs.</span>
     </a>
   </div>

.. figure:: ../../assets/images/citylearn-v3-overview.png
   :width: 680px
   :class: citylearn-overview
   :alt: Configurable CityLearn communities with controllers, buildings, PV, storage, EVs, electrical limits, demand response and KPIs.
   :align: center
   :target: _images/citylearn-v3-overview.png

   Community configurations and services in CityLearn v3. Individual scenarios
   can use different time resolutions; synchronized multi-community runs use
   a common timestep.

CityLearn v3 extends the original environment to configurable renewable energy
communities: buildings, PV, batteries, EVs and flexible loads can be studied with
service deadlines, electrical limits, local settlement and peer-to-peer markets,
changing members and assets, and data or equipment failures. It incorporates the
extensions developed by the Soft-CPS Research Group alongside the project's
building and thermal models.

Get started
***********

.. figure:: ../../assets/images/citylearn-three-steps.svg
   :width: 100%
   :alt: CityLearn in three steps: describe a community, let your controller act at every time step, and compare the results with a reference controller.
   :align: center

Follow these pages in order.

.. raw:: html

   <div class="citylearn-steps">
     <a class="citylearn-step" href="installation.html"><strong><b>1</b>Install</strong><span>One command, in a virtual environment.</span></a>
     <a class="citylearn-step" href="quickstart.html"><strong><b>2</b>Your first simulation</strong><span>One day of a public community, and its results.</span></a>
     <a class="citylearn-step" href="usage/custom_controller.html"><strong><b>3</b>Write your own controller</strong><span>Replace the reference controller with yours.</span></a>
     <a class="citylearn-step" href="kpis.html"><strong><b>4</b>Read the results</strong><span>The KPIs and the scorecard, next to the reference.</span></a>
   </div>

What you can turn on
********************

A simple community needs none of these features. Each one is a switch in the
schema, the file that describes the community.

.. raw:: html

   <div class="citylearn-features">
     <a href="guides/feature_energy_sharing.html">Energy sharing</a>
     <a href="guides/community_market_modes.html">Peer-to-peer market</a>
     <a href="guides/features.html#electrical-service-and-phase-limits">Electrical limits</a>
     <a href="guides/features.html#demand-response-requests">Demand response</a>
     <a href="guides/mobility_modes.html">Electric vehicles</a>
     <a href="guides/features.html#data-and-equipment-failures">Faults</a>
     <a href="guides/features.html#changing-members-and-assets">Changing members</a>
     <a href="guides/multi_community_reference.html">Several communities</a>
   </div>

:doc:`guides/features` describes every one of them.

The project
***********

CityLearn is an `LF Energy <https://lfenergy.org/projects/citylearn/>`_ project,
open source under the MIT license and developed in the open by its community.
To take part, see :doc:`contributing`.

.. panels::
   :column: col-lg-12 p-2

   This output is listed in the `Digital Public Goods Alliance Registry <https://digitalpublicgoods.net/registry/>`_ and contributes to the following UN `Sustainable Development Goals (SDGs) <https://sdgs.un.org/goals>`_:

   .. image:: ../../assets/images/un_sdg_7.png
      :alt: United Nations Sustainable Development Goal 7: Affordable and Clean Energy
      :scale: 8 %
      :target: https://sdgs.un.org/goals/goal7

   .. image:: ../../assets/images/un_sdg_11.png
      :alt: United Nations Sustainable Development Goal 11: Sustainable Cities and Communities
      :scale: 8 %
      :target: https://sdgs.un.org/goals/goal11
      
   .. image:: ../../assets/images/un_sdg_13.png
      :alt: United Nations Sustainable Development Goal 13: Climate Action
      :scale: 8 %
      :target: https://sdgs.un.org/goals/goal13

Applications
************

CityLearn has been utilized in the following projects and publications:
see :doc:`publications` for studies grouped by application, and :doc:`references`
for the bibliography.

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Get started

   installation
   quickstart
   getting_help

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: How CityLearn works

   overview/index
   guides/interfaces_flat_entity
   guides/baselines
   kpis
   glossary

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Features

   guides/features
   guides/feature_energy_sharing
   guides/community_market_modes
   guides/mobility_modes

.. toctree::
   :hidden:
   :maxdepth: 2
   :caption: How-to guides

   guides/running_simulations
   usage/index
   ui

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Reference

   guides/schema_reference
   guides/schema_full_reference
   guides/observations_reference
   guides/actions_reference
   guides/dataset_catalogue
   guides/dataset_reference
   guides/portugal_rec_datasets
   guides/data_unit_contract
   guides/multi_community_reference
   guides/robustness_reference
   cli
   python_api

.. toctree::
   :hidden:
   :maxdepth: 1
   :caption: Project

   contributing
   guides/developer_guide
   guides/architecture
   guides/validation
   publications
   references
   Release notes <guides/releases>
   citylearn_challenge/index

.. _cite-citylearn:

Cite CityLearn
**************

The following publications describe CityLearn v2 and v3. Cite the work relevant
to the version and features used in your study.

CityLearn v2
------------

The article first appeared online in 2024 and is included in the 2025 journal
issue. Use the final journal reference below.

.. literalinclude:: references.bib
   :language: bibtex
   :start-at: @article{doi:10.1080/19401493.2024.2418813,
   :end-before: @inproceedings{10.1145/3360322.3360998,

CityLearn v3
------------

The v3 paper is available as an
`arXiv preprint <https://arxiv.org/abs/2609.21570>`_
:cite:p:`fonseca2026citylearnv3`.

.. literalinclude:: references.bib
   :language: bibtex
   :start-at: @misc{fonseca2026citylearnv3,
   :end-before: @misc{https://doi.org/10.48550/arxiv.2012.10504,


Indices and tables
******************

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
