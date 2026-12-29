=========
CityLearn
=========

.. include:: _status_badges.inc

CityLearn is an open-source Gymnasium environment for energy coordination and
demand response in buildings and energy communities, with PV, batteries, electric
vehicles, thermostats, and flexible loads :cite:p:`https://doi.org/10.48550/arxiv.2012.10504, 10.1145/3360322.3360998, doi:10.1080/19401493.2024.2418813`.
Compare controllers, from simple rules to reinforcement learning, on the same
scenarios and KPIs.

It began with multi-agent reinforcement learning and now serves every kind of
controller, model predictive control included, at every scale: one device, one
building, a community or several communities.

.. code-block:: console

   python -m pip install citylearn

New here?
*********

.. citylearn-cards::
   :columns: 1

   get_started | Get started | Install CityLearn and run a first simulation. | start
   how_it_works | How CityLearn works | The schema, the observations, the actions and the KPIs. | controller
   features | What you can simulate | The equipment, the markets, the limits and the failures that a community can have. | features
   datasets | Datasets and benchmarks | The public communities to compare controllers on, and how to build your own. | datasets

What you can study
******************

A CityLearn community is configurable: buildings, PV, batteries, EVs and
flexible loads can be studied with service deadlines, electrical limits, energy
sharing and peer-to-peer markets, changing members and assets, and data or
equipment failures.

You study it with a control algorithm of your choice: fixed rules, an
optimisation such as model predictive control, or reinforcement learning, with
one controller for each building or one for the whole community. Every algorithm
runs on the same scenarios and is measured with the same KPIs, so the results
can be compared.

.. figure:: ../../assets/images/citylearn-v3-overview.png
   :width: 100%
   :class: citylearn-overview
   :alt: One or more renewable energy communities, each with buildings, heat pumps, PV, batteries, electric vehicles and flexible loads, their controllers, the local market and the connection to the grid.
   :align: center
   :target: _images/citylearn-v3-overview.png

   What a CityLearn study can contain: the communities, the equipment of their
   members, the controllers, the local market and the grid.

Community and sustainability
****************************

CityLearn is an `LF Energy <https://lfenergy.org/projects/citylearn/>`_ Sandbox project,
developed in the open by its community. The code is distributed under the
`MIT license <https://github.com/citylearn-project/CityLearn/blob/master/LICENSE>`_
and the documentation under
`Creative Commons Attribution 4.0 International (CC BY 4.0) <https://creativecommons.org/licenses/by/4.0/>`_.
To ask a question or report a problem, see :doc:`getting_help`. To take part,
see :doc:`contributing`. :doc:`project` explains how the project is run, and
the studies that use CityLearn are listed in :doc:`publications`.

.. panels::
   :column: col-lg-12 p-2

   CityLearn is listed in the `Digital Public Goods Alliance Registry <https://www.digitalpublicgoods.net/r/citylearn>`_ and contributes to the following UN `Sustainable Development Goals (SDGs) <https://sdgs.un.org/goals>`_:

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

.. toctree::
   :hidden:
   :maxdepth: 2

   Home <self>
   get_started
   how_it_works
   features
   datasets
   how_to
   reference
   contribute
   project

.. _cite-citylearn:

Cite CityLearn
**************

Cite the paper that describes the current version
:cite:p:`fonseca2026citylearnv3`.

.. literalinclude:: references.bib
   :language: bibtex
   :start-at: @misc{fonseca2026citylearnv3,
   :end-before: @misc{https://doi.org/10.48550/arxiv.2012.10504,

For the papers of earlier versions, see the full :doc:`citing` page.
