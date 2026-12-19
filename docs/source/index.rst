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

.. code-block:: console

   python -m pip install citylearn

New here?
*********

.. citylearn-cards::
   :columns: 1

   get_started | Get started | Install CityLearn and run a first simulation. | start
   features | See the features | What a community can contain and what you can turn on. | features
   datasets | Find a dataset | The public datasets, and how to build your own. | datasets
   how_it_works | How it works | The schema, the observations, the actions and the KPIs. | controller

What you can study
******************

A CityLearn community is configurable: buildings, PV, batteries, EVs and
flexible loads can be studied with service deadlines, electrical limits, local
settlement and peer-to-peer markets, changing members and assets, and data or
equipment failures.

.. figure:: ../../assets/images/citylearn-operation.png
   :width: 640px
   :class: citylearn-overview
   :alt: Time series, requests and events enter a renewable energy community. Each site has a controller that receives observations and requests actions. The sites share energy locally, exchange the rest with the grid and produce evaluation records.
   :align: center
   :target: _images/citylearn-operation.png

   One time step of a community with two sites, from the decisions of each
   site to the results of the community.

Community and sustainability
****************************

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
   :maxdepth: 2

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

For the papers of earlier versions, see :doc:`citing`.

Indices and tables
******************

* :ref:`genindex`
* :ref:`modindex`
* :ref:`search`
