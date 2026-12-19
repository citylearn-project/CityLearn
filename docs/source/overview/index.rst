.. _overview:

=============
Core concepts
=============

Understand the model before choosing a controller. These short introductions
explain the main concepts; the linked reference guides contain complete fields,
units and interface contracts.

Building-level decisions shape the community's electricity demand. Controllers
can shift demand using storage and other flexible equipment, respond to prices
and coordinate across buildings.

.. figure:: ../../../assets/images/dr.jpg
   :width: 100%
   :alt: Buildings with flexible energy equipment exchanging demand and price signals with the grid, with opportunities for coordination.
   :align: center
   :target: ../_images/dr.jpg

   Building electricity demand, price signals and opportunities for coordinated
   control.

CityLearn v3 extends this model to configurable renewable energy communities.

.. figure:: ../../../assets/images/citylearn-v3-overview.png
   :width: 680px
   :class: citylearn-overview
   :alt: Configurable CityLearn communities with controllers, buildings, PV, storage, EVs, electrical limits, demand response and KPIs.
   :align: center
   :target: ../_images/citylearn-v3-overview.png

   Community configurations and services in CityLearn v3. Individual scenarios
   can use different time resolutions; synchronized multi-community runs use
   a common timestep.

.. toctree::
   :maxdepth: 1

   environment
   observations
   actions
   agents
   reward_function
   dataset
   schema
   cost_function
   entity_v1_contract

For a working example, start with :doc:`../quickstart` or
:doc:`../usage/custom_controller`. To choose services and scenario conditions,
use :doc:`../guides/features`.
