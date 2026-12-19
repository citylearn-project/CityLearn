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

At every time step the controller receives observations and a reward, answers
with actions, and CityLearn moves the community one step forward.

.. figure:: ../../../assets/images/citylearn-control-loop.svg
   :width: 100%
   :alt: The control loop: the controller receives observations and a reward from the community, answers with actions, and CityLearn moves the community one time step forward.
   :align: center

   The control loop of a CityLearn simulation.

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
