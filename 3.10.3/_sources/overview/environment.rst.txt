================================
The community and the simulation
================================

CityLearn simulates a community of buildings, one time step after another. At
each step a controller decides what the equipment does, and CityLearn works out
what happens: how much energy each building uses, what it costs and what it
leaves for the next step.

.. list-table::
   :header-rows: 0
   :widths: 24 76

   * - **Community**
     - The buildings that are simulated together. CityLearn calls it the
       *district* in the code and in the names of the KPIs.
   * - **Member**
     - One building of the community, with its loads and its equipment.
   * - **Equipment**
     - What a building has: solar panels, a battery, chargers for electric
       vehicles, flexible appliances, heat pumps and heaters with their storage
       tanks, and escalators. Each has a page in :doc:`../features`.
   * - **Time step**
     - The length of one decision, one hour in most public datasets.
   * - **Episode**
     - One run from the first time step to the last.

What happens in one time step
*****************************

1. The controller reads the observations: the weather, the price, the state of
   each piece of equipment.
2. It sends an action to each device that it controls.
3. CityLearn applies each action as far as the equipment and the electrical
   limits allow.
4. Each building adds up its loads, its generation and its storage. Members
   share energy if the community does, and the rest is bought from or sold to
   the grid.
5. CityLearn records the results, gives the reward (the score that a learning
   controller learns from) and moves to the next time step.

.. figure:: ../../../assets/images/citylearn-operation.png
   :width: 560px
   :class: citylearn-overview
   :alt: Time series, requests and events enter a renewable energy community. Each site has a controller that receives observations and requests actions. The sites share energy locally, exchange the rest with the grid and produce evaluation records.
   :align: center
   :target: ../_images/citylearn-operation.png

   One time step of a community with N members (the sites of the figure), from
   the decisions of each member to the results of the community.

Inside a building
*****************

The figure shows the main equipment that a building can have, the energy that
flows between the pieces, and the actions and observations that connect the
building to its controller.

.. figure:: ../../../assets/images/environment.jpg
   :width: 100%
   :alt: Inside one building: cooling, heating and hot-water devices with their storage tanks, PV, a battery, an EV charger, the non-shiftable load and a net meter connected to the grid. Actions go from the controller to the devices, and observations go back.
   :align: center
   :target: ../_images/environment.jpg

In code
*******

The class ``CityLearnEnv`` is the simulation. It is created from a schema, the
file that describes the community. Here the schema is the one of the Get
started dataset with a larger battery in ``Building_1``; the next page,
:doc:`schema`, shows how it was changed. The episode is limited to one day:

.. literalinclude:: ../../../examples/core_concepts.py
   :language: python
   :start-after: # [environment]
   :end-before: # [/environment]

It prints:

.. literalinclude:: ../../../examples/core_concepts.out
   :language: text
   :start-at: Battery of Building_1
   :end-at: Episode:

What it is not
**************

* **Not a building physics engine.** What a building needs for heating,
  cooling and appliances comes from its data. Only in buildings with a trained
  model of the indoor temperature does that temperature answer to the
  controller; see :doc:`../guides/feature_heating_cooling`.
* **Not a model of the electrical network.** CityLearn adds up energy at the
  connection of each building. It does not compute voltages or the flows in
  the lines.
* **Not real time.** The simulation runs as fast as the computer allows: a year
  of hourly steps takes seconds to minutes.

Next
****

:doc:`schema`
