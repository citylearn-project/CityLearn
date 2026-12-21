===================
How CityLearn works
===================

A CityLearn simulation has three parts. The *schema* and its time series
describe the community: the buildings, the equipment in each one, the weather,
the prices, the carbon intensity and the requests to serve. The *controller*
reads the observations of each building and answers with actions. CityLearn
applies the actions within the limits of the equipment, shares energy inside
the community when the schema asks for it, exchanges the rest with the grid and
records the results that the *KPIs* summarise.

.. figure:: ../../assets/images/citylearn-control-loop.png
   :width: 100%
   :alt: The schema and the data describe the community. The controller receives observations from the community and answers with actions, one time step after another. The results are KPIs for each member and for the community.
   :align: center

The same loop works at every scale: one device, one building, one community
or several communities.

.. figure:: ../../assets/images/citylearn-scales.png
   :width: 100%
   :alt: Four scales: one device, one building, one community and several communities, with the same loop of observing, acting and evaluating.
   :align: center

Each idea has one page, and the pages follow each other in this order.

.. rubric:: The community

.. citylearn-cards::
   :columns: 2
   :numbered:

   overview/environment | The community and the simulation | Members, equipment and time steps, and what happens in one step.
   overview/schema | The schema | The file that describes the community, and how to change it.

.. rubric:: The controller

.. citylearn-cards::
   :columns: 2
   :numbered:
   :start: 3

   overview/observations | Observations | What a controller can read at each time step.
   overview/actions | Actions | What a controller can ask each device to do.
   overview/agents | Controllers | The part that decides: rules, learning or your own code.
   overview/reward_function | Rewards | The signal that a learning controller tries to raise.

.. rubric:: The results

.. citylearn-cards::
   :columns: 2
   :numbered:
   :start: 7

   overview/baselines | Baselines | The references that a controller is compared with.
   kpis | KPIs | What CityLearn measures, family by family, and how to read it.

Pages 1 to 6 share one example, ``examples/core_concepts.py`` in the
repository, on the dataset of the :doc:`get_started` guide. Each page shows
its part of it and what it prints.

.. toctree::
   :hidden:
   :maxdepth: 2

   overview/environment
   overview/schema
   overview/observations
   overview/actions
   overview/agents
   overview/reward_function
   overview/baselines
   kpis
