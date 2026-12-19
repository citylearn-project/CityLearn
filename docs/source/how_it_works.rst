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

Each part has its own page.

.. citylearn-cards::
   :columns: 2

   overview/index | Core concepts | The environment, the schema, the observations, the actions and the rewards.
   guides/interfaces_flat_entity | Flat and entity interfaces | Two ways for a controller to read and write the same simulation.
   guides/baselines | Baselines | The references that a controller is compared with.
   kpis | KPIs | What CityLearn measures and how to read it.
   glossary | Glossary | The terms used in the documentation.

.. toctree::
   :hidden:
   :maxdepth: 2

   overview/index
   guides/interfaces_flat_entity
   guides/baselines
   kpis
   glossary
