=====================
What you can simulate
=====================

A CityLearn community is built from parts. This section has one page for each
part: what it is, where it goes in the schema, what a controller can do with
it, what it does not model and how its result is measured.

A simple community needs few of them. Most parts are optional, and the
:doc:`schema <overview/schema>`, the file that describes the community, says
which ones a community has, so a study turns on only what it needs. Each page
shows its part of the schema in a section *In the schema*, with a real excerpt
from a public dataset when one has that part. The pages follow each other; the
last line of each one gives the next.

Every part works with both :doc:`interfaces <guides/interfaces_flat_entity>`,
flat and entity, except demand response and members and equipment that change:
these two need the entity interface, and the first table of their page says so.

.. rubric:: The equipment of a building

.. citylearn-cards::
   :columns: 2

   guides/feature_heating_cooling | Heating, cooling and hot water | Heat pumps, heaters and storage tanks, with or without a model of the indoor temperature. | heating
   guides/feature_photovoltaics | Photovoltaics (PV) | Solar panels on a building: energy from the sun. | solar
   guides/feature_batteries | Batteries | Store energy at one time and use it at another. | battery
   guides/feature_electric_vehicles | Electric vehicles and chargers | Cars that arrive, charge and must leave with the charge they need. | vehicles
   guides/feature_flexible_appliances | Flexible appliances | Washing machines and other loads that can start later. | appliances
   guides/feature_escalators | Escalators | Station escalators with three operating states: standby, slow and normal. | escalators

.. rubric:: The community and the grid

.. citylearn-cards::
   :columns: 2

   guides/feature_prices_weather | Prices, carbon and weather | The tariff, the carbon of the grid and the weather that a community runs under. | weather
   guides/feature_electrical_limits | Electrical limits | A maximum power for each building and for each phase. | limits
   guides/feature_energy_sharing | Energy sharing | The surplus of one member supplies the others before the grid. | sharing
   guides/community_market_modes | Peer-to-peer market | Controllers bid to buy and sell, and an auction sets the local price. | market
   guides/feature_demand_response | Demand response | The grid operator asks for more or less power and pays for it. | requests
   guides/feature_several_communities | Several communities | Independent communities that advance together. | communities

.. rubric:: Conditions that change

.. citylearn-cards::
   :columns: 2

   guides/feature_changing_members | Members and equipment that change | Households and devices that join or leave during the simulation. | members
   guides/feature_faults | Faults and missing data | Sensors that stop, wrong forecasts and commands that do not arrive. | faults
   guides/feature_power_outages | Power outages | A building cut from the grid, on its own PV and storage. | outages
   guides/feature_time_resolution | Time steps from one hour to one second | The length of a time step, and what it changes. | time

.. toctree::
   :hidden:
   :maxdepth: 1

   guides/feature_heating_cooling
   guides/feature_photovoltaics
   guides/feature_batteries
   guides/feature_electric_vehicles
   guides/feature_flexible_appliances
   guides/feature_escalators
   guides/feature_prices_weather
   guides/feature_electrical_limits
   guides/feature_energy_sharing
   guides/community_market_modes
   guides/feature_demand_response
   guides/feature_several_communities
   guides/feature_changing_members
   guides/feature_faults
   guides/feature_power_outages
   guides/feature_time_resolution
