========
Features
========

A simple community needs none of these features. Each one is optional: it is
configured in the schema, the file that describes the community, or when the
environment is created, so a study turns on only what it needs.

.. citylearn-cards::
   :columns: 2

   guides/feature_energy_sharing | Energy sharing | Surpluses and deficits of the same time step are matched inside the community. | sharing
   guides/community_market_modes | Peer-to-peer market | Controllers bid to buy and sell, and an auction sets the local price. | market
   guides/features#electrical-service-and-phase-limits | Electrical limits | A building can have a total power limit and a limit for each phase. | limits
   guides/features#demand-response-requests | Demand response | The grid operator asks for more or less power during a time window. | requests
   guides/mobility_modes | Electric vehicles | Arrivals and departures from a dataset or from a traffic simulation. | vehicles
   guides/features#data-and-equipment-failures | Faults | Wrong or missing measurements, lost actions and unavailable equipment. | faults
   guides/features#changing-members-and-assets | Changing members | Members and equipment are added or removed during the simulation. | members
   guides/multi_community_reference | Several communities | Independent communities that advance together, step by step. | communities

:doc:`guides/features` describes every feature and its options, including the
equipment a building can contain.

.. toctree::
   :hidden:
   :maxdepth: 1

   guides/features
   guides/feature_energy_sharing
   guides/community_market_modes
   guides/mobility_modes
