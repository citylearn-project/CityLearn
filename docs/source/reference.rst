===================
Technical reference
===================

The complete lists: every field, every name and every unit. These pages are
for looking something up, like a dictionary. They do not explain the ideas:
:doc:`how_it_works` and :doc:`features` do that, and each of their pages links
to the list it needs under "All the options".

.. rubric:: Schema

.. citylearn-cards::
   :columns: 2

   guides/schema_reference | Schema reference | Every field of the file that describes a community, with its default and its unit.
   guides/schema_full_reference | Full reference schema | One schema with every section, to copy from.

.. rubric:: Observations and actions

.. citylearn-cards::
   :columns: 2

   guides/observations_reference | Observations reference | Every value a controller can read.
   guides/actions_reference | Actions reference | Every value a controller can set.
   guides/interfaces_flat_entity | Flat and entity interfaces | The two forms of observations and actions, side by side.
   overview/entity_v1_contract | Entity interface contract | The exact form of the tables, their links and their timing.

.. rubric:: Rewards, baselines and KPIs

.. citylearn-cards::
   :columns: 2

   rewards_reference | Rewards reference | The settings of every reward, and the less common ways to use them.
   guides/baselines | Baselines reference | What each baseline does with each piece of equipment.
   guides/kpis_reference | KPIs reference | The formulas of every family of KPIs on one page, with the rules they share.
   guides/KPI_V2_TREE | KPI catalogue | Every KPI name on one page, to search.

.. rubric:: Several communities and faults

.. citylearn-cards::
   :columns: 2

   guides/multi_community_reference | Multi-community reference | Every setting and rule for several communities in one run.
   guides/robustness_reference | Robustness reference | Every kind of fault and its parameters.

.. rubric:: Words and versions

.. citylearn-cards::
   :columns: 2

   glossary | Glossary | The terms used in the documentation, in alphabetical order.
   compatibility | Versions and compatibility | The Python and dependency versions of each release.

.. rubric:: Commands and code

.. citylearn-cards::
   :columns: 2

   cli | Command line interface | The commands of the citylearn program, with their options.
   python_api | Python API | The modules, classes and functions.

.. toctree::
   :hidden:
   :maxdepth: 1

   guides/schema_reference
   guides/schema_full_reference
   guides/observations_reference
   guides/actions_reference
   guides/interfaces_flat_entity
   overview/entity_v1_contract
   rewards_reference
   guides/baselines
   guides/kpis_reference
   guides/KPI_V2_TREE
   guides/multi_community_reference
   guides/robustness_reference
   glossary
   compatibility
   cli
   python_api
