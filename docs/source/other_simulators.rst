=============================
Connect with other simulators
=============================

CityLearn simulates the energy of a community. It does not simulate traffic,
the physics of a building or the output of a solar panel from the weather. For
those, it works with tools that do. You need none of them for a first
simulation: the public datasets already hold the data that these tools
produce.

.. list-table::
   :header-rows: 1
   :widths: 20 30 30 20

   * - Tool
     - What it simulates
     - What CityLearn takes from it
     - What to install
   * - `SUMO <https://eclipse.dev/sumo/>`_ (Simulation of Urban MObility)
     - Road traffic: the routes, the stops and the battery of each vehicle.
     - Recorded trips or live EV connection and battery updates.
     - SUMO, tested with 1.29.0. Running it beside CityLearn also needs the
       ``sumo`` extra.
   * - `EnergyPlus <https://energyplus.net/>`_, through OpenStudio
     - The heating and cooling loads of a building from its construction and
       the weather.
     - New datasets: the loads of sampled buildings, and a trained model of
       their indoor temperature.
     - EnergyPlus and the ``end_use_load_profiles`` extra.
   * - `PVWatts <https://pvwatts.nlr.gov/>`_, through NREL PySAM
     - The output of a PV system from a weather file.
     - The size of a PV system, when the schema asks CityLearn to size it.
     - The ``pysam`` extra.

:doc:`installation` explains how to install an extra. An extra adds Python
packages; install SUMO and EnergyPlus themselves separately.

Traffic: SUMO
*************

Use SUMO when the trips of the electric vehicles matter to your study, for
example when the energy of each trip should follow a real route. The command
``citylearn convert_sumo_trace`` turns the trips that SUMO recorded into the
charger files of a dataset. The live mobility provider lets CityLearn run beside
SUMO, so a charging decision can influence routing or parking. The first guide
compares the two ways, shows how to install SUMO on each system and has an
example that runs both.

.. citylearn-cards::
   :columns: 1

   guides/mobility_modes | EV trips from a traffic simulator | Record SUMO trips and replay them, or run SUMO beside CityLearn, step by step.
   guides/mobility_provider | Live EV mobility | The interface that connects another simulator while CityLearn runs.

Buildings: EnergyPlus
*********************

The class ``citylearn.end_use_load_profiles.neighborhood.Neighborhood`` builds
a new dataset. It samples homes from the End-Use Load Profiles of the U.S.
building stock, simulates them in EnergyPlus and trains a model of the indoor
temperature of each one. The result is a dataset that CityLearn loads like any
other. The last section of :doc:`usage/agents` shows the code, and
:doc:`guides/dataset_reference` describes the files of a dataset.

Solar: PVWatts
**************

When the schema sets ``"autosize": true`` on a PV system, CityLearn sizes it
before the simulation, from a weather file in EPW format, with PVWatts. It sets
the power of the panels and their generation profile. `Autosizing
<https://www.citylearn.net/guides/schema_reference.html#autosizing>`__ in the
schema reference lists the settings.

.. toctree::
   :hidden:
   :maxdepth: 1

   guides/mobility_modes
   guides/mobility_provider
