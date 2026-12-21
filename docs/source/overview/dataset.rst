.. _dataset-page:

==========================
How a dataset is organised
==========================

A CityLearn dataset is a folder. It holds one file that describes the
community, the schema, and the data files that the schema names. To make a
dataset of your own, you write these files; to use a public dataset, you only
give its name.

.. list-table::
   :header-rows: 1
   :widths: 26 14 60

   * - File
     - How many
     - What it holds
   * - ``schema.json``
     - One
     - The community: its members, their equipment and the name of every data
       file. :doc:`schema` explains it.
   * - Building file
     - One for each building
     - The calendar, the loads, the solar generation and the indoor
       temperature of the building at each time step.
   * - Weather file
     - At least one
     - The outdoor temperature, the humidity and the solar irradiance, with
       forecasts.
   * - Pricing file
     - At least one
     - The price of electricity at each time step, with forecasts.
   * - Carbon intensity file
     - At least one
     - The carbon that one kWh from the grid carries at each time step.
   * - Charger file
     - One for each charger
     - Which EV is connected at each time step, when it leaves and the charge
       it needs.
   * - Flexible appliance files
     - Two for each appliance
     - The energy of a cycle, and the cycles that are wanted.
   * - Events files
     - Optional
     - Demand-response requests and faults.
   * - Temperature model file
     - Optional
     - The trained model of the indoor temperature of a building.

How it works
************

The building, weather, pricing, carbon intensity and charger files are time
series: they have one row for each time step, and all of them cover the same
period. The schema says how long a time step is and which rows the simulation
uses. At each time step, CityLearn reads one row of each of these files. The
appliance and events files are lists instead, with one row for each cycle,
request or event.

Several buildings can name the same weather, pricing or carbon intensity file.
The building file and the charger files belong to one building each.

In a real dataset
*****************

The folder of ``citylearn_challenge_2022_phase_all_plus_evs``, the dataset of
the Get started guide, holds 17 buildings, 8 chargers and one flexible
appliance:

.. code-block:: text

   schema.json
   Building_1.csv ... Building_17.csv
   weather.csv
   pricing.csv
   carbon_intensity.csv
   charger_1_1.csv ... charger_15_2.csv
   deferrable_appliance_1_cycle_profiles.csv
   deferrable_appliance_1_flexibility_schedule.csv

In its schema, the building ``Building_1`` names its four data files:

.. code-block:: json

   {
     "energy_simulation": "Building_1.csv",
     "weather": "weather.csv",
     "carbon_intensity": "carbon_intensity.csv",
     "pricing": "pricing.csv"
   }

These are the first rows of its pricing file: the price now, and three
forecasts.

.. include:: ../../../data/datasets/citylearn_challenge_2022_phase_all_plus_evs/pricing.csv
    :code: text
    :end-line: 4

What it is not
**************

* **Not the results of a simulation.** The files are the inputs: what the
  buildings need and what the outside world does. What the batteries, the EVs
  and the controller do is computed during the simulation.
* **Not tied to one file format.** CSV and Parquet files hold the same columns.
  Parquet is smaller and faster for long or fine-grained data.
* **Not in the units of a meter.** An energy column holds the kWh of each time
  step, not a power in kW. Data measured as power must be converted first.

All the options
***************

* :doc:`../guides/dataset_reference`: every file and every column, with a
  checklist for a new dataset.
* :doc:`../guides/data_unit_contract`: the unit of every input, and how to
  convert measured data.
* :doc:`../guides/dataset_catalogue`: the public datasets, to copy one that is
  close to what you need.

Next
****

:doc:`../guides/dataset_reference`
