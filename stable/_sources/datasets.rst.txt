=======================
Datasets and benchmarks
=======================

A dataset is a community ready to simulate: a schema and the time series that
it names, such as the demand, the solar generation, the weather, the prices and
the carbon intensity. A public dataset loads by its name: pass the name to
``CityLearnEnv``, and CityLearn downloads the dataset on first use and keeps a
copy.

Everyone can load the same public datasets, so they serve as benchmarks: two
studies that use the same dataset can compare their controllers. You can also
build a dataset from your own data.

.. rubric:: Which dataset to use

The public datasets fall into five families. The table says what each one is,
what it is good for and what it does not cover. The :doc:`guides/dataset_catalogue`
has the numbers of every dataset.

.. list-table::
   :header-rows: 1
   :widths: 22 30 24 24

   * - Family
     - What it is
     - Use it for
     - What it is not
   * - **CityLearn Challenge 2022**
       ``citylearn_challenge_2022_*``
     - 5 to 17 buildings with PV and batteries, one year in hourly steps. Three
       variants of the 17 buildings add EVs and flexible appliances,
       demand-response requests or faults.
     - First runs and comparisons of controllers. The Get started guide uses
       the variant with EVs.
     - It has no heating or cooling to control, and no electrical limits.
   * - **Portugal REC**
       ``pt_rec_4``, ``pt_rec_15``, ``pt_rec_30``, ``pt_rec_100``
     - Synthetic renewable energy communities of 4 to 100 members, two years in
       15-minute steps, with EVs, flexible appliances, batteries, phase limits
       and energy sharing.
     - Studies of energy communities, at four sizes of the same design.
     - The data are synthetic, not measured. They need the ``parquet`` extra.
   * - **CityLearn Challenge 2020, 2021 and 2023**
       ``citylearn_challenge_2020_*``, ``citylearn_challenge_2021``,
       ``citylearn_challenge_2023_*``
     - The datasets of the other competitions: 3 to 9 buildings with
       batteries and thermal storage. The 2023 ones add power outages and a
       learned model of the indoor temperature.
     - Reproducing or extending a study that used them.
     - They have no EVs. The 2023 ones need PyTorch (the ``dynamics``
       extra).
   * - **Neighbourhoods**
       ``*_county_neighborhood``, ``quebec_neighborhood_*``, ``baeda_3dem``
     - 4 to 100 buildings whose indoor temperature is simulated by a learned
       model, in hourly steps.
     - Studies of heating and cooling, and of comfort.
     - They have no EVs and need PyTorch (the ``dynamics`` extra). The
       Quebec ones are a 330 MB download.
   * - **Feature demonstrations**
       ``citylearn_three_phase_*``
     - Scenarios built to show one feature: phase limits, equipment and
       members that change, or 15-second steps.
     - Learning how a feature works and testing your code with it.
     - They are examples, not benchmarks. The 15-second ones need the
       ``parquet`` extra.

.. rubric:: Public datasets and benchmarks

.. citylearn-cards::
   :columns: 3

   guides/dataset_catalogue | Dataset catalogue | Every public dataset: buildings, EVs, time step, size and features.
   guides/portugal_rec_datasets | Portugal REC datasets | Four synthetic renewable energy communities, with 4 to 100 members.
   dataset_cache | Download, cache and offline use | Where datasets are stored and how to run without internet.

.. rubric:: Build your own

.. citylearn-cards::
   :columns: 3

   overview/dataset | How a dataset is organised | The schema and the data files that it names.
   guides/dataset_reference | Dataset reference | The files, the columns and the formats, with a checklist for a new dataset.
   guides/data_unit_contract | Data and unit contract | The unit of every input and output.

.. toctree::
   :hidden:
   :maxdepth: 1

   guides/dataset_catalogue
   guides/portugal_rec_datasets
   dataset_cache
   How a dataset is organised <overview/dataset>
   guides/dataset_reference
   guides/data_unit_contract
