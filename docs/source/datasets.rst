========
Datasets
========

A CityLearn dataset combines a schema with the time series of a scenario:
demand, solar generation, weather, prices and carbon intensity. The public
datasets load by name: pass the name to ``CityLearnEnv`` and the dataset is
downloaded and cached on first use. You can also build a dataset from your own
data.

.. rubric:: Use a public dataset

.. citylearn-cards::
   :columns: 2

   guides/dataset_catalogue | Dataset catalogue | Every public dataset: buildings, EVs, time step, size and features. | datasets
   guides/portugal_rec_datasets | Portugal REC datasets | Four synthetic renewable energy communities, with 4 to 100 members. | sharing

.. rubric:: Build your own

.. citylearn-cards::
   :columns: 2

   overview/dataset | How a dataset is organised | The schema and the data files it points to.
   guides/dataset_reference | Dataset reference | The files, the columns and the formats, with a checklist for a new dataset.
   guides/data_unit_contract | Data unit contract | The unit of every input and output.

.. toctree::
   :hidden:
   :maxdepth: 1

   guides/dataset_catalogue
   guides/portugal_rec_datasets
   guides/dataset_reference
   guides/data_unit_contract
