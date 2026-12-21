===============================
Download, cache and offline use
===============================

A public dataset loads by its name. On first use, CityLearn downloads it from
the CityLearn repository on GitHub and keeps a copy in a cache folder. Later
runs read that copy, so only the first one needs internet access. This page
explains where the copy is, where else CityLearn looks for data and how to run
without internet.

List the public datasets
************************

On the command line, ``citylearn list_datasets`` prints one name on each line:

.. code-block:: console

   $ citylearn list_datasets
   baeda_3dem
   ca_alameda_county_neighborhood
   citylearn_challenge_2020_climate_zone_1
   ...

In Python, ``DataSet().get_dataset_names()`` returns the same names as a list:

.. code-block:: python

   from citylearn.data import DataSet

   names = DataSet().get_dataset_names()

The :doc:`guides/dataset_catalogue` describes each dataset. To use your own
data, pass the path of its ``schema.json`` to ``CityLearnEnv`` instead of a
name; :doc:`overview/dataset` explains the files.

Where CityLearn looks for a dataset
***********************************

When you pass a name, CityLearn uses the first complete copy that it finds:

1. **A local folder.** CityLearn looks for a folder with that name in the
   folders of ``CITYLEARN_LOCAL_DATASETS_PATH``, then in ``data/datasets`` of
   a repository checkout and in ``data/datasets`` of the current folder. It
   copies a folder that it finds into the cache before it uses it.
2. **The cache.** A copy downloaded by an earlier run.
3. **A download.** Without a complete copy, CityLearn downloads the dataset
   into the cache. Offline, it raises ``OfflineDataError`` instead, with the
   names of the missing files.

A copy is complete when it has its ``schema.json`` and every file that the
schema loads. An incomplete download, for example one that was interrupted,
is replaced in one step by a new download.

Where the cache is
******************

The cache is a ``citylearn`` folder in the cache directory of your user, with
one subfolder for each release of CityLearn: ``~/.cache/citylearn/v<version>``
on Linux. ``DataSet().cache_directory`` returns the path of the subfolder of
the release you run, and ``DataSet().clear_cache()`` deletes that subfolder
with everything in it.

.. list-table::
   :header-rows: 1

   * - Folder of the cache
     - What it holds
   * - ``datasets/<name>``
     - The datasets that were downloaded.
   * - ``datasets_by_content/<key>/<name>``
     - The copies of local folders. The key is a digest of the files, so two
       local folders with different files never share a copy, and a copy in
       use is never replaced.
   * - ``misc``
     - The shared files, such as the data used to size PV systems and
       batteries.

Environment variables
*********************

These environment variables change where CityLearn looks for data. CityLearn
reads them when it creates a ``DataSet`` or a ``CityLearnEnv``; an argument
passed in the code takes precedence.

.. list-table::
   :header-rows: 1

   * - Variable
     - Effect
   * - ``CITYLEARN_OFFLINE``
     - ``1`` makes offline mode the default: nothing is downloaded, and the
       data must be in the cache or in a local folder.
   * - ``CITYLEARN_LOCAL_DATASETS_PATH``
     - Folders searched for dataset folders before downloading, separated by
       ``:``, or by ``;`` on Windows. Each dataset folder holds its
       ``schema.json``.
   * - ``CITYLEARN_LOCAL_MISC_PATH``
     - Folders searched for the shared files, such as the data used to size
       PV systems and batteries, before downloading.
   * - ``CITYLEARN_DATASET_GITHUB_ACCOUNT``, ``CITYLEARN_DATASET_REPOSITORY``, ``CITYLEARN_DATASET_TAG``
     - The GitHub account, repository and tag that datasets are downloaded
       from. The tag also names the subfolder of the cache.
   * - ``CITYLEARN_GITHUB_TOKEN`` (or ``GITHUB_TOKEN``)
     - A GitHub token. It raises the limit of 60 requests per hour that GitHub
       gives to anonymous users.

Each first download of a dataset makes two requests to the GitHub API, and
listing the datasets makes one. The files themselves come from
``raw.githubusercontent.com``, which does not count towards the limit.

Work offline
************

1. Run once online, so that the cache holds the datasets you need. Or put the
   dataset folders in a folder and set ``CITYLEARN_LOCAL_DATASETS_PATH`` to
   it.
2. Set ``CITYLEARN_OFFLINE=1``, pass ``offline=True`` to ``CityLearnEnv``, or
   add ``--offline`` to ``citylearn simulate``.

Next
****

:doc:`overview/dataset`, to build a dataset from your own data.
