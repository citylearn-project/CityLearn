.. _installation-page:

=================
Install CityLearn
=================

On this page you install CityLearn, a Python package, with ``pip``. It runs on
Linux, macOS and Windows.

Before you start
****************

You need Python 3.10 or newer. Check the version you have:

.. code-block:: console

   python --version

On macOS and on some Linux systems the command is ``python3``. Use it in place
of ``python`` until you activate the virtual environment below.

CityLearn and its dependencies take less than 200 MB.

Install with pip
****************

1. Create a virtual environment, so that CityLearn and its dependencies stay
   separate from your other projects:

   .. code-block:: console

      python -m venv .venv

2. Activate it. On Linux or macOS:

   .. code-block:: console

      source .venv/bin/activate

   On Windows PowerShell:

   .. code-block:: powershell

      .venv\Scripts\Activate.ps1

3. Install the package:

   .. code-block:: console

      python -m pip install --upgrade pip
      python -m pip install citylearn

4. Check that it works. The command prints the version that is installed:

   .. code-block:: console

      python -c "from citylearn import __version__; print(__version__)"

Optional dependencies
*********************

The installation above runs most simulations. Some features need more
packages, which you install as an *extra*. Skip this section until a feature
asks for one: without its extra, the feature stops with an ``ImportError``. For
the ``dynamics``, ``rl``, ``parquet`` and ``rllib`` extras below, the message
names the command to run.

.. list-table::
   :header-rows: 1

   * - Extra
     - Adds
     - Needed for
   * - ``dynamics``
     - PyTorch
     - The learned model of the indoor temperature, used by the 2023 challenge
       datasets and the neighbourhood datasets.
   * - ``rl``
     - PyTorch and scikit-learn
     - The ``SAC`` and ``MARLISA`` controllers that come with CityLearn. It
       also covers the learned model of the indoor temperature.
   * - ``sb3``
     - ``stable-baselines3>=2.4``
     - Training and evaluating Stable Baselines3 agents through
       ``StableBaselines3Wrapper`` and the ``citylearn simulate`` command.
   * - ``rllib``
     - ``ray[rllib]``
     - Training single-agent and multi-agent controllers with
       ``RLlibSingleAgentWrapper`` and ``RLlibMultiAgentEnv``.
   * - ``parquet``
     - pyarrow
     - Datasets stored as Parquet files, such as the Portugal REC datasets and
       the 15-second demonstrations, and exports to Parquet.
   * - ``pysam``
     - NREL-PySAM
     - Sizing a PV system from a weather file, when the schema asks CityLearn
       to size it.
   * - ``end_use_load_profiles``
     - ``doe_xstock``, OpenStudio, eppy, PyTorch and scikit-learn
     - Building new datasets with ``citylearn.end_use_load_profiles``.

The ``pysam`` and ``end_use_load_profiles`` extras connect CityLearn with other
tools; see :doc:`other_simulators`.

Install an extra by adding its name in brackets. Separate several extras with
commas:

.. code-block:: console

   python -m pip install "citylearn[rl]"
   python -m pip install "citylearn[rl,parquet]"

PyTorch without a GPU
=====================

On Linux, the default PyTorch download includes the CUDA libraries, several
gigabytes in all. If you have no GPU, install the CPU-only PyTorch first. The extra then
keeps it:

.. code-block:: console

   python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
   python -m pip install "citylearn[rl]"

Stable Baselines3 and RLlib
===========================

Install the matching extra when you train with either library:

.. code-block:: console

   python -m pip install "citylearn[sb3]"
   python -m pip install "citylearn[rllib]"

* ``sb3`` installs Stable Baselines3 2.4 or newer, for
  ``StableBaselines3Wrapper`` and Stable Baselines3 CLI agents. See
  :doc:`usage/rl_training`.
* ``rllib`` installs ``ray[rllib]``, for the RLlib wrappers. See
  :doc:`usage/rllib_training`. The wrappers are tested with Ray 2.60.0, which
  supports Python 3.10 to 3.14 and pins gymnasium 1.2.2. Other Ray releases pin
  other gymnasium versions.

If the installation fails
*************************

``ImportError`` naming ``citylearn[dynamics]``, ``citylearn[rl]``, ``citylearn[rllib]`` or ``citylearn[parquet]``
   PyTorch, scikit-learn, Ray RLlib and pyarrow are optional. Install the extra
   that the message names; see `Optional dependencies`_.

A dataset does not download
   Public datasets are downloaded on first use, which needs internet access.
   :doc:`dataset_cache` explains where they are stored and how to work offline.

An error that mentions OpenStudio, scikit-learn or an old CityLearn release
   :doc:`compatibility` lists the Python and dependency versions of every
   release and the known errors of the older ones.

For anything else, see :doc:`getting_help`.

For an existing project
***********************

Pin the version that the check above prints in the dependencies of your
project, so that your results stay reproducible. Read the
:doc:`Releases <guides/releases>` page before you update. To work on CityLearn
itself, follow the :doc:`guides/developer_guide`.

Next step
*********

CityLearn is installed. Continue with :doc:`quickstart` to run your first
simulation.
