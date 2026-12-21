.. _faq:

==========================
Frequently asked questions
==========================

Which Python version do I need?
*******************************

CityLearn needs Python 3.10 or newer. Install it in a virtual environment so
that its dependencies stay separate from your other projects; the
:doc:`installation` page gives the commands for Linux, macOS and Windows.

How do I install the optional libraries?
****************************************

Install only the extras that a feature asks for, such as ``rl`` for the bundled
reinforcement-learning controllers or ``parquet`` for Parquet data and exports.
For example, run ``python -m pip install "citylearn[rl,parquet]"``; the
:doc:`installation` page lists every extra and what it provides.

How do I install PyTorch without a GPU?
***************************************

Install the CPU-only PyTorch wheel first, then install the extra that needs it.
The :doc:`installation` page gives the exact command, which avoids downloading
the much larger CUDA libraries.

Why doesn't a public dataset download?
**************************************

The first use of a public dataset needs internet access; later runs use the
cached copy. The :doc:`dataset_cache` page explains where CityLearn stores the
data, how to point it at a local folder and how to run offline.

Which dataset should I start with?
**********************************

Start with ``citylearn_challenge_2022_phase_all_plus_evs`` for one day, as the
:doc:`quickstart` does. It is small enough for a first run and includes the
main equipment types; the :doc:`guides/dataset_catalogue` describes the other
public datasets.

Why is a KPI empty or NaN?
**************************

A KPI is undefined when its question does not apply to the run, for example a
ratio with no event to serve or a feature that the community does not have.
Read the KPI's description in the result table and the :doc:`kpis` reference;
the :doc:`guides/scorecard` page explains how to read the default selection.

How do I compare controllers?
*****************************

Run them on the same community and episode window, then compare their KPIs with
the same reference. The :doc:`read_results` page shows a first comparison, and
the :doc:`guides/scorecard` page explains the default scorecard and why a longer
window is safer than a single day.

How do I use a controller from Stable Baselines3 or RLlib?
**********************************************************

Install the library yourself, then wrap the CityLearn environment with
``StableBaselines3Wrapper`` or the RLlib wrapper. The
:doc:`usage/rl_training` and :doc:`usage/rllib_training` guides show the complete
training and evaluation loops.

How do I run a study from the command line?
*******************************************

Use ``citylearn simulate`` with the dataset name and the ``evaluate`` or
``train`` subcommand. The :doc:`cli` page lists every option, and the
:doc:`guides/running_simulations` guide gives runnable examples with output
folders and evaluation windows.

How do I export the results?
****************************

Call ``env.evaluate_v2()`` and write the returned table with pandas, for example
``kpis.to_csv("kpis.csv", index=False)``. The
:doc:`guides/running_simulations` page also shows how a run saves its KPI table,
manifest and time-series files.
