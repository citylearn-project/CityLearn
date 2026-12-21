============
CityLearn UI
============

CityLearn UI opens the results of a simulation in a browser. Use it to look at
the time series, read the decision scorecard and compare runs, for the
community, for each building and for each device. You need a run exported to a
folder; this page shows how to make one.

* `Open CityLearn UI <https://citylearnui.netlify.app/>`_
* `Source code and local setup <https://github.com/Soft-CPS-Research-Group/citylearn-ui>`_

The UI reads the CSV and Parquet files in your browser; it does not run
simulations. You run them in Python or with the command line. The UI can also
help you set one up: **Create a new simulation** builds a ``schema.json`` step
by step and gives you a Python script to run it on your machine.

Export a run
============

This script runs two days of a public community, 48 hourly states, with the
business-as-usual controller, and exports the time series and the KPIs:

.. literalinclude:: ../../examples/export_for_ui.py
   :language: python

It prints the folder to import, ``outputs/ui_exports/bau_48h`` below the
working directory. The first state comes from ``reset()``, so the 47 steps
after it give 47 rows in each time series.

The folder holds ``exported_kpis.csv``, its manifest and one
``exported_data_*_ep0.csv`` file for the community, the prices, the
business-as-usual run, each building, each device and each EV. Keep the file
names: the UI reads them to know what each file holds.
Give each run its own ``render_session_name``: a name used again writes into
the same folder.

`Save the results to files
<https://www.citylearn.net/guides/running_simulations.html#save-the-results-to-files>`__
explains the other ways to export. A run exported without time series, with
``export_final_kpis()`` only, opens in the **KPIs** view only.

Import and explore
==================

1. Open the UI, choose **Visualize results**, then click **Choose folders**.
2. Choose the printed folder, or a parent folder that holds several runs. Use
   **Add folders** to import more results later.
3. Select a simulation in the list on the left.
4. Switch between **Timeseries** and **KPIs** above the results.

Timeseries
----------

Choose an episode, then **Community**, a building or one of its devices in the
result tree. The chart shows the columns exported for that selection. Use the
date range and granularity controls to look at a period, and the series buttons
to show or hide each signal. Ctrl/Cmd-click or Shift-click buildings to compare
them side by side.

.. figure:: _static/ui/v3-timeseries.png
   :alt: CityLearn UI displaying community electricity consumption and PV generation from the business-as-usual example.
   :align: center

   The time series of the exported example.

KPIs and the decision scorecard
-------------------------------

The **KPIs** tab has a selector for the community or a building, a **Decision
scorecard**, a longer **Selected KPIs** list and an **All KPI drill-down** that
opens on request. Start with the cost, the EV service, the electrical
violations, the battery throughput and the use of solar energy; open the full
table when a result needs a closer look.

.. figure:: _static/ui/v3-scorecard.png
   :alt: CityLearn UI showing the decision scorecard and the building selector.
   :align: center

   The scorecard of the same run. Minimum EV service and target accuracy are
   separate measures: an EV that leaves with its minimum charge may still end
   outside the target band.

The UI shows the values that CityLearn exported; :doc:`kpis` defines them.
:doc:`guides/scorecard` explains how to read the scorecard, and
:doc:`overview/baselines` what the business-as-usual reference is.

Compare runs
============

Import at least two simulations, then click **Compare simulations**. Use the
list on the left to include or exclude runs. The first run included in that
list becomes the **Compare baseline**. It is only a reference for the display,
not the business-as-usual comparison that each run already holds in its KPIs.

Compare runs with the same data, days, time step and service requirements;
`Comparing two exported runs
<https://www.citylearn.net/guides/running_simulations.html#comparing-two-exported-runs>`__
checks this for you. Read the unit and the direction of each KPI with its
difference: a lower cost is better, and a higher share of EVs served is better.
Some KPIs, such as the battery throughput, only make sense next to the cost and
the service.

Report a problem
================

Report problems with the interface in the
`CityLearn UI repository <https://github.com/Soft-CPS-Research-Group/citylearn-ui>`_,
and problems with the simulation or the KPIs in the
`CityLearn repository <https://github.com/citylearn-project/CityLearn/issues>`_.

See also
========

* :doc:`guides/running_simulations`, to run and export simulations.
* :doc:`read_results`, to read the KPIs in Python.
