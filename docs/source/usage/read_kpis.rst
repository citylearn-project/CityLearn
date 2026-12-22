================================
Read the KPI table and scorecard
================================

``env.evaluate_v2()`` returns one large table. :doc:`../read_results` explains
its first four KPIs. This page goes one step further: it runs one day of a
public dataset and explains six more rows, so that you know what a ratio means
and when a number is good.

Save this example as ``read_kpis.py`` and run ``python read_kpis.py``. It runs
the same simulation as :doc:`../quickstart`.

.. literalinclude:: ../../../examples/read_kpis.py
   :language: python

It prints the six rows, then the scorecard:

.. literalinclude:: ../../../examples/read_kpis.out
   :language: text

Values may differ in the last digits on other platforms.

Start with the community rows
*****************************

The table has 8,774 rows, and most of them describe a single building. The script
keeps the 563 rows that describe the whole community. Start there, with these
six:

.. list-table::
   :header-rows: 1
   :widths: 50 12 38

   * - KPI
     - Value
     - Question it answers
   * - ``district_cost_ratio_to_baseline_total_ratio``
     - 0.98
     - Was it cheaper than the baseline?
   * - ``district_cost_ratio_to_business_as_usual_total_ratio``
     - 1.00
     - Was it cheaper than business as usual?
   * - ``district_energy_grid_ratio_to_baseline_export_total_ratio``
     - 0.31
     - How much energy went back to the grid, compared with the baseline?
   * - ``district_solar_self_consumption_ratio_self_consumption_ratio``
     - 0.96
     - How much of its own solar energy did the community use?
   * - ``district_emissions_ratio_to_baseline_total_ratio``
     - 0.99
     - Did it cause less carbon than the baseline?
   * - ``district_energy_grid_shape_quality_peak_daily_average_to_baseline_ratio``
     - 1.00
     - Was the highest demand of the day lower than in the baseline?

Read a ratio
************

Some ratios are comparisons. Rows with ``ratio_to_baseline`` or
``ratio_to_business_as_usual`` in their name divide the result of your
controller by the result of a reference. The peak row is also a comparison: its
name ends in ``to_baseline_ratio``. For cost, emissions and the peak, lower is
better:

- below 1, your controller did better than the reference;
- equal to 1, both did the same;
- above 1, your controller did worse.

The cost ratio to the baseline is 0.98, so this run cost about 2% less than the
baseline.

Other rows that end in ``ratio`` are shares, not comparisons. The solar row is
one of them: 0.96 means that the community used 96% of its own solar energy. It
says nothing about another run. The EV service row in :doc:`../read_results` is
also a share.

Know which reference you compare with
*************************************

A cost on its own does not tell you much. You need something to compare it against
to know whether your results are actually good or bad. CityLearn provides two
reference points for this.

The **baseline** is the same run without the batteries and the thermal storage.
Each car charges at full power when it arrives.

**Business as usual** keeps all the equipment and uses a simple controller to
manage it. Batteries store excess solar energy, cars charge at full power as soon
as they are plugged in until they are full, and appliances start as soon as they
can. It does not look at electricity prices or plan ahead.

You might notice that the cost ratio to business as usual is exactly 1 and wonder
if something went wrong. It has not. This example uses the same simple controller,
``BusinessAsUsualAgent``, as its reference, so both runs cost the same. When you
replace it with your own controller, the ratio shows whether yours costs less
than business as usual.

For a more detailed explanation of both references, see :doc:`../guides/baselines`.

Decide whether a number is good
*******************************

No single row says that a controller is good. Read the rows together:

- **Solar energy.** The community used 96% of its own solar energy, and it sent
  about 69% less energy to the grid than the baseline did. The batteries stored
  solar energy that would otherwise have been exported.
- **Emissions** were only about 1% lower than in the baseline. Using more of your
  own solar energy does not always change the total by much.
- **The peak** did not go down at all. The highest demand of the day was the same
  as in the baseline.

If you looked only at the solar row, this controller would seem excellent. The
other rows show that it barely changed the cost and the emissions, and that it
did nothing for the peak.

One day is a short test. Use a longer episode before you draw conclusions about a
controller.

Read the scorecard
******************

The second part of the output is the scorecard: the project's default short list
from the same table. The script keeps the 44 rows that describe the whole
community. ``NaN`` means that the KPI has no value in this run. It does not mean
zero.

Next, read :doc:`../guides/scorecard` for the questions behind each group of rows
and :doc:`../guides/kpis_reference` for the definition of every KPI.
