=========================
Run your first simulation
=========================

On this page you run one day of a public community with a controller that
comes with CityLearn. The script takes about a minute, including the download
of the dataset on the first run.

You need CityLearn installed, as described in :doc:`installation`. Terms in
*italics* are defined in the :doc:`glossary`.

Run one day
***********

Save the following code as ``first_simulation.py``:

.. literalinclude:: ../../examples/first_simulation.py
   :language: python

Run it:

.. code-block:: console

   python first_simulation.py

It prints four results for the whole community:

.. literalinclude:: ../../examples/first_simulation.out
   :language: text

The values may differ in the last digits on other platforms.

What the script does
********************

1. **It loads a community.** ``CityLearnEnv`` takes the name of a public
   *dataset*. On first use, CityLearn downloads it and keeps a local copy. The
   :doc:`guides/dataset_catalogue` lists every public dataset.
   ``interface="entity"`` asks for the observations as named tables: one for
   the community, one for the buildings and one for each kind of equipment.
   You will read them in the last step of this guide.
2. **It starts the day.** ``reset(seed=0)`` starts the *episode* and returns the
   first observations: what the controller can see, such as the hour, the price
   and the state of each battery.
3. **A controller decides.** ``BusinessAsUsualAgent`` is the reference
   controller, called *business as usual* (BAU). It charges each connected EV at
   full power, starts each flexible appliance as soon as it is ready and uses
   the batteries to store solar energy for later. :doc:`overview/baselines`
   explains it with the other reference controllers.
4. **The community advances one time step.** ``step`` applies the actions and
   returns the new observations, the rewards and two flags that say whether the
   episode has ended. The loop stops when one of them is true.
5. **It reports the results.** ``evaluate_v2()`` returns the table of KPIs, and
   the script prints four of them: the cost, the energy imported from the grid,
   the share of EVs that left with at least their minimum charge (counting the
   EVs that had time to reach it) and the energy above the electrical limits.

This dataset has one time step per hour. A day has 24 states, so the controller
acts 23 times: the last state is what it observes after its last action.

A KPI name starts with ``district`` when it describes the community as a whole
and with ``building`` when it describes one member.

Next step
*********

You have four numbers, but nothing to compare them with yet. Continue with
:doc:`read_results`.
