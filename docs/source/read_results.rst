================
Read the results
================

In :doc:`quickstart` you ran one day and printed four numbers. On this page you
learn what they mean and how to tell whether a controller did well.

Compare with a reference
************************

A result means little on its own. Is 127.66 euros for one day good or bad? It
depends on the community and on the day. CityLearn therefore reports every
controller next to a reference controller, on the same day and the same
community.

The reference is the controller you ran before, called *business as usual*
(BAU): it does what happens today without smart control. EVs charge at full
power as soon as they are plugged in, appliances start as soon as they are
ready, and batteries store solar energy for later. :doc:`overview/baselines`
explains this reference and the others.

Run a second controller
***********************

Save the following code as ``compare_with_business_as_usual.py`` and run it. It
is the script of the previous page with two changes: the controller is
``RBCBasicPolicy``, and the results come from ``scorecard()``, which also gives
the values of the reference.

``RBCBasicPolicy`` is a controller with fixed rules. It charges each EV just
fast enough to be ready at departure, and faster when energy is cheap. It
starts an appliance when it is urgent or when energy is cheap.

.. literalinclude:: ../../examples/compare_with_business_as_usual.py
   :language: python

It prints:

.. literalinclude:: ../../examples/compare_with_business_as_usual.out
   :language: text

You did not run the reference yourself: CityLearn runs it for you on the same
day.

Read a KPI name
***************

Each result is a KPI, and its name says what it measures. Take
``district_cost_total_delta_to_business_as_usual_eur``:

.. list-table::
   :header-rows: 1

   * - Part of the name
     - Meaning
   * - ``district``
     - The whole community. A name that starts with ``building`` describes one
       member.
   * - ``cost_total``
     - What is measured: here, the total cost of electricity.
   * - ``delta_to_business_as_usual``
     - Which run. ``control`` is the controller you ran, ``business_as_usual``
       is the reference, and ``delta_to_business_as_usual`` is the first minus
       the second.
   * - ``eur``
     - The unit.

Read the four results
*********************

Start with these four. They answer the questions that matter first.

.. list-table::
   :header-rows: 1

   * - Question
     - KPI
     - In this example
   * - What did the day cost?
     - ``district_cost_total_control_eur``
     - 90.93 euros with the rules and 127.66 with the reference: 36.72 euros
       less, about 29%.
   * - How much energy came from the grid?
     - ``district_energy_grid_total_import_control_kwh``
     - 529 kWh with the rules and 734 kWh with the reference, about 28% less.
   * - Did the EVs get the charge they needed?
     - ``district_ev_departure_audit_min_acceptable_service_feasible_ratio``
     - 1.0: every EV that had time to reach its minimum charge left with it.
       Below 1, some did not.
   * - Did the community stay inside its electrical limits?
     - ``district_electrical_service_phase_violations_energy_total_kwh``
     - It was 0 in the first run. This community sets no limits, so it stays
       0. In a community with limits, above 0 is energy over a limit.

Read the cost and the service together. A controller that saves money by
leaving EVs without charge has not done better. Here the rules cost less and
import less, and every EV still leaves with its minimum charge, so they did
better than the reference on this day.

The battery throughput row of the output shows that the rules also used the
batteries slightly less than the reference.

One day is a short window. The rules charge the EVs later than the reference
does, so part of that energy is bought after the day ends and is not counted.
Over a week (``episode_time_steps=168``) the same rules cost about 18% less
than the reference, not 29%. Use a day to learn and a longer window to compare
controllers.

Get every KPI
*************

``env.scorecard()`` returns the selection of KPIs that is used to compare
controllers. ``env.evaluate_v2()`` returns all of them. Both return a table
with these columns:

.. list-table::
   :header-rows: 1

   * - Column
     - Content
   * - ``cost_function``
     - The name of the KPI.
   * - ``value``
     - Its value.
   * - ``name``
     - The building, or ``District`` for the whole community.
   * - ``level``
     - ``building`` or ``district``.
   * - ``unit``
     - The unit of the value.
   * - ``description``
     - A sentence that says what the KPI measures.
   * - ``status``
     - ``current`` or ``canonical`` for the names to use, ``legacy`` or
       ``deprecated`` for names kept for older projects.
   * - ``replacement``
     - The current name, when the KPI has been renamed.

To save the full table to a file:

.. code-block:: python

   kpis = env.evaluate_v2()
   kpis.to_csv("kpis.csv", index=False)

:doc:`kpis` explains every family of KPIs when you need more than these four.

Next step
*********

You compared two controllers that come with CityLearn. Continue with
:doc:`usage/custom_controller` to write yours.
