========================
Answer a demand request
========================

On this page you write a one-hour demand-response request, run a short episode
with a rule that answers it, and read the settlement. You need CityLearn
installed, nothing more. :doc:`../guides/feature_demand_response` explains the
request file, the observations and the settlement rules; read it first.

Run the example
***************

Save the script `demand_response.py
<https://github.com/citylearn-project/CityLearn/blob/master/examples/demand_response.py>`__
from the ``examples`` folder of the repository, and run it:

.. code-block:: console

   python demand_response.py

It runs this function:

.. literalinclude:: ../../../examples/demand_response.py
   :language: python
   :pyobject: run_demand_response

1. **It writes one request.** The file asks the community to use 0.2 kW more
   from time step 4 to 4, with a tolerance of 0.05 kW. The request lasts one
   time step because the public dataset has one row per hour.
2. **It enables demand response.** The schema of
   ``citylearn_challenge_2022_phase_all_demand_response`` already contains the
   other settings. The script only points ``requests_file`` at the file it
   just wrote and uses the entity interface, which demand response requires.
3. **It shares the target between the batteries.** ``DemandResponseRule`` reads
   ``dr_active``, ``dr_direction`` and ``dr_target_power_kw`` from the community
   observations. It converts the target to a share of the total nominal battery
   power and sends that share to every building; outside a request it idles.
4. **It prints three settlement KPIs.** ``evaluate_v2()`` reports the share of
   the target that was credited, the signed energy delivered and the net
   revenue after penalties.

It prints:

.. literalinclude:: ../../../examples/demand_response.out
   :language: text

Read the settlement
*******************

* ``district_demand_response_compliance_ratio`` is 1.0: the credited energy
  met the whole target.
* ``district_demand_response_delivered_total_kwh`` is the signed difference
  between the actual power and the fixed pre-request reference, integrated
  over the request. It is positive for an ``up`` request and negative for a
  ``down`` request. Here the batteries delivered more than the 0.2 kWh target,
  but the revenue is capped at the requested energy.
* ``district_demand_response_net_revenue_total_eur`` is 0.07 EUR: 0.2 kWh at
  0.35 EUR/kWh, with no shortfall penalty in this run.

The rule is deliberately simple. It does not reserve battery capacity for a
later request, and a longer request can meet a different load than the
pre-request reference. Use it to see the data flow, then replace ``predict``
with the rule or learned controller that you want to evaluate.

See also
********

* :doc:`../guides/feature_demand_response`, the request format, observations
  and settlement rules.
* :doc:`../guides/kpis_reference`, every demand-response KPI.
* :doc:`../guides/schema_reference`, every demand-response setting.
