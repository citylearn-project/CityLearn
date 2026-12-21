=========
Baselines
=========

A result means little on its own. A cost of 90 euros for a day is good or bad
only next to what the same community would have paid otherwise. A baseline is
that "otherwise": the same community, the same day, run by a reference
controller. CityLearn runs it for you and puts both numbers in the KPIs.

From the simplest reference to the best informed
************************************************

The references form a ladder: each step knows more, or does more, than the
step it builds on. A new controller is worth using when it beats the step that has the
same information as it has.

.. list-table::
   :header-rows: 1
   :widths: 6 30 64

   * - Step
     - Reference
     - What it does
   * - 1
     - No storage
     - The community without batteries and thermal storage. Each car charges
       at full power when it arrives. It shows what the storage and its control
       are worth.
   * - 2
     - ``BusinessAsUsualAgent``
     - **The realistic reference.** Every piece of equipment works the way it
       does without a smart controller: cars charge on arrival, batteries store
       the solar surplus, appliances start as soon as they can. It looks at no
       price and no forecast.
   * - 3
     - ``RBCBasicPolicy``
     - Adds the current price and how urgent each car and appliance is.
   * - 4
     - ``RBCSmartPolicy``
     - Adds the forecasts of the price and of the solar surplus.
   * - 5
     - ``RBCCommunityPolicy``
     - Adds the energy that the members can share.
   * - 6
     - ``RBCMarketPolicy``
     - Adds, to step 4, bids in the peer-to-peer market, where the community
       has one.

Start with step 2. Business as usual is much closer to a real community than
step 1, because the equipment is there and it works, only without smart
control. Steps 3 to 6 use more information, and they show whether a learned
controller earns its complexity.

In the KPIs
***********

Two references appear in the names of the KPIs:

* ``business_as_usual``: step 2, run by CityLearn in the background on the
  same community and the same days.
* ``baseline``: step 1, computed from the same run without the storage.

The :doc:`../read_results` step of Get started runs ``RBCBasicPolicy`` for one
day. The first three rows that it prints compare the cost with business as
usual:

.. literalinclude:: ../../../examples/compare_with_business_as_usual.out
   :language: text
   :lines: 1-4

The rule paid about 37 euros less than business as usual. Steps 4 to 6 are run
in the same way, as controllers.

What it is not
**************

* **Not the best possible result.** A baseline is a reference to beat, not an
  optimum. CityLearn does not compute the best possible operation.
* **Not a community with everything switched off.** Business as usual has all
  the equipment of the community, and it works.
* **Not affected by your controller.** The business-as-usual run is separate,
  so a controller cannot lower its own reference.

All the options
***************

* :doc:`../guides/baselines`: what each baseline does with each piece of
  equipment, their settings, and how the KPIs compute them.

Next
****

:doc:`../kpis`
