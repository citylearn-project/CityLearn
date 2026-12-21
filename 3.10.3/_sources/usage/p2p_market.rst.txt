==========================
Run a peer-to-peer market
==========================

On this page you turn on the peer-to-peer market for a public community, run
it for one day with a controller that bids, read what the market did, and then
replace the auction with a clearing rule of your own. You need CityLearn
installed, nothing more. :doc:`../guides/community_market_modes` explains how
the market works; read it first.

Run the auction
***************

Save the script `p2p_market_auction.py
<https://github.com/citylearn-project/CityLearn/blob/master/examples/p2p_market_auction.py>`__
from the ``examples`` folder of the repository, and run it:

.. code-block:: console

   python p2p_market_auction.py

It runs this function:

.. literalinclude:: ../../../examples/p2p_market_auction.py
   :language: python
   :pyobject: run_uniform_double_auction

1. **It turns the market on.** No public dataset has a peer-to-peer market, so
   the function adds a ``community_market`` block to the schema of
   ``citylearn_challenge_2022_phase_all_plus_evs``: an auction with prices in
   steps of 0.01 EUR/kWh, two price and quantity pairs in each bid, and 0.04
   EUR/kWh paid by the grid for exports.
2. **It runs 24 time steps** with ``RBCMarketPolicy``, a controller with fixed
   rules that bids for each building, and ``CostReward``, whose reward is
   minus the bill after the market.
3. **It prints three KPIs** of the market. Then the script runs the clearing
   rule of your own described below.

It prints:

.. literalinclude:: ../../../examples/p2p_market_auction.out
   :language: text
   :lines: 1-4

Read the results
****************

* ``district_community_market_clearing_rate_ratio``: the auction traded energy
  in 70% of its rounds. There are 23 rounds, not 24, because the first time step
  has no contract yet.
* ``district_community_market_traded_volume_total_kwh``: the members traded
  122.86 kWh with one another during the day.
* ``district_cost_community_market_savings_total_eur``: the community paid
  6.86 EUR less than if every member had dealt with the grid alone.

After a run, ``env.community_market_clearing_history`` holds every round of the
auction, with its bids, its price and its volume. The script returns it next to
the KPIs.

Write your own clearing rule
****************************

A clearing rule is a subclass of :py:class:`~citylearn.market.MarketMechanism`
with ``uses_bids = True`` and a method ``clear``. The script defines one,
``MidpointSpreadAuction``: every trade happens around the middle of the grid
import and export prices, and the market keeps a fee on each kWh.

.. literalinclude:: ../../../examples/p2p_market_auction.py
   :language: python
   :pyobject: MidpointSpreadAuction

Follow three rules when you write a clearing rule:

1. Call ``super().__init__(**kwargs)`` in ``__init__``, so that
   ``bid_levels``, ``grid_export_price``, ``participants`` and
   ``max_bid_quantity_kwh`` work as in the built-in auction.
2. In ``clear``, use ``self.resolve_participants(building_names)`` to group
   the buildings that ``participants`` puts in one team, so that a team nets
   its own bids before it trades with the others.
3. Return a :py:class:`~citylearn.market.MarketClearingResult` whose
   ``building_quantities_kwh`` add up to zero: positive for a building that
   buys, negative for one that sells. Otherwise ``step`` raises a
   ``ValueError``. Fill ``building_prices`` when buyers and sellers pay
   different prices, as here.

To run it, pass an instance as the ``type`` of the market, as
``run_custom_mechanism`` in the script does. The script runs it after the
auction, with a fee of 0.01 EUR/kWh, and prints what the market traded and
kept:

.. literalinclude:: ../../../examples/p2p_market_auction.out
   :language: text
   :lines: 5-7

The market kept 0.01 EUR on each of the 72.98 kWh traded: 0.73 EUR.

In a schema file, give the import path of the class instead, for example
``"type": "my_project.markets.MidpointSpreadAuction"``, and its arguments under
``"attributes"``. Python must be able to import that path where the simulation
runs.

What it does not do
*******************

* ``RBCMarketPolicy`` follows fixed rules. It is the reference to compare a
  learning controller with, not the best possible bidder.
* A contract is a promise, not energy: a building that cannot deliver it buys
  or sells the difference on the grid.
  :doc:`../guides/community_market_modes` explains the other limits.

See also
********

* :doc:`../guides/community_market_modes`, how the auction works, and
  :doc:`../guides/feature_energy_sharing`, sharing inside the community without
  bids.
* :doc:`../guides/schema_reference`, every setting of the market.
* :doc:`../guides/kpis_reference`, every market KPI and its formula.
