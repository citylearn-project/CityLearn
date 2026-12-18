==========================================
Peer-to-peer auction and custom mechanisms
==========================================

A community market mechanism determines how buildings share electricity inside a
community and how local exchanges are priced relative to the public electricity
grid. Ex-post settlement matches realized surpluses and deficits without bids,
whereas a bid-based mechanism adds step-ahead quantity and limit-price actions
to each building and clears them inside ``env.step(actions)``.

Save this complete script as ``p2p_market_auction.py`` and run
``python p2p_market_auction.py``. It runs the built-in uniform double auction
with :py:class:`~citylearn.agents.baseline.RBCMarketPolicy` and
:py:class:`~citylearn.reward_function.CostReward`, and also defines a custom
:py:class:`~citylearn.market.MarketMechanism` subclass.

.. literalinclude:: ../../../examples/p2p_market_auction.py
   :language: python

Run the built-in uniform double auction
***************************************

``run_uniform_double_auction`` enables ``type: "uniform_double_auction"`` with a
two-step bid curve (``bid_levels: 2``) and a feed-in floor of ``0.04`` EUR/kWh.
At each control step ``t``, the action vector of every building carries its
equipment commands for interval ``t`` together with its normalized quantity and
limit-price bids for interval ``t + 1``. After physical execution and financial
settlement of interval ``t``, CityLearn advances to ``t + 1`` and clears the
submitted order book so that the returned observations report each building's
locked contract (``market_cleared_price`` and ``market_cleared_quantity_kwh``).

Implement your own clearing rule
********************************

``MidpointSpreadAuction`` subclasses
:py:class:`~citylearn.market.MarketMechanism` with ``uses_bids = True`` and
implements ``clear(...) -> MarketClearingResult``:

* Call ``super().__init__(**kwargs)`` so ``bid_levels``, ``grid_export_price``,
  ``participants`` and ``max_bid_quantity_kwh`` follow the standard schema
  contract.
* Use ``self.resolve_participants(building_names)`` so multi-building teams
  configured under ``community_market.attributes.participants`` net opposing
  orders before entering the external order book.
* Return balanced ``building_quantities_kwh`` summing to zero across active
  buildings (positive for buyers, negative for sellers). Populate
  ``building_prices`` whenever buyers and sellers face distinct prices, such as
  in pay-as-bid rules or markets with an operator fee; CityLearn records any
  resulting surplus in ``district_cost_community_market_operator_balance_total_eur``.

In JSON schemas, reference a custom class by its importable dotted path under
``community_market.type`` and place its constructor arguments under
``community_market.attributes``. In Python scripts, you may also pass an
instantiated ``MarketMechanism`` object directly.

Next, inspect :doc:`../guides/community_market_modes` for a comparison of all
four market configurations, :doc:`../guides/schema_reference` for every schema
attribute, and :doc:`../guides/kpis_reference` for the market and auction KPIs.
