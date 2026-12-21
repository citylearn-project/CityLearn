=========================
Entity interface contract
=========================

This page gives the exact form of the entity interface: the arrays of an observation, the keys of its
``meta``, the keys of ``env.entity_specs`` and the records that ``step()`` adds to ``info``. The version of
this form is ``entity_v1``. :doc:`../guides/interfaces_flat_entity` compares the entity and flat interfaces
and gives the timing rules they share, and :doc:`../guides/observations_reference` lists the columns of each
table.

Observation
-----------

``reset()`` and ``step()`` return:

.. code-block:: python

   {
       "tables": {
           "district": np.ndarray,              # [n_district, n_features]
           "building": np.ndarray,              # [n_buildings, n_features]
           "charger": np.ndarray,               # [n_chargers, n_features]
           "ev": np.ndarray,                    # [n_evs, n_features]
           "storage": np.ndarray,               # [n_storage, n_features]
           "pv": np.ndarray,                    # [n_pv, n_features]
           "deferrable_appliance": np.ndarray,  # [n_deferrable_appliances, n_features]
       },
       "edges": {
           "district_to_building": np.ndarray,              # [n_buildings, 2]
           "building_to_charger": np.ndarray,               # [n_chargers, 2]
           "building_to_storage": np.ndarray,               # [n_storage, 2]
           "building_to_pv": np.ndarray,                    # [n_pv, 2]
           "building_to_deferrable_appliance": np.ndarray,  # [n_deferrable_appliances, 2]
           "charger_to_ev_connected": np.ndarray,           # [n_chargers, 2]
           "charger_to_ev_connected_mask": np.ndarray,      # [n_chargers]
           # Present only when the dataset has charger_state == 2 and incoming EV observations are enabled:
           "charger_to_ev_incoming": np.ndarray,            # [n_chargers, 2]
           "charger_to_ev_incoming_mask": np.ndarray,       # [n_chargers]
       },
       "meta": {
           "time_step": int,
           "endogenous_time_step": int,
           "seconds_per_time_step": float,
           "spec_version": "entity_v1",
           "temporal_semantics": {
               "decision_time_inputs": "t",
               "realized_measurements": "t_minus_1_settled",
               "initial_realized_value": 0.0,
               "exogenous": "t_decision_inputs_and_t_minus_1_realized",
               "endogenous": "t_minus_1_settled",
               "event_boundary": "events_at_k_apply_after_transition_k_minus_1_to_k_before_observation_k",
           },
           "forecast_config": dict,
           "topology_version": int,
           # Included only when the entity_market bundle is on or the community market clears bids:
           "community_market": dict,
           # Included only when demand_response is enabled:
           "demand_response": dict,
           # These two keys are included only when robustness or the entity_robustness bundle is enabled:
           "robustness": dict,
           "runtime_status": {
               "version": "runtime_status_v1",
               "emits_health_state": False,
               "active_events": list,
               "asset_connections": list,
               "asset_availability": list,
               "sensor_channels": list,
               "actuator_channels": list,
               "communication_links": list,
               "value_quality": list,
           },
       },
   }

The ``temporal_semantics`` strings say when each kind of value is read. Decision-time inputs (calendar,
current SOC, connected EV request, published prices and weather forecasts, active outages, demand-response
requests and announced deferrable cycles) are read at the current step ``t``. Realised measurements and
endogenous observations are read from the settled interval ``t - 1``: they are ``0.0`` at ``t = 0``, when
``meta["endogenous_time_step"]`` is ``-1``. Topology events at ``time_step=k`` apply after the transition
``k-1 -> k`` and before observation ``k``. The
`timing rules <https://www.citylearn.net/guides/interfaces_flat_entity.html#causal-observation-timing-flat-and-entity>`__
give the full list.

Under the ``hidden_faults`` observation contract of :doc:`../guides/robustness_reference`, ``meta`` keeps only
``time_step``, ``endogenous_time_step``, ``seconds_per_time_step``, ``spec_version``,
``temporal_semantics`` and ``topology_version``, and adds ``agent_observation_contract``.

``entity_specs``
----------------

``env.entity_specs`` describes the payload for tools and model builders.

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Key
     - Content
   * - ``version``
     - ``"entity_v1"``.
   * - ``tables``
     - For each table: ``ids`` (stable row ids), ``features`` (column names), ``units`` (one unit
       string per column, never ``"unknown"`` in the public datasets) and ``feature_metadata`` (the unit,
       bundle and legacy flag of each column).
   * - ``actions``
     - For each action table (``building``, ``charger``, ``deferrable_appliance``): ``ids``,
       ``features`` and ``units``.
   * - ``edges``
     - The source and target table of each edge.
   * - ``observation_bundles``
     - Whether each bundle is on.
   * - ``topology``
     - The topology mode and version, the active ids of each table, the lifecycle fields and the member
       lifecycle.
   * - ``temporal_semantics``
     - The same strings as ``meta["temporal_semantics"]``.
   * - ``sentinels``
     - ``unavailable: -1.0``, ``unlimited_headroom_kw: 1e6``, ``masked_contract_value: -9999.0``,
       ``zero_physical: 0.0``.
   * - ``normalization``
     - The simulator does not normalise. The encoding of ids, categories and time, and, for dynamic
       topology, the relation masks and the advice to keep running statistics per feature outside.
   * - ``runtime_status_contract``
     - The runtime status vocabulary: its collections, its event domains and its sparse defaults
       (availability ``AVAILABLE``, quality ``NOMINAL``).
   * - ``action_execution_contract``
     - The stages of the action execution record: ``requested_value``, ``post_channel_value``,
       ``limited_value``, ``applied_value`` and ``applied_power_kw``.

Runtime status
--------------

``meta["runtime_status"]`` (``runtime_status_v1``) reports facts, not a health classification. It gives the
current entity connections, availability, channel quality, the start step and active duration of each
event, freshness and the original ``fault_mode``. Active event records do not give ``end_time_step``, so a
controller cannot read when a fault will end. It does not emit health states such as ``HEALTHY``, ``STALE``
or ``FAILED``.

Fault cause and health are separate. For example, ``fault_mode="stuck"`` says that a value is frozen; the
consumer uses its age, meaning and criticality to decide whether it is degraded or stale.

The status keeps these domains apart:

* asset connection (from the actual entity relations),
* asset availability,
* sensor channels,
* actuator channels,
* community and cloud communication links, and
* value-quality perturbations.

A normal charger and EV disconnection is a relation state, not an equipment failure. Collections left
empty take the defaults declared in ``entity_specs["runtime_status_contract"]``.

Action execution record
-----------------------

With the entity interface, ``step()`` adds ``info["entity_action_execution"]``
(``entity_action_execution_v1``). It has one entry per building, charger, deferrable appliance and
escalator action, with the requested value, the value after channel faults, the value after the equipment
limits, the value applied and the power applied, and the device-layer ``limitation_reasons`` (including
``actuator_channel_modified`` when a robustness channel fault changed the command). A value that cannot be
observed is ``None``, not an estimate.

``info["topology_events_applied"]`` lists the topology events applied between the action and the returned
observation.

Under ``hidden_faults``, ``step()`` adds neither record.
