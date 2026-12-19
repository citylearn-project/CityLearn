============================
Adding members mid-episode
============================

Rates, assets and members can change while an episode runs. In the entity
interface, a schema with ``topology_mode: "dynamic"`` applies its
``topology_events`` between time steps: a member can join or leave the district,
or equipment can move between members.

This example takes the bundled
``citylearn_three_phase_dynamic_topology_demo`` schema, schedules a single
``add_member`` event for ``Building_18`` at time step 12, and runs a short
episode with the entity interface. It prints the observation tables before and
after the event: the building, charger, storage and PV tables gain a row and
``topology_version`` increases. Save it as ``changing_members.py`` and run
``python changing_members.py``.

.. literalinclude:: ../../../examples/changing_members.py
   :language: python

Configuring the event
*********************

Each entry in ``topology_events`` has an ``id``, a ``time_step`` and an
``operation``. ``add_member`` names the member in ``target_member_id``;
``remove_member`` removes it, and ``add_asset``/``remove_asset`` move one asset
between members. Members that join mid-episode must be declared with
``include: false`` in ``buildings`` so they exist in the schema without being
active at reset.

Dynamic topology requires ``interface: "entity"``. Actions are supplied as
tables; after an event the tables change shape, so read the space from
``env.action_space["tables"]`` on every step instead of reusing a prebuilt
action array.

For the complete interface contract, see :doc:`../guides/interfaces_flat_entity`
and :doc:`../guides/schema_reference`. For a complete flat-interface episode,
see :doc:`custom_controller`.
