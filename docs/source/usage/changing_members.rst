========================
Add a member mid-episode
========================

On this page you add a building to a public community partway through an
episode and watch the observation tables change. You need CityLearn installed,
nothing more.

Run the example
***************

Save the script `changing_members.py
<https://github.com/citylearn-project/CityLearn/blob/master/examples/changing_members.py>`__
from the ``examples`` folder of the repository, and run it:

.. code-block:: console

   python changing_members.py

The script loads the public ``citylearn_three_phase_dynamic_topology_demo``
dataset with ``interface="entity"`` and ``topology_mode="dynamic"``. The dataset
starts with ``Building_18`` inactive and adds it with an ``add_member`` event at
global time step 1000. The script sets the simulation to the 24 steps from 988
to 1011. An event's ``time_step`` is counted from the start of the dataset, not
from the start of the episode, so this event is applied at ``env.time_step`` 12.
The time-series file of ``Building_18`` also starts at global time step 1000;
moving the event earlier would pair its data with the other buildings at the
wrong time of day.

The script runs the first 12 time steps with zero actions. The event fires on
the twelfth step and ``topology_version`` goes from 0 to 1. ``Building_18``
appears in the building table, and the charger, ev, storage, pv and
deferrable_appliance tables each gain a row. The one-row table for the whole
community keeps its shape.

The action tables grow at the same step: ``building`` from 17 rows to 18,
``charger`` from 8 to 9 and ``deferrable_appliance`` from 1 to 2. This is why
``zero_actions`` reads ``env.action_space`` before every step. A controller that
keeps the tables that it built at the start sends 17 rows where 18 are expected,
and ``step`` stops with the error ``Entity action table shape mismatch``.

It prints:

.. literalinclude:: ../../../examples/changing_members.out
   :language: text

The script:

.. literalinclude:: ../../../examples/changing_members.py
   :language: python

To learn how these changes work and which events you can configure, read
:doc:`../guides/feature_changing_members`.
