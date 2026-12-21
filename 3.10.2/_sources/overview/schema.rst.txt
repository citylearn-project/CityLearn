.. _schema-page:

==========
The schema
==========

The schema is the file that describes a community: which buildings it has,
which equipment each one has, where their data are, what the controller can
read and do, and how long the simulation runs. It is a JSON file,
``schema.json``, in the folder of each dataset. To change a study, you change
its schema.

The sections of a schema
************************

.. list-table::
   :header-rows: 1
   :widths: 34 40 26

   * - Section
     - What it says
     - Explained in
   * - ``seconds_per_time_step``, ``simulation_start_time_step``,
       ``simulation_end_time_step``, ``episode_time_steps``
     - The clock: the length of a time step, the rows of data used and the
       length of an episode.
     - :doc:`../guides/feature_time_resolution`
   * - ``buildings``
     - The members. For each one: its data files and its equipment.
     - :doc:`../features`, one page for each piece of equipment
   * - ``electric_vehicles_def``
     - The electric vehicles that visit the chargers.
     - :doc:`../guides/feature_electric_vehicles`
   * - ``observations``, ``observation_bundles``
     - What the controller can read.
     - :doc:`observations`
   * - ``actions``
     - Which kinds of device the controller can command.
     - :doc:`actions`
   * - ``central_agent``, ``agent``
     - One controller for the community or one for each building, and the
       controller that ``env.load_agent()`` creates by default.
     - :doc:`agents`
   * - ``reward_function``
     - The reward of a learning controller.
     - :doc:`reward_function`
   * - ``interface``, ``community_market``, ``demand_response``,
       ``robustness``, ``topology_mode``
     - Settings that a study turns on only when it needs them.
     - :doc:`../features`; ``interface`` in :doc:`observations`

A real schema, shortened
************************

This is part of the schema of ``citylearn_challenge_2022_phase_all_plus_evs``,
the dataset of the Get started guide. The real file has 17 buildings, 62
observations and all the equipment of each building:

.. code-block:: json

   {
     "seconds_per_time_step": 3600,
     "simulation_start_time_step": 0,
     "simulation_end_time_step": 8759,
     "central_agent": false,
     "actions": {
       "electrical_storage": {"active": true},
       "electric_vehicle_storage": {"active": true},
       "deferrable_appliance": {"active": true}
     },
     "reward_function": {
       "type": "citylearn.reward_function.Electric_Vehicles_Reward_Function"
     },
     "buildings": {
       "Building_1": {
         "energy_simulation": "Building_1.csv",
         "weather": "weather.csv",
         "pricing": "pricing.csv",
         "carbon_intensity": "carbon_intensity.csv",
         "pv": {
           "type": "citylearn.energy_model.PV",
           "attributes": {"nominal_power": 12.0}
         },
         "electrical_storage": {
           "type": "citylearn.energy_model.Battery",
           "attributes": {"capacity": 6.4, "nominal_power": 5.0}
         }
       }
     }
   }

A building with no ``pv`` key has no solar panels; a schema with no
``demand_response`` key has no demand response. What the schema leaves out
does not exist in the simulation.

Change a schema
***************

A schema can be edited as a file, or loaded as a Python dictionary and changed
before the simulation starts. This gives the first building a larger battery:

.. literalinclude:: ../../../examples/core_concepts.py
   :language: python
   :start-after: # [schema]
   :end-before: # [/schema]

It prints:

.. literalinclude:: ../../../examples/core_concepts.out
   :language: text
   :start-at: Buildings in the schema
   :end-at: Equipment of Building_1

``CityLearnEnv`` also accepts the path of a ``schema.json`` file, or the name of
a public dataset. :doc:`../usage/load_environment` shows the three ways.

Where each part is explained
****************************

The schema is explained at three depths, from the idea to the last detail:

1. **This page:** the shape of the file.
2. **The pages of** :doc:`../features`: each one has a section *In the schema*
   with a real excerpt of a public dataset and a table of its keys.
3. **The** :doc:`../guides/schema_reference`: every field, with its type, its
   default and its unit. The :doc:`../guides/schema_full_reference` is one
   schema that sets every option, to copy from.

What it is not
**************

* **Not the data.** The schema names the data files; the time series are in
  those files. :doc:`dataset` describes them.
* **Not the results.** A schema says what the community is, not what the
  controller did.
* **Not edited in the CityLearn UI.** The UI shows the results of a
  simulation. The schema is edited as JSON or in Python.

Next
****

:doc:`observations`
