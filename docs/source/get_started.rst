===========
Get started
===========

CityLearn simulates an energy community that your controller operates. You
describe the community, your controller decides what the equipment does at each
time step, and CityLearn reports the results next to a reference.

.. figure:: ../../assets/images/citylearn-three-steps.png
   :width: 100%
   :alt: Three steps: describe the community, control it with your controller, compare the results.
   :align: center

This guide takes you from an empty Python environment to your own controller.
You need Python 3.10 or newer. Follow the pages in order.

.. citylearn-cards::
   :columns: 1
   :numbered:

   installation | Install CityLearn | One command, in a virtual environment.
   quickstart | Run your first simulation | One day of a public community, and its results.
   usage/custom_controller | Write your own controller | Replace the reference controller with yours.
   kpis | Read the results | The KPIs and the scorecard, next to the reference.

If something does not work, see :doc:`getting_help`.

.. toctree::
   :hidden:
   :maxdepth: 1

   installation
   quickstart
   getting_help
