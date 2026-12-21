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
   quickstart | Run your first simulation | One day of a public community, with a controller that comes with CityLearn.
   read_results | Read the results | What the numbers mean, next to a reference.
   usage/custom_controller | Write your own controller | Replace the controller with yours.

.. rubric:: If something does not work

.. citylearn-cards::
   :columns: 1

   getting_help | Getting help | Find an answer, ask a question or report a problem.
   faq | Frequently asked questions | Short answers to the questions new users ask most.

.. toctree::
   :hidden:
   :maxdepth: 1

   installation
   quickstart
   read_results
   usage/custom_controller
   getting_help
   faq
