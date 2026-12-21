======================
Command line interface
======================

This page lists every command and option of the ``citylearn`` program.
:doc:`usage/cli` runs the commands one by one, and
:doc:`guides/running_simulations` gives runnable commands, including a Stable
Baselines3 example, the evaluation window and the output files.

The listing commands and the default business-as-usual agent need only
CityLearn. Stable Baselines3 agents also need ``stable-baselines3>=2.4``, and
the bundled ``SAC`` and ``MARLISA`` agents the ``rl`` extra.

.. argparse::
    :ref: citylearn.__main__.main
    :nodefaultconst:
