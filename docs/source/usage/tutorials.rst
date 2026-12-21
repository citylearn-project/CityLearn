===============
Longer tutorial
===============

This tutorial introduces reinforcement learning control of buildings and
communities with CityLearn. It was presented at the ICLR 2023 workshop on
tackling climate change with machine learning.

* `CityLearn: A Tutorial on Reinforcement Learning Control for Grid-Interactive Efficient Buildings and Communities <https://www.climatechange.ai/papers/iclr2023/2>`_ :cite:p:`nweye2023citylearn`

Its code uses the interface and the datasets of 2023, which have changed
since. Read it for the ideas. For code that runs
with the current version, use the examples of this site:

* :doc:`custom_controller`, to write a controller from a rule.
* :doc:`rl_training`, to train a controller with Stable Baselines3 and compare
  it with business as usual.
* :doc:`rllib_training`, to train controllers with Ray RLlib.

See also
********

* :doc:`../overview/agents`, for the kinds of controllers.
* :doc:`../overview/reward_function`, for the signal that a learning
  controller tries to raise.
