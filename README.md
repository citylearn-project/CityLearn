# CityLearn

[![PyPI version](https://img.shields.io/pypi/v/citylearn)](https://pypi.org/project/citylearn/)
[![Python versions](https://img.shields.io/pypi/pyversions/citylearn)](https://pypi.org/project/citylearn/)
[![License: MIT](https://img.shields.io/pypi/l/citylearn)](https://github.com/citylearn-project/CityLearn/blob/master/LICENSE)
[![Tests](https://github.com/citylearn-project/CityLearn/actions/workflows/run_tests.yml/badge.svg?branch=master)](https://github.com/citylearn-project/CityLearn/actions/workflows/run_tests.yml)
[![Documentation](https://github.com/citylearn-project/CityLearn/actions/workflows/sphinx.yml/badge.svg?branch=master)](https://www.citylearn.net/)

CityLearn is an open-source Gymnasium environment for building energy coordination, demand response and reinforcement learning. Use it to configure renewable energy communities, run controllers and compare energy, cost and service outcomes.

CityLearn v3 brings together buildings and thermal systems, PV, batteries, EVs and flexible loads with electrical limits, local energy sharing, changing members and assets, and data or equipment failures. It builds on the CityLearn community's work and the extensions developed by the Soft-CPS Research Group.

CityLearn is an [LF Energy](https://lfenergy.org/projects/citylearn/) project, developed in the open by its community. The [governance](https://github.com/citylearn-project/CityLearn/blob/master/GOVERNANCE.md) describes the roles in the project and how decisions are taken.

[Documentation](https://www.citylearn.net/) · [Features](https://www.citylearn.net/guides/features.html) · [KPIs and scorecard](https://www.citylearn.net/guides/scorecard.html) · [CityLearn UI](https://citylearnui.netlify.app/)

## Install

```console
python -m pip install citylearn
```

Use Python 3.10 or newer in a virtual environment. The core installation needs no PyTorch; datasets with LSTM thermal dynamics need `pip install "citylearn[dynamics]"`, the bundled SAC and MARLISA controllers `pip install "citylearn[rl]"`, and Parquet datasets `pip install "citylearn[parquet]"`. See the [installation guide](https://www.citylearn.net/installation.html) for setup and optional dependencies, including a CPU-only PyTorch, the [dependency versions of each release](https://www.citylearn.net/installation.html#version-compatibility) and [installation troubleshooting](https://www.citylearn.net/installation.html#troubleshooting-installation).

## Configure your community

<p align="center">
  <a href="https://raw.githubusercontent.com/citylearn-project/CityLearn/master/assets/images/citylearn-v3-overview.png">
    <img src="https://raw.githubusercontent.com/citylearn-project/CityLearn/master/assets/images/citylearn-v3-overview.png" alt="CityLearn v3: configurable renewable energy communities with buildings, PV, storage, EVs, flexible loads, controllers, electrical limits, demand response and community KPIs." width="680">
  </a>
</p>

The figure illustrates community configurations and services available in CityLearn. Individual scenarios can use different time resolutions; synchronized multi-community runs use a common timestep.

## Run your first simulation

This example downloads a public dataset on first use, runs a short episode with the built-in business-as-usual controller and prints community KPIs. It works outside a repository checkout.

```python
from citylearn.agents.baseline import BusinessAsUsualAgent
from citylearn.citylearn import CityLearnEnv

env = CityLearnEnv(
    "citylearn_challenge_2022_phase_all_plus_evs",
    episode_time_steps=24,
    interface="flat",
    render_mode="none",
)
agent = BusinessAsUsualAgent(env)
observations, info = env.reset(seed=0)
terminated = truncated = False

while not (terminated or truncated):
    actions = agent.predict(observations)
    observations, rewards, terminated, truncated, info = env.step(actions)

kpis = env.evaluate_v2()
selected = [
    "district_cost_total_control_eur",
    "district_energy_grid_total_import_control_kwh",
    "district_ev_departure_audit_min_acceptable_service_feasible_ratio",
    "district_electrical_service_phase_violations_energy_total_kwh",
]
print(kpis.loc[
    (kpis["level"] == "district") & kpis["cost_function"].isin(selected),
    ["cost_function", "value"],
].to_string(index=False))
env.close()
```

The [first-simulation guide](https://www.citylearn.net/quickstart.html) explains the loop, outputs and next steps. A runnable copy is in [examples/first_simulation.py](https://github.com/citylearn-project/CityLearn/blob/master/examples/first_simulation.py).

## Learn more

- [Features and configuration](https://www.citylearn.net/guides/features.html): choose assets, services, interfaces and scenario conditions.
- [Running simulations](https://www.citylearn.net/guides/running_simulations.html): Python, CLI, datasets, exports and advanced examples.
- [Baselines](https://www.citylearn.net/guides/baselines.html), [KPIs](https://www.citylearn.net/kpis.html) and [scorecard](https://www.citylearn.net/guides/scorecard.html): understand the reference controllers, metrics and comparisons.
- [CityLearn UI](https://citylearnui.netlify.app/): inspect exported time series and compare results.
- [Architecture](https://www.citylearn.net/guides/architecture.html): the main parts of CityLearn, its classes and what happens in one time step.
- [Getting help](https://www.citylearn.net/getting_help.html): find an answer in the documentation, ask a question or report a bug.
- [Contributing](https://www.citylearn.net/contributing.html): report issues, contribute code and find the developer guide.

## Cite and contribute

See [Publications and applications](https://www.citylearn.net/publications.html) and [Cite CityLearn](https://www.citylearn.net/#cite-citylearn) for studies and the published reference. CityLearn is distributed under the [MIT license](https://github.com/citylearn-project/CityLearn/blob/master/LICENSE); its development is supported by the [project contributors](https://github.com/citylearn-project/CityLearn/graphs/contributors). New contributors are welcome: to ask a question or report a problem, see [Getting help](https://www.citylearn.net/getting_help.html), and to contribute code, documentation or datasets, start with the [contributing guide](CONTRIBUTING.md). To report a security vulnerability, follow the [security policy](https://github.com/citylearn-project/CityLearn/security/policy).
