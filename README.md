<p align="center">
  <a href="https://www.citylearn.net/">
    <img src="https://raw.githubusercontent.com/citylearn-project/CityLearn/master/assets/images/citylearn-logo.svg" alt="CityLearn, an LF Energy Sandbox project" width="340">
  </a>
</p>

[![PyPI version](https://img.shields.io/pypi/v/citylearn)](https://pypi.org/project/citylearn/)
[![Python versions](https://img.shields.io/pypi/pyversions/citylearn)](https://pypi.org/project/citylearn/)
[![License: MIT](https://img.shields.io/pypi/l/citylearn)](https://github.com/citylearn-project/CityLearn/blob/master/LICENSE)
[![Tests](https://github.com/citylearn-project/CityLearn/actions/workflows/run_tests.yml/badge.svg?branch=master)](https://github.com/citylearn-project/CityLearn/actions/workflows/run_tests.yml)
[![Documentation](https://github.com/citylearn-project/CityLearn/actions/workflows/sphinx.yml/badge.svg?branch=master)](https://www.citylearn.net/)
[![OpenSSF Best Practices](https://www.bestpractices.dev/projects/18396/badge)](https://www.bestpractices.dev/projects/18396)
[![Downloads](https://img.shields.io/pepy/dt/citylearn?label=downloads)](https://pepy.tech/projects/citylearn)
[![GitHub stars](https://img.shields.io/github/stars/citylearn-project/CityLearn?label=stars&style=flat)](https://github.com/citylearn-project/CityLearn)
[![GitHub forks](https://img.shields.io/github/forks/citylearn-project/CityLearn?label=forks&style=flat)](https://github.com/citylearn-project/CityLearn/forks)

CityLearn is an open-source Gymnasium environment for energy coordination and demand response in buildings and energy communities, with PV, batteries, electric vehicles, thermostats, and flexible loads. Compare controllers, from simple rules to reinforcement learning, on the same scenarios and KPIs.

A simulation can also include electrical limits, local energy sharing, changing members and assets, and data or equipment failures. CityLearn is an [LF Energy](https://lfenergy.org/projects/citylearn/) Sandbox project, developed in the open by its community.

<p align="center">
  <a href="https://www.citylearn.net/">
    <img src="https://raw.githubusercontent.com/citylearn-project/CityLearn/master/assets/images/citylearn-v3-overview.png" alt="CityLearn communities: buildings with heat pumps, PV, batteries, electric vehicles and flexible loads, their controllers, the local market and the grid." width="680">
  </a>
</p>

## Get started

```console
python -m pip install citylearn
```

CityLearn needs Python 3.10 or newer. The documentation takes you from there:

- [Install CityLearn](https://www.citylearn.net/installation.html): the steps, and the optional dependencies.
- [Run your first simulation](https://www.citylearn.net/quickstart.html): one day of a public community. The next pages compare the results with a reference and show how to write your own controller.
- [What you can simulate](https://www.citylearn.net/features.html): the equipment, the markets, the limits and the failures that a community can have.
- [Datasets and benchmarks](https://www.citylearn.net/datasets.html): the public communities to compare controllers on, and how to build your own.
- [KPIs](https://www.citylearn.net/kpis.html): how the results are measured and compared.
- [CityLearn UI](https://citylearnui.netlify.app/): look at the results of a simulation in the browser, or set up a new one step by step.

The full documentation is at [www.citylearn.net](https://www.citylearn.net/).

## Community

- [Getting help](https://www.citylearn.net/getting_help.html): find an answer, ask a question or report a bug.
- [Discussions](https://github.com/citylearn-project/CityLearn/discussions): ask a question, show what you built or talk about an idea.
- [Issues](https://github.com/citylearn-project/CityLearn/issues/new/choose): report a bug or suggest a feature.
- [Contributing guide](https://github.com/citylearn-project/CityLearn/blob/master/CONTRIBUTING.md): contribute code, documentation or datasets. New contributors are welcome.
- [Code of Conduct](https://github.com/citylearn-project/CityLearn/blob/master/CODE_OF_CONDUCT.md): the rules that everyone who takes part follows.
- [Governance](https://github.com/citylearn-project/CityLearn/blob/master/GOVERNANCE.md) and [roadmap](https://github.com/citylearn-project/CityLearn/blob/master/ROADMAP.md): who decides, how, and what comes next.
- [Security policy](https://github.com/citylearn-project/CityLearn/security/policy): report a vulnerability in private.
- [Project meetings](https://zoom-lfx.platform.linuxfoundation.org/meetings/citylearn): the calendar of the meetings, which are open to everyone, and how to join.
- [Mailing list](https://lists.lfenergy.org/g/citylearn-discussion): the list of the project at LF Energy.
- [Release notes](https://www.citylearn.net/guides/releases.html): what changed in each version.

## Cite CityLearn

If you use CityLearn in your work, cite the paper given under [Cite CityLearn](https://www.citylearn.net/#cite-citylearn), or use the "Cite this repository" button of GitHub. [Publications and applications](https://www.citylearn.net/publications.html) lists the studies that use it.

## License

The code is distributed under the [MIT license](https://github.com/citylearn-project/CityLearn/blob/master/LICENSE), and the documentation under [Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/).
