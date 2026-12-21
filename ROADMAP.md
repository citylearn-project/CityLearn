# Roadmap

This roadmap states what the CityLearn project intends to do in 2027, and what is
out of its scope. The Technical Steering Committee reviews it twice a year.
Each item has a GitHub issue, or will have one before the work starts, where anyone
can comment or offer to help.

CityLearn is an open-source Gymnasium environment for the control of buildings,
electric vehicles and energy communities. Researchers use it to train and compare
controllers, and utilities and aggregators use it to estimate the flexibility of
building portfolios.

## Plan for 2027

| Theme | What the project intends to do | Tracking |
|---|---|---|
| Standard interfaces | Keep Gymnasium for single-agent control and make the PettingZoo Parallel API the native multi-agent interface in CityLearn 4.0. | [#562](https://github.com/citylearn-project/CityLearn/issues/562) |
| Faster training | Run several environments in one process on the CPU, with shared input data, so that training on large communities takes less time. | [#485](https://github.com/citylearn-project/CityLearn/issues/485) |
| Datasets | Release a dataset generator that builds a synthetic CityLearn dataset from documented real data, and publish curated datasets on the website. | [#407](https://github.com/citylearn-project/CityLearn/issues/407) |
| Benchmarks | Publish versioned benchmark tasks with an evaluation protocol and reference results. Bring back the CityLearn Challenge and publish the tasks of each edition as reusable benchmarks. | [#485](https://github.com/citylearn-project/CityLearn/issues/485) |
| Usability | Let users set up an experiment and compare scenarios visually, for example a community with and without PV or a battery. | To open |
| Education | Publish a CityLearn education pack for courses on energy systems and reinforcement learning. | To open |
| Co-simulation | Extend the coupling with SUMO for electric mobility and connect other open-source simulators where they add value, such as a distribution-network power flow. | [#485](https://github.com/citylearn-project/CityLearn/issues/485) |
| Project health | Keep the OpenSSF Best Practices badge at the Passing level and prepare the Silver level. Complete the LF Energy requirements for the Early Adoption stage. | [#575](https://github.com/citylearn-project/CityLearn/issues/575), [#576](https://github.com/citylearn-project/CityLearn/issues/576), [#577](https://github.com/citylearn-project/CityLearn/issues/577) |

The order of the table is the order of priority. Standard interfaces, datasets and
benchmarks come first, because other projects and studies depend on them.

## Out of scope

CityLearn is a simulation environment. The project does not intend to:

- **Operate real equipment.** Running a controller on real devices stays with
  the user's own tools.
- **Maintain a library of control algorithms.** The bundled controllers are
  references for comparison, and users bring their own algorithms.
- **Distribute private data.** Bundled datasets contain only data that can be
  published under an open licence.

## Community growth

The project has three committers from two organisations. In the twelve
months to December 2026, eleven people opened pull requests, and the package had
about 4,000 downloads a month from PyPI. The project intends to:

1. **Make the first contribution easier.** Keep the Getting help page, the issue
   templates and the contributing guide current, and label issues that suit a
   first contribution.
2. **Make the path to committer visible.** [GOVERNANCE.md](GOVERNANCE.md) states
   how a contributor becomes a committer. The committers invite contributors with
   sustained contributions.
3. **Reach new users.** The benchmarks, the CityLearn Challenge and the education
   pack bring CityLearn to researchers, students and lecturers who do not use it
   yet.
4. **Meet in the open.** Hold the project meetings on the LF Energy calendar and
   publish their notes.

The project measures this growth by the number of contributors, committers and
organisations that take part, and reports it to LF Energy each year.
