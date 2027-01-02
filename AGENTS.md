# Agent guidelines for CityLearn

This file gives a coding agent the context that it needs to work in this
repository: what the project is, where things are, how to check a change, which
rules protect the users, how to keep the documentation current and when to stop
and ask. People follow
[CONTRIBUTING.md](CONTRIBUTING.md), and the rules are the same for people and
agents.

## What CityLearn is

CityLearn is a Gymnasium environment that simulates energy communities:
buildings, PV, batteries, electric vehicles and flexible loads, with controllers
and KPIs. The public API is `CityLearnEnv` in `citylearn/citylearn.py`, and the
command line is `citylearn` (`citylearn/__main__.py`).

Researchers publish results that they obtained with CityLearn. A newer release
must reproduce those results, so a change that alters a number on a bundled
dataset (a dataset under `data/datasets/`) is a breaking change, even when the
new number is more correct.

## Read first

1. [CONTRIBUTING.md](CONTRIBUTING.md): the contribution process and what every
   pull request needs.
2. [docs/developer_guide.md](docs/developer_guide.md): the
   [checks by type of change](docs/developer_guide.md#checks-by-type-of-change)
   and the reason for each [development rule](docs/developer_guide.md#development-rules).
3. [docs/architecture.md](docs/architecture.md): the main parts of CityLearn,
   its main classes and what happens in one time step.
4. The code, the tests and the guide of the area that you change. The table
   under [Where things are](#where-things-are) names them.

## Where things are

| Path | Content |
|---|---|
| `citylearn/` | The package. The modules at the top level are public. |
| `citylearn/internal/` | Private service modules. They are not a stable API. |
| `data/datasets/` | The bundled datasets. Experiment manifests hash these files. |
| `tests/` | The test suite. `tests/unit/` is the fast subset and `tests/data/` holds fixtures. |
| `scripts/audit/` | The simulation audits that CI runs, and their snapshots. |
| `scripts/ci/` | The other checks that CI runs. |
| `scripts/docs/` | The generators of documentation pages. |
| `scripts/manual/` | Benchmarks and demonstrations. Pytest does not collect them. |
| `docs/*.md` | The guides. They are the source of the website pages. |
| `docs/source/` | The Sphinx site: the `.rst` pages, `conf.py` and the extension in `docs/source/_ext/`. |
| `examples/` | Example scripts and notebooks. Notebooks are committed without outputs. |
| `.github/` | The workflows and the issue and pull request templates. |

| Area | Code | Tests | Guide |
|---|---|---|---|
| Environment and episode loop | `citylearn/citylearn.py`, `citylearn/internal/runtime.py` | `tests/unit/` | `docs/running_simulations.md` |
| Buildings | `citylearn/building.py`, `citylearn/internal/building_ops.py` | `tests/unit/` | `docs/feature_heating_cooling.md` |
| Batteries and other devices | `citylearn/energy_model.py` | `tests/unit/test_battery.py`, `tests/test_battery_*.py` | `docs/feature_batteries.md` |
| Electric vehicles and chargers | `citylearn/electric_vehicle.py`, `citylearn/electric_vehicle_charger.py` | `tests/unit/test_electric_vehicle_charger.py`, `tests/test_ev_*.py` | `docs/feature_electric_vehicles.md` |
| Schemas and loading | `citylearn/internal/loading.py` | `tests/test_schema_reference.py` | `docs/schema_reference.md` |
| Observations, actions and interfaces | `citylearn/internal/entity_interface.py`, `citylearn/internal/observation_contract.py` | `tests/test_entity_interface_contract.py` | `docs/observations_reference.md`, `docs/actions_reference.md`, `docs/interfaces_flat_entity.md` |
| KPIs | `citylearn/internal/kpi.py`, `citylearn/misc/kpi_catalogue.yml` | `tests/test_kpi_catalogue.py` | `docs/kpis_reference.md` |
| Rewards and controllers | `citylearn/reward_function.py`, `citylearn/agents/` | `tests/unit/` | `docs/baselines.md` |
| Versioned settings | `citylearn/internal/versions.py`, `citylearn/internal/physics_version.py` | `tests/test_versioned_settings.py` | `docs/migration.md` |
| Datasets | `citylearn/data.py`, `data/datasets/` | `tests/test_dataset_*.py` | `docs/dataset_reference.md` |

Most tests sit directly in `tests/`, so search the test names for the module or
the feature (`grep -rl "Battery" tests`).

## Set up and run

Use the virtual environment in `.venv` when it exists. Call its interpreter
directly, because many agents start a new shell for each command:

```console
.venv/bin/python -m pytest -q tests/unit/test_battery.py          # one file
.venv/bin/python -m pytest -q tests/unit/test_battery.py -k soc   # the tests that match a name
.venv/bin/python -m pytest -q tests/unit                          # the fast subset, about one minute
.venv/bin/python -m pytest -q                                     # the full suite, several minutes
.venv/bin/python -m ruff check citylearn tests scripts/manual scripts/ci
git diff --check
```

On Windows the interpreter is `.venv\Scripts\python`. When `.venv` does not
exist, create it. Install the CPU-only PyTorch first unless the machine has a
GPU:

```console
python -m venv .venv
.venv/bin/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m pip install -r requirements.txt -r test_requirements.txt
.venv/bin/python -m pip install -e .
```

The tests need no network: `tests/conftest.py` makes them load the bundled
datasets.

## How to work

1. **Read before you change.** Read the code, its tests and its guide. Confirm
   that the task describes the code as it is: that the bug reproduces, and that
   the feature does not exist already.
2. **Make the smallest change that solves the task.** Keep to one topic. Do not
   reformat, rename or refactor code that the task does not need.
3. **Write the test first for a bug.** The test fails without the fix and passes
   with it.
4. **Update the documentation in the same change.** See
   [Documentation](#documentation).
5. **Check the result yourself** before you report it. State the commands that
   you ran and their results, and name any check that you could not run.

## When to stop and ask

Stop, report what you found and ask the human contributor before you continue
when:

- **A result would change.** A result changes when a value of `evaluate_v2()`,
  an observation, a reward or an audit snapshot differs on a bundled dataset,
  even by a rounding error and even inside the tolerance of an audit. Show the
  difference. Add a versioned setting only after the contributor agrees.
- **The change is a larger change** in the sense of CONTRIBUTING.md: a new
  feature, or a change to the physics, the KPIs, the public API, a schema or a
  bundled dataset. Ask for the issue that agreed on it.
- **The change needs a new dependency.**
- **The premise of the task is false.** The bug does not reproduce, or the
  feature exists already.
- **A test fails and you do not understand why**, or a test failed before your
  change. Never weaken, skip or delete a test to make a change pass.

## Changes of scope

A new domain, a new module or another large addition to what CityLearn simulates
has to fit the [roadmap](ROADMAP.md) of the project, and the maintainers decide that. You can
start the work when the contributor asks for it. Tell the contributor at once,
before you write much code, that:

- the maintainers have to discuss a change of this size before it can be merged;
- the way to start that discussion is a feature request that describes the idea
  and what it would add;
- a pull request of this kind that was not discussed may be declined.

Then continue as the contributor decides.

## Defects that you find

When you find a defect outside your task, the contributor decides what to do
about it.

1. **Record a minimal reproduction:** the shortest code, schema or command that
   shows the defect, on a bundled dataset where possible.
2. **Keep unrelated changes out of the active branch**, including the
   reproduction and any fix.
3. **Report the defect to the contributor** with the reproduction.
4. **Suggest opening an issue** if no existing one describes the defect, and
   possibly a separate pull request. Prepare them only after the contributor
   confirms. A fix that is a larger change in the sense of CONTRIBUTING.md also
   waits until a maintainer has agreed to it in the issue.

Never report a security vulnerability in a public issue or pull request. Tell
the contributor, who reports it privately as the [security policy](SECURITY.md)
describes.

The same steps apply to a defect in a dependency, with the contributing guide
and the security policy of that project.

## Documentation

The documentation is the most important part of a change for the people who use
CityLearn, and the project treats an undocumented change as unfinished.

- **Update the documentation in the same change as the code.** Find every page
  that describes what you changed: the guide of the area, the reference pages
  (`docs/schema_reference.md`, `docs/kpis_reference.md`,
  `docs/observations_reference.md`, `docs/actions_reference.md`), the examples
  in `examples/` and the docstrings.
- **Search for what your change made false.** A renamed option, a new default or
  a changed unit is often described in several guides
  (`grep -rn "the_old_name" docs README.md examples`).
- **Document every new option** where a user looks for it: what it does, its
  default, its unit and an example.
- **Write for a user who does not know the code.** Use plain English, explain
  each term when it first appears, and give the unit of every quantity.
- **Run the documentation tests** (`tests/test_documentation_examples.py`),
  which execute the examples of the guides.
- **Say in your report which pages you updated**, or that you found none that
  describe the change.

## Code style

New and changed code follows the
[code style](docs/developer_guide.md#code-style) of the project, including in
files where older code does not. In short:

- **License header.** A new Python file starts with
  `# SPDX-License-Identifier: MIT` and
  `# Copyright Contributors to the CityLearn Project`, as the existing files
  do. The files in `examples/` have none.
- **Names** say what the value is, in `snake_case`, and a physical quantity
  carries its unit (`_kwh`, `_kw`, `_eur`, `_ratio`).
- **Public functions** have type hints and a NumPy-style docstring that gives
  the unit and the default of each argument.
- **Comments** explain why. Do not narrate the code, and do not leave code that
  is commented out or notes about your own work.
- **Errors** are explicit: validate inputs where they enter, raise `ValueError`
  with a message that names the setting and the value, never `assert`, never a
  bare `except`, never a hidden error.
- **Messages** go through the logger of the module, not `print`.
- **Layout:** one statement on each line, 120 characters or fewer, imports at
  the top of the file.
- **Match the file** that you edit in everything else: quote style, ordering,
  idiom. Do not restyle code that the task does not touch.

**The automatic checks always pass.** Do not skip, disable or loosen a check or
a test. Silence a lint rule only on the line, with the rule and the reason
(`# noqa: S301 - trusted file, see the security policy`). Your change adds no
lint finding.

## Rules

| Rule | Detail |
|---|---|
| Keep results reproducible | Results on the bundled datasets stay the same. When the contributor agrees that a change must alter them, keep the earlier behaviour available through a versioned setting: parse it with `citylearn.internal.versions.parse_version()`, register it in `tests/test_versioned_settings.py`, and write the upgrade note in the pull request description; maintainers add it to `docs/migration.md`. |
| Add observations, do not rename or remove them | Trained controllers and wrappers depend on the existing names. |
| Keep NumPy 1.26 and NumPy 2.x equal | Use `as_float()` and `clip_scalar()` from `citylearn/internal/scalars.py` in the physics and the runtime. Reject non-finite values and invalid configuration with an explicit `ValueError`. |
| Keep the core import light | `import citylearn` works without `torch`, `scikit-learn`, `pyarrow`, `ray` or `stable-baselines3`. Import them lazily and raise through `citylearn.internal.optional_dependencies.missing_dependency()`. An import must not change global logging, warnings or random number generators. |
| Keep simulation and evaluation fast | Keep the performance of simulation and evaluation in mind in every change. Avoid redundant disk reads, repeated rebuilds and per-step overhead on hot paths. When a change touches loading, the episode loop, wrappers, export or KPIs, measure the runtime before and after it with the profiling or benchmark scripts in [Measure performance](docs/developer_guide.md#measure-performance). These scripts run without wrappers, so time `reset()` and `step()` of a changed wrapper yourself. |
| Keep the public API explicit | The modules under `citylearn/internal/` are private. Update `tests/test_public_api_exports.py` when you add a public top-level export. |
| Read internal state in tests through one module | When a test needs state that CityLearn does not expose, add or use a helper in `tests/private_access.py`. |
| Target Python 3.10 | Do not use syntax that needs Python 3.11 or newer. |
| Leave data files alone | Do not edit or reformat files under `data/datasets/` or `tests/data/` unless the task requires it. |
| Leave generated files alone | `docs/KPI_V2_TREE.md` is written by `python scripts/docs/kpi_catalogue.py`. The folders `docs/source/guides/`, `docs/source/api/` and `docs/build/` are build output, and Git ignores them. Do not update the audit snapshots (`--update-snapshots`) unless the contributor asked for it. |
| Leave the release notes alone | Do not edit `docs/releases.md` or `docs/migration.md`. Maintainers compile them when they prepare a release, from the pull request descriptions. |
| Keep the documentation current, in English | A change is complete only when every page that describes it is up to date. The guides in `docs/*.md` are the reference text. |

## Check your work

Always run the linter, the whitespace check and the test files of the code that
you changed. Then:

- **A small fix that leaves results as they are:** run `tests/unit`.
- **A change to the simulator:** run the full suite and the simulation audits,
  `.venv/bin/python scripts/audit/run_full_audit.py --strict --output-dir audit-output`.

Then find the change in
[checks by type of change](docs/developer_guide.md#checks-by-type-of-change).
These are the entries that agents miss most often:

| Change | Update | Run |
|---|---|---|
| A schema key or attribute | The loader, `INVENTORY` in `tests/test_schema_reference.py`, `docs/schema_reference.md`, `examples/schema_full_reference.json` and `docs/schema_full_reference.md` | `tests/test_schema_reference.py` |
| A KPI name, unit or description | `citylearn/misc/kpi_catalogue.yml`, then run `python scripts/docs/kpi_catalogue.py`. The catalogue is runtime data: `evaluate_v2()` and the export manifests emit its units and descriptions. A new KPI, or a changed definition, also raises `KPI_DEFINITION_VERSION` in `citylearn/internal/provenance.py`. | `tests/test_kpi_catalogue.py`, `tests/test_provenance_runtime.py` |
| A guide or a documentation example | Nothing more | `tests/test_documentation_examples.py` |
| A path, a command or a section that this file names | This file | `tests/test_agent_guidelines.py` |

## Commits, pull requests and issues

- **The human contributor is responsible for the change**, and reviews and
  verifies it.
- **Commit, push, open a pull request or merge only when the contributor asked.**
- **Sign-off.** Add a `Signed-off-by` line (`git commit -s`) only when the
  contributor authorised it, and with the contributor's name. Do not add a line
  that credits a tool, such as `Co-authored-by`.
- **Titles.** Write commit subjects and pull request titles as
  `type(scope): summary` in the imperative, for example
  `fix(battery): clamp the state of charge`, and give the reason in the commit
  body. CONTRIBUTING.md lists the types and the form of issue titles.
- **One topic for each pull request, against `master`.**
- **Pull request description.** Use the three sections of
  `.github/pull_request_template.md`, in this order: "What this changes and
  why", "Does it change simulation results?" and "How you checked it", then the
  checklist. Leave the box about AI tools for the contributor to tick.
- **Issues.** When the contributor asks you to write an issue, use the sections
  of the matching template in `.github/ISSUE_TEMPLATE/`, put one problem or one
  request in it, and give it a title that is one plain sentence without a prefix
  in brackets. A question goes to GitHub Discussions, not to an issue. Propose
  one type label (`bug`, `enhancement` or `documentation`) and the label of the
  part that it concerns: `sim: buildings`, `sim: heat-pumps`, `sim: batteries`,
  `sim: evs`, `sim: electrical`,
  `sim: market`, `sim: robustness` or `sim: schema` for the simulation;
  `area: kpi`, `area: datasets`, `area: agents`, `area: performance`,
  `area: reproducibility`, `area: docs`, `area: ci` or `area: hygiene` for the
  rest; `area: physics` for physics that no `sim:` label covers. Create the
  issue on GitHub only when the contributor asked.
- **Write for human reviewers.** Keep handoff notes, temporary paths and working
  logs out of the pull request description, the commits and the code.
