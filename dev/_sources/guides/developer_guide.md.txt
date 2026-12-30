# Developer guide

This guide is for contributors who change the code, the datasets or the
documentation of CityLearn. It gives every check with its command, the coding
rules and the steps to build the documentation. The
[contributing guide](https://github.com/citylearn-project/CityLearn/blob/master/CONTRIBUTING.md)
explains the process around them: how to propose a change, what a pull request
needs and how it is reviewed.

## Set up

The contributing guide gives the commands that
[set up the development environment](https://github.com/citylearn-project/CityLearn/blob/master/CONTRIBUTING.md#set-up-the-development-environment)
in `.venv`. The commands in this guide assume that the environment is active.

`requirements.txt` and `test_requirements.txt` install everything that the
tests need, including PyTorch, scikit-learn, Stable Baselines3 and pyarrow. To
run the tests in several processes, add `-n` and their number
(`python -m pytest -q -n 4 --dist loadfile`); each process needs its own memory.
A few tools are installed only when you need them:

| To | Install |
|---|---|
| Run the example notebooks | `python -m pip install nbclient nbformat ipykernel`, and `"ray[rllib]"` for the RLlib tutorial |
| Run the tests of the RLlib wrappers | `python -m pip install "ray[rllib]"` (`tests/test_rllib_wrappers.py` skips without it) |
| Run the example with the traffic simulator SUMO (Simulation of Urban MObility) | `python -m pip install -e ".[sumo]" eclipse-sumo` (its test in `tests/test_documentation_examples.py` skips without it) |
| Build the package | `python -m pip install build twine` |
| Build the documentation | `python -m pip install -r docs/requirements.txt` |

## Run the checks

| Check | Command |
|---|---|
| Fast tests of one component (about one minute) | `python -m pytest -q tests/unit` |
| Full test suite (several minutes) | `python -m pytest -q` |
| Linter, with the rules in `pyproject.toml` | `python -m ruff check citylearn tests scripts/manual scripts/ci` |
| Whitespace errors in the changes that are not staged yet | `git diff --check` |
| Example notebooks | `python scripts/ci/run_notebooks.py` |
| Simulation audits | `python scripts/audit/run_full_audit.py --strict --output-dir audit-output` |
| Coverage report | `python -m pytest -q --cov=citylearn --cov-report=term` |

A small fix needs the test file of the code that you changed, the fast tests,
the linter and the whitespace check. A larger change needs the full suite, and
a change to the simulator also needs the simulation audits. Git ignores the
`audit-output` folder.

`pytest.ini` sets a timeout of 600 s for each test, so a test that hangs fails
early. The slowest tests take about two minutes.

## Checks by type of change

The automatic checks compare the documentation, the schemas and the versioned
settings with the code. When a change touches one of the areas below, update the
files in the second column and run the command before you push.

| If the change touches | Update | Run |
|---|---|---|
| A schema key or attribute | `INVENTORY` in `tests/test_schema_reference.py`, `docs/schema_reference.md`, `examples/schema_full_reference.json` and `docs/schema_full_reference.md` | `python -m pytest -q tests/test_schema_reference.py` |
| A versioned setting | Parse it with `citylearn.internal.versions.parse_version()` and register it in `tests/test_versioned_settings.py` | `python -m pytest -q tests/test_versioned_settings.py` |
| Simulated results or KPIs on a bundled dataset | Keep the earlier behaviour available through a versioned setting, and write the upgrade note in the pull request description; maintainers add it to `docs/migration.md` | `python scripts/audit/run_full_audit.py --strict --output-dir audit-output` |
| The physics, the KPIs, a bundled dataset or the entity interface | The tests of that area | `python scripts/audit/run_full_audit.py --strict --output-dir audit-output` |
| A new or renamed KPI | `citylearn/misc/kpi_catalogue.yml`, then run `python scripts/docs/kpi_catalogue.py`, which writes the generated page `docs/KPI_V2_TREE.md`. Raise `KPI_DEFINITION_VERSION` in `citylearn/internal/provenance.py`, update `tests/test_provenance_runtime.py` and `docs/kpis_reference.md`, and write the upgrade note in the pull request description | `python -m pytest -q tests/test_kpi_catalogue.py tests/test_provenance_runtime.py` |
| A public top-level export | `tests/test_public_api_exports.py` | `python -m pytest -q tests/test_public_api_exports.py` |
| Numeric code in the physics or the runtime | Nothing more | `python -m pytest -q tests/test_numpy_version_independence.py tests/test_numeric_config_hygiene.py` |
| A guide in `docs/*.md` or an example in the documentation | Nothing more | `python -m pytest -q tests/test_documentation_examples.py` |
| An example notebook in `examples/` | Keep the episodes short and commit the notebook without saved outputs | `python scripts/ci/run_notebooks.py` |

## What the automatic checks run

Every pull request runs the **CI** workflow (`.github/workflows/run_tests.yml`).
All of its jobs must pass before a pull request is merged. What runs depends on
the change:

- **Only the documentation:** `lint`, `documentation-tests` and `notebooks`. The
  documentation is what `scripts/ci/change_scope.py` lists: mainly `docs/`,
  `examples/` and the Markdown files at the root.
- **Anything else:** every job except `documentation-tests`.

Every push to `master` runs all the tests, whatever the change.

| Job | What it does |
|---|---|
| `lint` | Ruff, with the rules in `pyproject.toml`. |
| `documentation-tests` | The tests that read the documentation, on one Python version. |
| `test` | The full test suite on Python 3.10 to 3.14 with NumPy 2, and on Python 3.10 with NumPy 1. Each job also installs the built package and runs an export with it, and the job on Python 3.10 with NumPy 2 runs the [performance check](#measure-performance). |
| `test-windows` | A subset of the tests on Windows. |
| `notebooks` | Runs the example notebooks. |
| `install` | Builds the package, installs it on macOS and Windows and runs a short simulation with an export. |
| `audit` | The simulation audits, as three parallel jobs: physics, datasets, and entity contract with refactor parity. `runtime-audits` requires all three. |

Every pull request also runs the **Sphinx build** workflow, which builds the
website and checks its internal links. Three workflows run once a week: the
coverage report, the check of the external links of the documentation, and the
tests of the pipeline that builds datasets from end-use load profiles.

## Build and check the documentation

The guides are the Markdown files in `docs/`. When the website is built, a
Sphinx extension copies them into `docs/source/guides/`, so do not edit that
folder. The other pages are the reStructuredText files in `docs/source/`.

```console
python -m pip install -r docs/requirements.txt
sphinx-apidoc citylearn citylearn/internal -o docs/source/api -e -M
sphinx-build -b html docs/source docs/build/html
python scripts/ci/check_docs.py docs/build/html
python -m pytest -q tests/test_documentation_examples.py
```

Open `docs/build/html/index.html` to read the result. Three things to know:

- **Run `sphinx-build`, not `python -m sphinx`.** The page of the command-line
  interface is generated only under that command.
- **The notebook pages need [Pandoc](https://pandoc.org/installing.html).**
  Without it, the build reports those pages as errors and builds the rest.
- **The notebooks are stored without outputs.** The website workflow runs them
  before the build, so the published pages show their results. To see the same
  locally, run `python scripts/ci/run_notebooks.py --output-dir examples` before
  the build, and discard the changes afterwards with `git checkout examples`.

Every example in the documentation is tested, in
`tests/test_documentation_examples.py`. When you add an example, add its test.

## Code style

New and changed code follows these conventions, including in files where older
code does not. Ruff enforces part of them (the rules in `pyproject.toml`), and
the reviewer checks the rest.

| Topic | Convention |
|---|---|
| Names | `snake_case` for functions and variables, `PascalCase` for classes, and a leading underscore for private helpers. Choose a name that says what the value is, not how it is computed. |
| Units | A physical quantity carries its unit as a suffix of the name (`_kwh`, `_kw`, `_eur`, `_ratio`) or states it in the docstring. The [data and unit contract](data_unit_contract.md) gives the unit of each kind of series. |
| Type hints | Annotate the arguments and the return value of every public function and method. |
| Docstrings | Every public class, function and method has a docstring in the NumPy style (`Parameters`, `Returns`, `Raises`). It says what the code does, the unit and the default of each argument, and what the result contains. |
| Comments | A comment explains why the code is as it is. Do not describe what the next line does, and do not leave code that is commented out. |
| Errors | Check inputs and configuration where they enter the code, and raise an explicit exception (`ValueError` for an invalid value) whose message names the setting and the value. Do not use `assert` for this check, do not catch an exception without naming its type, and do not hide an error. |
| Messages | Use the logger of the module (`logging.getLogger(__name__)`) for messages and `warnings.warn` for deprecations. Do not use `print` in the package. |
| Strings | Use f-strings, and the quote style of the file that you edit. |
| Layout | One statement on each line, lines of 120 characters or fewer, and imports at the top of the file in three groups: standard library, third-party packages, `citylearn`. |
| License header | Every Python file starts with `# SPDX-License-Identifier: MIT` and `# Copyright Contributors to the CityLearn Project`, after the `#!` line if there is one. The files in `examples/` are the exception, because the README and the website show them in full. `tests/test_license_headers.py` checks it. |
| Simplicity | Prefer a short function with one purpose to a long one, and plain code to a clever expression. Remove code that nothing uses. |
| Tests | Name a test after the behaviour that it checks (`test_battery_rejects_negative_capacity`), and check one behaviour in each test. |

**The automatic checks always pass.** A change is merged only when every check
is green. Do not skip, disable or loosen a check or a test to get a change
through. When a lint rule does not apply to a line, silence it on that line with
the rule and the reason (`# noqa: S301 - trusted file, see the security policy`),
never for a whole file or without a reason. New code adds no lint finding, and
the set of enforced rules grows over time.

### Guides

Write the guides in one style, so that they read as a whole. The style applies to both the Markdown guides in `docs/` and the reStructuredText pages in `docs/source/`.

| Topic | Convention |
|---|---|
| Headings | Use sentence case: capitalise only the first word and proper nouns ("Photovoltaics and batteries", not "Photovoltaics And Batteries"). |
| Names | Use one name for each concept, the one in the [glossary](https://www.citylearn.net/glossary.html). |
| Sentences | Write short sentences in the present tense, addressed to the reader ("Set the charger's source", not "The charger's source should be set"). |
| Opening | Open each guide with one paragraph that says what it covers and who it is for. |
| Voice | Write in plain English for a reader who has not read the source code. Spell out an acronym the first time it appears on a page, for example "state of charge (SOC)". Do not use contractions: write "do not", not "don't". |
| Terms | In normal sentences, use the words "community", "building" or "member". Only use the word "district" inside code names and KPI names, for example `district_cost_total_control_eur`. |
| Units and numbers | Give the unit and the default value of every setting. The [data and unit contract](data_unit_contract.md) says which units to use. If a guide shows example numbers or a printed table, they must come from a tested script in the `examples/` folder, checked by `tests/test_documentation_examples.py`. |
| Links and ending | If a full table of options already exists in [schema_reference.md](schema_reference.md) or [kpis_reference.md](kpis_reference.md), link to it instead of copying it. End each guide with a short `## Next` or `## See also` section that points to the page to read next. |

## Development rules

These rules apply to every change, together with
[what every pull request needs](https://github.com/citylearn-project/CityLearn/blob/master/CONTRIBUTING.md#what-every-pull-request-needs)
in the contributing guide.

| Rule | Reason |
|---|---|
| Keep results on the bundled datasets, or keep the earlier behaviour available through a versioned setting. | Published studies must stay reproducible with a newer release. |
| Target Python 3.10: avoid syntax that needs Python 3.11 or newer. Follow the `ruff` rules in `pyproject.toml`, and leave unrelated lines as they are. | Python 3.10 is the oldest supported version, and a focused diff is quicker to review. |
| Keep results equal on NumPy 1.26 and NumPy 2.x. Use `as_float()` and `clip_scalar()` from `citylearn/internal/scalars.py` in the physics and the runtime, and reject non-finite values or invalid configuration with an explicit `ValueError`. | `float32` and Python scalars drift apart between NumPy versions (`tests/test_numpy_version_independence.py`, `tests/test_numeric_config_hygiene.py`). |
| Keep `import citylearn` working without `torch`, `scikit-learn`, `pyarrow`, `ray` or `stable-baselines3`: import them lazily and raise through `citylearn.internal.optional_dependencies.missing_dependency()`. | The core installation needs none of them. |
| Do not reconfigure global logging, warnings or random number generators when `citylearn` is imported. | The package runs inside the programs of its users. |
| Treat the modules under `citylearn/internal/` as private, and update `tests/test_public_api_exports.py` when you add a public top-level export. | The public API stays explicit. |
| Do not edit or reformat files under `data/datasets/` or `tests/data/` unless the change requires it. | Experiment manifests hash those files with SHA-256, and `.gitattributes` keeps their line endings identical on every platform. |
| Document a schema or API change in the same pull request. | Controllers and datasets depend on what the documentation says. |
| Register new schema keys and versioned settings in their tests. | `tests/test_schema_reference.py` and `tests/test_versioned_settings.py` fail when the code and the documentation disagree. |
| Leave `docs/releases.md` and `docs/migration.md` to the maintainers. | They compile the release notes and the upgrade notes when they prepare a release, which prevents conflicts between open pull requests. |
| Add tests for new physics or observations. | Sub-hourly and entity behaviour are easy to break without noticing. |
| Add observations; do not rename or remove them. | Trained controllers and wrappers depend on the existing names. |
| Run the simulation audits before a release. | They catch changes in results that the unit tests do not see. |

## Measure performance

```console
python scripts/manual/bench_runtime.py --seconds 5 60 --render-modes none end --episode-steps 1200
python scripts/audit/profile_step_breakdown.py --episode-steps 300 --seconds 60 --agent rbc --interface flat --render-mode none --no-write --table-limit 14
python scripts/audit/profile_lifecycle.py --episode-steps 300 --seconds 60 --skip-exports --no-write
```

The first command measures how fast a simulation runs. The second shows where
the time of a step goes, and the third shows the time of the reset, the
evaluation of the KPIs and the exports. Remove `--skip-exports` to time the CSV
exports as well.

To time your own code, pass `debug_timing=True` to `CityLearnEnv` and read the
keys that it adds to `info`, such as `apply_actions_time`,
`next_observations_time` and `step_total_time`.

The automatic checks also run a performance check:

```console
python scripts/ci/perf_smoke.py --require-baseline
```

It times five cases and compares them with `scripts/ci/perf_baseline.json`. The
limits are loose, so it catches only a large slowdown. The `construction_15s`
case needs about 6 GB of memory; `--cases` limits a run to some of the cases.
The committers record the baseline again at each release, as
[Publishing a release](publishing.md) describes.

The scripts in `scripts/manual/` are run by hand, and pytest does not collect
them.

## Portable experiment evidence

An export of CityLearn records a hash of every input file, so that two runs can
prove that they used the same data. This section explains what keeps those
hashes equal on every platform.

**Line endings.** `.gitattributes` makes every checkout byte-identical to the
repository: text files use LF, and files under `data/` and `tests/data/` are
never converted, even with the default `core.autocrlf=true` of Git for Windows.
Experiment manifests hash these files, so the hashes agree on all platforms.

A checkout made before `.gitattributes` existed may still hold CRLF copies, and
`git status` lists the converted data files as modified. Make a fresh clone and
set it up as in [Set up](#set-up). The clone applies the new checkout rules and
leaves the existing working copy, including uncommitted changes, untouched. The
dataset cache keys local copies by the content of their files, so the copies
made from the old checkout are no longer read; clear the cache to free the space
they take:

```console
git clone https://github.com/citylearn-project/CityLearn.git
python -c "from citylearn.data import DataSet; DataSet().clear_cache()"
```

**File paths.** A manifest records each input file by its path below the dataset
root, with `/` separators, so a moved or copied dataset keeps its evidence.

- On Windows, where `\` and `/` are both separators and file names ignore case,
  a reference that differs from the path of the file only in separators or case
  records the spelling on disk. With the dataset root `C:\data\demo` and the
  file `C:\data\demo\sub\weather.csv`, the references `sub\Weather.csv`,
  `SUB/weather.csv` and `C:\Data\Demo\sub\WEATHER.csv` all record
  `sub/weather.csv`.
- Other spellings of an input file keep their text, with `/` for `\` on
  Windows: `.` or `..` components, repeated separators, links, 8.3 short names
  and files outside the dataset root.
- Strings that are not hashed input files (see `FILE_TYPES` in
  `citylearn/internal/temporal.py`) keep their text without the dataset root.
- On Linux and macOS every reference keeps its text, without the dataset root.
  macOS file names ignore case by default, but the evidence does not.

If two runs spell one file in ways that are not normalised, the comparison
reports `incompatible` rather than a pair.

## Next

[Architecture](architecture.md): the parts of CityLearn, its main classes and
what happens in one time step.
