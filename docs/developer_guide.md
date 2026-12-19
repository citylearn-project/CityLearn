# Developer Guide

Set up a development environment, run regression checks and profile the runtime.
For simulation-level checks and published measurements, start with
[Validation and performance](validation.md).

## Local Environment

The [contributing guide](https://github.com/citylearn-project/CityLearn/blob/master/CONTRIBUTING.md#set-up-the-development-environment)
gives the commands that create the environment in `.venv`. The commands in this
guide use that environment.

`test_requirements.txt` installs PyTorch and scikit-learn, which the tests of
LSTM thermal dynamics and of the SAC and MARLISA controllers need. Ray RLlib is
not a test dependency: the RLlib wrappers import it only when it is installed.

Optional dependencies:

| Feature | Command |
|---|---|
| Parquet datasets | `.venv/bin/pip install -e ".[parquet]"` |
| PV autosizing | `.venv/bin/pip install -e ".[pysam]"` |
| Parallel tests | `.venv/bin/pip install pytest-xdist` |
| Coverage report (`--cov=citylearn`) and the 600 s per-test timeout of `pytest.ini` | `.venv/bin/pip install pytest-cov pytest-timeout` (both are in `test_requirements.txt`) |
| Property-based energy-conservation tests | `.venv/bin/pip install hypothesis` (in `test_requirements.txt`; `tests/test_property_energy_conservation.py` skips without it) |
| Notebook checks | `.venv/bin/pip install nbclient nbformat ipykernel` |
| RLlib wrappers | `.venv/bin/pip install "ray[rllib]"` (tested with Ray 2.60.0; `tests/test_rllib_wrappers.py` skips without it) |
| Build checks | `.venv/bin/pip install build twine` |

## Portable experiment evidence

`.gitattributes` makes every checkout byte-identical to the repository: text
files use LF and files under `data/` and `tests/data/` are never converted, even
with Git for Windows' default `core.autocrlf=true`. Experiment manifests hash
these files, so the hashes then agree on all platforms. A checkout made before
`.gitattributes` existed may still hold CRLF copies; `git status` lists converted
data files as modified. Make a fresh clone and set it up as in
[Local Environment](#local-environment): the clone applies the new checkout
rules and leaves the existing working copy, including uncommitted changes,
untouched. The dataset cache keys local copies by the content of their files, so
copies made from the old checkout are not read; clear it to free the space they
take:

```console
git clone https://github.com/citylearn-project/CityLearn.git
python -c "from citylearn.data import DataSet; DataSet().clear_cache()"
```

Manifests record each input file by its path below the dataset root, with `/`
separators, so a moved or copied dataset keeps its evidence. On Windows, where
`\` and `/` are both separators and file names ignore case, a reference that
differs from the file's path only in separators or case records the file's
on-disk spelling: with the dataset root `C:\data\demo` and the file
`C:\data\demo\sub\weather.csv`, the references `sub\Weather.csv`,
`SUB/weather.csv` and `C:\Data\Demo\sub\WEATHER.csv` all record
`sub/weather.csv`. Other spellings of an input file keep their text, with `/`
for `\` on Windows: `.` or `..` components, repeated separators, links, 8.3
short names and files outside the dataset root. Strings that are not hashed
input files (see `FILE_TYPES` in `citylearn/internal/temporal.py`) keep their
text without the dataset root. On Linux and macOS every reference keeps its
text, without the dataset root; macOS file names ignore case by default, but the
evidence does not. If two runs spell one file in ways that are not normalised,
the comparison reports `incompatible` rather than a pair.

## Core Validation

| Check | Command |
|---|---|
| Fast subset (about one minute) | `.venv/bin/pytest -q tests/unit` |
| Full test suite (several minutes; `-n 4` with pytest-xdist) | `.venv/bin/pytest -q` |
| Schema, versioned-setting and documentation contracts | `.venv/bin/pytest -q tests/test_schema_reference.py tests/test_versioned_settings.py tests/test_documentation_examples.py` |
| Example notebooks | `.venv/bin/python scripts/ci/run_notebooks.py` |
| Lint (rules in `pyproject.toml`, as in CI) | `.venv/bin/python -m ruff check citylearn tests scripts/manual scripts/ci` |
| Entity contract audit | `.venv/bin/python scripts/audit/audit_entity_contract.py --strict` |
| Physics audit | `.venv/bin/python scripts/audit/audit_physics.py` |
| Diff whitespace check | `git diff --check` |

The physics audit intentionally exercises resolution conversion paths, so unit-conversion warnings can be expected when the audit fixture forces dataset/schema mismatches.

## Checks by type of change

The automatic checks compare the documentation, the schemas and the versioned
settings with the code. When a change touches one of the areas below, update the
files in the second column and run the command before you push.

| If the change touches | Update | Run |
|---|---|---|
| A schema key or attribute | `docs/schema_reference.md` and `tests/test_schema_reference.py` | `python -m pytest -q tests/test_schema_reference.py` |
| A versioned setting | Parse it with `citylearn.internal.versions.parse_version()` and register it in `tests/test_versioned_settings.py` | `python -m pytest -q tests/test_versioned_settings.py` |
| Simulated results or KPIs on a bundled dataset | Keep the earlier behaviour available through a versioned setting. Add a note under `## Unreleased` in `docs/migration.md`; when that heading does not exist, create it directly above the newest `## Upgrade from ...` section | `python scripts/audit/run_full_audit.py --strict --output-dir audit-output` |
| The physics, the KPIs, a bundled dataset or the entity interface | The tests of that area | `python scripts/audit/run_full_audit.py --strict --output-dir audit-output` |
| A new or renamed KPI | `citylearn/misc/kpi_catalogue.yml`, then run `python scripts/docs/kpi_catalogue.py`, which writes the generated page `docs/KPI_V2_TREE.md`. Raise `KPI_DEFINITION_VERSION` in `citylearn/internal/provenance.py`, update `tests/test_provenance_runtime.py` and `docs/kpis_reference.md`, and add a migration note | `python -m pytest -q tests/test_kpi_catalogue.py tests/test_provenance_runtime.py` |
| A public top-level export | `tests/test_public_api_exports.py` | `python -m pytest -q tests/test_public_api_exports.py` |
| Numeric code in the physics or the runtime | Nothing more | `python -m pytest -q tests/test_numpy_version_independence.py tests/test_numeric_config_hygiene.py` |
| A guide in `docs/*.md` or an example in the documentation | Nothing more | `python -m pytest -q tests/test_documentation_examples.py` |
| An example notebook in `examples/` | Keep the episodes short and commit the notebook without saved outputs | `python scripts/ci/run_notebooks.py` |

CI runs the simulation audits as three parallel jobs (`--audits physics`,
`--audits datasets` and `--audits entity_contract refactor_parity`) and requires
all three through the `runtime-audits` job.

`pytest.ini` sets a 600 s timeout for each test (`pytest-timeout`), so a test
that hangs fails early in CI; the slowest tests take about two minutes.
`python -m pytest -q --cov=citylearn --cov-report=term` prints the coverage
(`pytest-cov`). `tests/test_property_energy_conservation.py` uses `hypothesis`
to vary step lengths, physics and settlement versions, outages, phase limits,
topology events and actions on short episodes, and it checks the physics
invariants and independent energy, cash and carbon balances.

## Manual Simulation Scripts

Manual utility scripts live in `scripts/manual` and are excluded from default pytest collection.

```console
.venv/bin/python scripts/manual/demo_ev_rbc.py
.venv/bin/python scripts/manual/demo_ev_rbc_export_end.py
```

Runtime benchmark:

```console
.venv/bin/python scripts/manual/bench_runtime.py --seconds 5 60 --render-modes none end --episode-steps 1200
```

CI performance smoke check:

```console
.venv/bin/python scripts/ci/perf_smoke.py --require-baseline
```

It times the 2022 `plus_evs` dataset (flat, flat with end rendering and entity, 60 s step on hourly data),
`pt_rec_4` at its native step with `time_step_ratio_mode='reject'` and the physics invariant checks on, and the
construction of the whole 15 s Parquet electrical-service dataset. The gates are loose; the thresholds are the
script's defaults and `scripts/ci/perf_baseline.json` stores only measurements. CI writes the ratio of every
metric to its baseline to the job summary. Re-record the baseline once per release with `--write-baseline`;
`--cases` limits a run (or a re-recording) to some cases. Constructing the 15 s dataset needs about 6 GB of memory.

Step/component profiling:

```console
.venv/bin/python scripts/audit/profile_step_breakdown.py --episode-steps 300 --seconds 60 --agent rbc --interface flat --render-mode none --no-write --table-limit 14
```

Lifecycle and KPI/BAU profiling:

```console
.venv/bin/python scripts/audit/profile_lifecycle.py --episode-steps 300 --seconds 60 --skip-exports --no-write
```

Drop `--skip-exports` when the CSV export paths themselves need to be timed.

For ad hoc code, pass `debug_timing=True` to `CityLearnEnv` and inspect `info` keys such as `apply_actions_time`, `reward_observations_time`, `next_observations_time`, `terminal_export_time` and `step_total_time`.

## Internal Architecture

[Architecture](architecture.md) shows the main parts of CityLearn and what happens in one time step. Public APIs remain centered on `CityLearnEnv` and `Building`. Internal orchestration is split into service modules under `citylearn/internal`.

| Module | Responsibility |
|---|---|
| `loading.py` | Schema-driven loading and building assembly. |
| `runtime.py` | Episode runtime orchestration, `step`, action parsing, time progression and EV/charger association. |
| `building_ops.py` | Building observation/action orchestration. |
| `kpi.py` | KPI/evaluation pipeline. |
| `entity_interface.py` | Entity tables, edges, action specs and observation bundles. |

## Build and check the documentation

The canonical English guides are `docs/*.md`. The Sphinx extension copies them
into the generated `docs/source/guides/` directory at build time, preserving
cross-links and publishing the same text as the repository. Do not edit the
generated directory. The scorecard name list is generated from the runtime
selection. Historical releases appear under Project, not in the README.

```console
python -m pip install -r docs/requirements.txt
sphinx-apidoc citylearn -o docs/source/api -e -M
sphinx-build -b html docs/source docs/build/html
python scripts/ci/check_docs.py docs/build/html
python -m pytest -q tests/test_documentation_examples.py
```

Install Pandoc for the retained notebook tutorials. Use the `sphinx-build`
executable: the current CLI reference detects that executable when returning
its argument parser. Documentation examples are tested separately.

The notebooks in `examples/` are stored without outputs. The Sphinx workflow
executes them before the build (`python scripts/ci/run_notebooks.py --output-dir examples`,
which overwrites the sources in that checkout only) and runs
`check_docs.py --require-notebook-outputs`, so the published notebook pages show
the outputs of that run, including a short RL training run. To reproduce it
locally, run these two commands and discard the changes in `examples/` afterwards
(`git checkout examples`). Without the execution step the pages show the code only.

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
| Keep schema/API changes documented in the same change. | Algorithms and datasets depend on explicit contracts. |
| Register new schema keys and versioned settings in the contract tests. | `tests/test_schema_reference.py`, `tests/test_versioned_settings.py`, and the guides prevent silent drift. |
| Leave `docs/releases.md` to maintainers. | Release notes are compiled at release time, avoiding merge conflicts across pull requests. |
| Add tests for new physics or observations. | Sub-hourly and entity behavior are easy to regress silently. |
| Prefer additive observations in patch releases. | Avoid breaking trained algorithms and wrappers. |
| Run audits before tagging. | They catch contract drift outside normal unit tests. |

## Verification and internal modules in 3.1

Run `python scripts/audit/run_full_audit.py --strict --output-dir /tmp/citylearn-audit`
to verify physics, entity contracts, official datasets and six fixed-command
reference trajectories. Missing dependencies/scripts, child failures and reference
drift fail verification; ordinary runs do not rewrite snapshots. Algorithm audits
remain explicit opt-in tools. Reference tests generate small temporary cases from
existing fixtures; no SoftCPS production datasets are included.

CI runs the physics audit, the official dataset audit, and the entity contract and
refactor parity audits as three parallel jobs (`audit (physics)`, `audit (datasets)`,
`audit (entity-contract-and-refactor-parity)`), each with `--strict` and its own
`--audits` selection. Each job uploads its JSON evidence as
`citylearn-runtime-audits-<name>`, and the `runtime-audits` job fails unless all
three pass.

Public facades delegate to focused internal modules for energy/equipment/service/
community KPIs, entity observation/layout preparation, loading inputs/components
and robustness contracts/auditing. Electrical-service allocation is shared by
control and runtime. Public imports, executable examples and the official registry
retain CityLearn identity; internal modules are not stable extension APIs.

### Evaluation progress

`env.evaluate_v2(progress_callback=callback)` optionally reports scalar stage events
without adding timings to the KPI table or its attributes. Each event includes a
sequence number, stage, status and elapsed seconds. Member stages and their equipment
families also include the member ID, index and total. Completed/failed stages include
the stage duration. Observers receive fresh dictionaries; they must avoid slow I/O
and must not mutate the environment. A failing observer is logged and disabled;
actual evaluation errors still propagate with failed-stage events.

The long-run auditor writes `phase` in `summary.json`, the latest KPI stage in
`evaluation-progress.json` and the event history in `evaluation-progress.jsonl`.
It distinguishes loading, dispatch, final evaluation, KPI export, reconciliation
and evidence export. `kpi_evaluation_seconds` excludes export/reconciliation;
`final_kpi_and_export_seconds` retains its existing combined meaning. Progress is
reported at stage boundaries, so a long individual family may stay active for some
time. The exception is the BAU sidecar (stage `business_as_usual_sidecar`, with
`sidecar_purpose` `'ev_charging'` for the baseline EV charging or `'reference'`
for the BAU rows), which also reports about twenty `running` events with its
`time_step` and `target_time_step`. No background thread or per-step callback is
installed by KPI reporting.

### Market settlement history

The internal settlement history stores binary64 numeric columns and member IDs,
with offsets for each executed interval. No rows are sampled or rounded. Indexing,
slicing and iteration expose ordinary per-step lists of dictionaries as detached
snapshots; assign an edited step back to persist it. Use a slice to read a window
or iterate to stream the history, rather than materializing an entire long run.
The current-step settlement and export schemas are unchanged. Legacy rows with
additional/missing fields are retained in full. Market KPI totals are accumulated
in chronological order and rebuilt after historical edits. Reset clears both
history and totals.

### Robustness application journal

The sparse robustness journal retains every recorded application and its order.
Completed steps use integer references to shared descriptions; the current step
keeps writable sets for identical deduplication. Summaries accumulate completed
steps and handle unexecuted terminal telemetry separately. No numeric channel
values, RNG state, event application rules or physical state are changed.
`env._robustness_service.history` keeps its complete public dictionary contract.
For bounded reads, use `history_window(start, stop)` or `iter_history(start, stop)`
on that service; bounds are global step indices, start inclusive and stop exclusive.
These window/stream records are detached snapshots. Reset clears journal and
summary counters together. The bounded action-delay buffer remains unchanged.

### KPI active populations

Dynamic KPI evaluation snapshots sparse membership transitions and lifecycle
metadata once. Nested KPI families reuse read-only masks keyed by member, series
horizon and semantics. Energy masking retains absent intervals as zero; thermal
selection removes absent samples. Completed intervals still exclude the terminal
observation, and historical assets continue to use their existing readers.
The scope includes environment, episode window, executed horizon, history identity
and topology version. It refreshes if those change and releases masks after each
evaluation, including exceptions; no physical values or KPI results are cached.
Public topology queries still return independent lists with their original rules.

### EV departure replay reuse

Departure feasibility compares target, minimum acceptable and tolerance thresholds
against one maximum-charge replay per departure/context. The existing single-
threshold helper remains available. Legacy and audited batches stay separate: their
arrival boundaries and outage rules can differ. The replay still runs through the
whole connection interval, including losses after a target may have been reached.
Physical charge/efficiency/taper/capacity/deadband/service-limit rules are unchanged.
Missing-input permissive legacy results and audited unknown classifications keep
their existing contracts. No memo or replay battery is retained between batches,
sessions, evaluations or episodes; only the departure endpoint is shared within
the three comparisons. Native BAU actions and real battery histories are untouched.
