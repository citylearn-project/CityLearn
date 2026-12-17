# Contributing to CityLearn

Thank you for considering a contribution to CityLearn. This page explains how to
report a problem or ask a question, how to set up a development environment, and
what a pull request needs before it can be merged. Every contributor follows the
[Code of Conduct](CODE_OF_CONDUCT.md).

## Questions, bugs and ideas

Open an [issue](https://github.com/citylearn-project/CityLearn/issues/new/choose)
and choose the template that fits: a bug report, a feature request or a usage
question. A bug report is most useful when it states the CityLearn, Python and
NumPy versions, the dataset or schema, and the shortest code that reproduces the
problem, together with the full error message. Before you open a question, check
the [documentation](https://www.citylearn.net), whose installation page lists the
optional dependencies, the dataset cache and the offline settings.

Do not open an issue for a suspected security vulnerability. Report it privately,
as the [security policy](SECURITY.md) describes.

## Before you open a pull request

Small, focused bug fixes and documentation corrections can go directly to a pull
request against `master`. New features, changes to core physics, public APIs or
schema contracts, and multi-part work should start with an issue so we can agree
on scope and design before code is written.

Keep each pull request standalone against `master` and limited to one topic so
that it can be reviewed, tested and reverted on its own. Avoid opening stacks of
dependent pull requests without prior agreement in an issue.

## Development environment

CityLearn requires Python 3.10 or newer. Create an isolated environment from a
clone of the repository and install the package in editable mode with the test
dependencies:

```console
git clone https://github.com/citylearn-project/CityLearn.git
cd CityLearn
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt -r test_requirements.txt
python -m pip install -e .
```

The test dependencies include PyTorch, because the suite covers LSTM thermal
dynamics and the SAC and MARLISA controllers. Without a GPU, install the CPU-only
PyTorch first, which avoids several GB of CUDA libraries:

```console
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Parquet datasets need `pyarrow` and PV autosizing needs NREL-PySAM; the
[developer guide](docs/developer_guide.md) lists these optional dependencies.

## Tests and checks

The unit tests run in about a minute and cover most of the simulator, so run
them while you work:

```console
python -m pytest -q tests/unit
```

Before you open a pull request, run the full suite (with `pytest-xdist`, `-n 4`
runs it across four processes), the linter and the whitespace check:

```console
python -m pytest -q
python -m ruff check citylearn tests scripts/manual scripts/ci
git diff --check
```

`pytest.ini` sets a 600 s timeout per test (`pytest-timeout`), so a hung test
fails early in CI; the slowest tests take about two minutes.
`python -m pytest -q --cov=citylearn --cov-report=term` prints coverage
(`pytest-cov`). `tests/test_property_energy_conservation.py` uses `hypothesis`
to exercise step lengths, physics and settlement versions, outages, phase limits,
topology events and actions on short episodes, checking physics invariants and
independent energy, cash and carbon balances.

Changes to physics, KPIs, bundled datasets or the entity interface should also
pass the strict runtime audits that CI runs:

```console
python scripts/audit/run_full_audit.py --strict --output-dir audit-output
```

CI runs the same audits as parallel jobs (`--audits physics`, `--audits datasets`
and `--audits entity_contract refactor_parity`) and requires all three through
the `runtime-audits` job.

### Contract checks by change type

CI enforces documentation, schema and versioning contracts alongside unit tests.
When your pull request touches one of the areas below, update the corresponding
files and run the matching check before pushing:

| If your change touches | Also update and run |
|---|---|
| A new schema key or attribute | Document it in `docs/schema_reference.md` and `docs/pt/schema_reference.md`, register it in `tests/test_schema_reference.py`, and run `python -m pytest -q tests/test_schema_reference.py`. |
| A new versioned setting | Parse it with `citylearn.internal.versions.parse_version()`, register it in `tests/test_versioned_settings.py`, and run `python -m pytest -q tests/test_versioned_settings.py`. |
| Simulated results or KPIs on bundled datasets | Keep the earlier behaviour available through a versioned setting and add a concise note under `## Unreleased` in `docs/migration.md` and `docs/pt/migration.md` (placed directly above `## Upgrade from 3.6.0 to 3.7.0`, below the general v3 overview). |
| A new guide in `docs/*.md` or doc examples | Add the matching Portuguese guide in `docs/pt/` and run `python -m pytest -q tests/test_documentation_examples.py`. For small edits in existing guides, maintainers can help align Portuguese phrasing during review if needed. |
| Example notebooks in `examples/` | Keep episodes short, commit notebooks without saved outputs, and verify them with `python scripts/ci/run_notebooks.py`. |

## Security

The [security policy](SECURITY.md) explains how to report a vulnerability and
which inputs CityLearn treats as trusted. Reviewers check these rules in every
pull request:

- Treat dataset files as untrusted input. Do not add `pickle`, `eval`, `exec` or
  `shell=True` to code that reads them, and load PyTorch checkpoints with
  `weights_only=True`.
- Download over HTTPS only, and never disable certificate verification.
- Never commit credentials, tokens or private data. Workflows read their secrets
  from GitHub.
- In workflows, pin third-party actions to a commit SHA (Dependabot proposes the
  updates) and grant only the `permissions` the job needs.
- Explain every new runtime dependency in the pull request description.

## Documentation

The canonical English guides are `docs/*.md`, mirrored in `docs/pt/*.md`, and
the site is built with Sphinx from `docs/source/`. The
[developer guide](docs/developer_guide.md#build-and-check-the-documentation)
shows how to build and verify the HTML site locally.

Do **not** edit `docs/releases.md` or `docs/pt/releases.md` in a pull request.
Maintainers compile release notes from merged pull requests when preparing a
release, which keeps release wording consistent and prevents merge conflicts
across open pull requests.

## Pull requests

1. Target `master`, link the related issue when applicable, and fill in the pull
   request template clearly: explain the goal and motivation of the change,
   what was modified, and the exact validations you ran locally (including any
   checks you could not run).
2. Sign off every commit (`git commit -s`): the Developer Certificate of Origin
   (DCO) check fails without a `Signed-off-by` line from the commit author.
3. Add tests for new behaviour and a regression test for every bug fix, and run
   the matching validations before opening the pull request.
4. State plainly in the pull request description whether simulated results,
   KPIs, observation/action spaces or schemas change on bundled datasets.
5. Leave `docs/releases.md` and `docs/pt/releases.md` untouched; update user
   guides and migration notes only when the change alters user-facing behaviour
   or contracts.
6. Keep each pull request scoped to one standalone topic so it can be reviewed
   and reverted cleanly, and avoid reformatting unrelated code or data files.

CI runs linting, the test suite on Python 3.10 to 3.14 (including NumPy 1.x on
Python 3.10), installation checks on macOS and Windows, strict runtime audits
and the example notebooks. A maintainer reviews the pull request once CI is
green (for first-time contributors, a maintainer approves the workflow run
first).

## AI-assisted contributions

Using AI coding assistants to draft code, tests or documentation is welcome,
provided that the human contributor reviews, understands and verifies every
change locally before submitting. Every commit must carry the contributor's own
DCO sign-off (`git commit -s`), and the pull request description must be written
for human reviewers without internal agent handoff notes, scratch paths or
workflow logs.
