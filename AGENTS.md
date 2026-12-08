# Agent Guidelines for CityLearn

Read [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/developer_guide.md](docs/developer_guide.md) before making changes. Follow these repository rules on every pull request:

## Scope and workflow

1. **One standalone topic per pull request against `master`.**
   Do not open stacked pull requests or broad changes to core physics, public APIs, or schemas without an aligned issue. Explain the goal and motivation clearly in the pull request description.
2. **Do not edit release notes.**
   Leave `docs/releases.md` and `docs/pt/releases.md` untouched in pull requests. Maintainers compile release notes when preparing a release.
3. **Preserve results on bundled datasets, or gate intentional changes behind a versioned setting.**
   Parse any new versioned setting with `citylearn.internal.versions.parse_version()`, register it in `tests/test_versioned_settings.py`, and document migration steps under `## Unreleased` in `docs/migration.md` and `docs/pt/migration.md` directly above `## Upgrade from 3.6.0 to 3.7.0` (below the general CityLearn v3 overview sections).
4. **DCO and clean pull request descriptions.**
   Every commit requires a DCO `Signed-off-by` line authorized by the human contributor (`git commit -s`). Report the exact validations you ran and their outcomes in the pull request description, and never paste internal agent handoff notes, temporary clone paths, or cleanup ledgers.

## Technical conventions

5. **Python 3.10+ and focused diffs.**
   Target Python 3.10 or newer (avoid syntax exclusive to Python 3.11+). Follow the `ruff` rules in `pyproject.toml` and avoid reformatting unrelated lines.
6. **NumPy 1.x/2.x parity and numeric hygiene.**
   CI verifies parity between NumPy 1.26 and NumPy 2.x (`tests/test_numpy_version_independence.py`). Use `as_float()` and `clip_scalar()` from `citylearn/internal/scalars.py` in physics and runtime paths to avoid `float32`/Python scalar drift, and reject non-finite values or invalid configuration with explicit `ValueError` (`tests/test_numeric_config_hygiene.py`).
7. **Optional dependencies and clean imports.**
   Base `import citylearn` must work without `torch`, `scikit-learn`, `pyarrow`, `ray`, or `stable-baselines3` (keep those imports lazy and raise via `citylearn.internal.optional_dependencies.missing_dependency()`). Importing `citylearn` must not reconfigure global logging, warnings, or RNG state. Modules under `citylearn/internal/` are private; update `tests/test_public_api_exports.py` when adding public top-level exports.
8. **Dataset file integrity.**
   Do not edit or reformat files under `data/datasets/` or `tests/data/` unless the change specifically requires it. Experiment manifests hash those files with SHA-256, and `.gitattributes` fixes byte-identical line endings across platforms.

## Contract checks before submitting

9. **Keep schema, documentation, and notebook contracts aligned.**
   - New schema keys or attributes: update `docs/schema_reference.md`, `docs/pt/schema_reference.md`, and `tests/test_schema_reference.py`.
   - New Markdown guides under `docs/`: add the matching Portuguese file under `docs/pt/`.
   - Example notebooks under `examples/`: commit without saved cell outputs.
10. **Run and report the matching validations.**
    - Always run `python -m ruff check citylearn tests scripts/manual scripts/ci` and `git diff --check`.
    - Run targeted tests plus any affected contract suite (`tests/test_schema_reference.py`, `tests/test_versioned_settings.py`, `tests/test_documentation_examples.py`, `tests/test_public_api_exports.py`, `tests/test_numpy_version_independence.py`).
    - Run `python scripts/audit/run_full_audit.py --strict --output-dir audit-output` when changing physics, KPIs, bundled datasets, or the entity interface.
