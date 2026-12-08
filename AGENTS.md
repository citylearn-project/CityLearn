# Agent Guidelines for CityLearn

Read [CONTRIBUTING.md](CONTRIBUTING.md) and [docs/developer_guide.md](docs/developer_guide.md) before making changes. Follow these repository rules on every pull request:

1. **One standalone topic per pull request against `master`.**
   Do not open stacked pull requests or broad changes to core physics, public APIs, or schemas without an aligned issue.
2. **Do not edit release notes.**
   Leave `docs/releases.md` and `docs/pt/releases.md` untouched in pull requests. Maintainers compile release notes when preparing a release.
3. **Preserve results on bundled datasets, or gate intentional changes behind a versioned setting.**
   Parse any new versioned setting with `citylearn.internal.versions.parse_version()`, register it in `tests/test_versioned_settings.py`, and document migration steps under `## Unreleased` in `docs/migration.md` and `docs/pt/migration.md` directly above `## Upgrade from 3.6.0 to 3.7.0` (below the general CityLearn v3 overview sections).
4. **Keep schema and documentation contracts aligned.**
   - New schema keys or attributes must be added to `docs/schema_reference.md`, `docs/pt/schema_reference.md`, and `tests/test_schema_reference.py`.
   - New Markdown guides under `docs/` must have a corresponding Portuguese file under `docs/pt/`.
   - Example notebooks under `examples/` must be committed without saved cell outputs.
5. **Run the matching checks before finishing.**
   - Always run `python -m ruff check citylearn tests scripts/manual scripts/ci` and `git diff --check`.
   - Run targeted tests plus any affected contract suite (`tests/test_schema_reference.py`, `tests/test_versioned_settings.py`, `tests/test_documentation_examples.py`).
   - Run `python scripts/audit/run_full_audit.py --strict --output-dir audit-output` when changing physics, KPIs, bundled datasets, or the entity interface.
6. **DCO and clean pull request descriptions.**
   Every commit requires a DCO `Signed-off-by` line authorized by the human contributor (`git commit -s`). Never paste internal agent handoff notes, temporary clone paths, or cleanup ledgers into commit messages or pull request descriptions.
