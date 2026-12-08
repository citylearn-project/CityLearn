## Summary

Provide a brief summary of what changed and why.

Related issue: <!-- e.g. Fixes #123 or Related to #123, or None -->

## Impact on results, KPIs, and schemas

State whether simulated trajectories, KPIs, observation/action spaces, or schemas change on any bundled dataset. If results change, name the versioned setting that keeps earlier behaviour available.

## Verification

List the checks run locally (for example `pytest`, `ruff check`, `git diff --check`, and `scripts/audit/run_full_audit.py --strict` when touching physics, KPIs, datasets, or the entity interface).

## Checklist

- [ ] Every commit is signed off with the DCO (`git commit -s`).
- [ ] This pull request targets `master`, covers one standalone topic, and leaves `docs/releases.md` and `docs/pt/releases.md` untouched.
- [ ] Tests cover the new behaviour or bug fix, and `ruff check citylearn tests scripts/manual scripts/ci` and `git diff --check` pass.
- [ ] Applicable contract checks were updated and run (schema reference, versioned settings, documentation examples, or strict audits; see `CONTRIBUTING.md`).
- [ ] If AI tools assisted with this pull request, I reviewed and verified every change and removed any internal agent notes or scratch paths from this description.
