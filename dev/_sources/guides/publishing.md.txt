# Publishing a release

This page is for the committers. As the
[governance](https://github.com/citylearn-project/CityLearn/blob/master/GOVERNANCE.md#releases)
says, they publish the releases from `master`, to PyPI under the name
`citylearn`. This page gives the version policy, the steps to prepare and
publish a release, how the documentation site is built, and how to handle a
vulnerability report.

## Version policy

A version has the form `X.Y.Z`, and a tag has the form `vX.Y.Z`.

| Type | Use when |
|---|---|
| Patch (`Z`) | Compatible fixes, documentation or small additions. |
| Minor (`Y`) | A substantial new capability, or a change to the schema or the API. |
| Major (`X`) | Broad breaking changes. |

A change that alters results on a bundled dataset keeps the earlier behaviour
available through a versioned setting, whatever the type of the release. The
[contributing guide](https://github.com/citylearn-project/CityLearn/blob/master/CONTRIBUTING.md#make-a-larger-change)
gives that rule.

## Prepare the release

Prepare the release in a pull request, like any other change.

1. **Set the version** in `citylearn/__init__.py`. `pyproject.toml` reads the
   version from that file and the runtime dependencies from `requirements.txt`.
2. **Write the release notes** in [releases.md](releases.md), from the
   descriptions of the merged pull requests. Say what changes for the users,
   whether simulation results change and what was checked. Put security fixes
   under a **Security** heading.
3. **Write the upgrade notes** in [migration.md](migration.md), from the notes
   in the descriptions of the merged pull requests that change results, under
   a heading in the form of the sections below it
   (`## Upgrade from 3.9.3 to 3.10.0`).
4. **Run the checks** of the [developer guide](developer_guide.md#run-the-checks):
   the full test suite, the simulation audits and the documentation build with
   its link check.
5. **Record the performance baseline again**, and commit the file that the
   command changes:

   ```console
   python scripts/ci/perf_smoke.py --write-baseline
   ```

6. **Build and check the package:**

   ```console
   python -m build
   python -m twine check dist/*
   ```

Merge the pull request when every automatic check passes.

## Publish

1. **Tag the merged commit** and push the tag. The tag publishes the
   documentation of the release.

   ```console
   git tag vX.Y.Z
   git push origin vX.Y.Z
   ```

2. **Publish a GitHub Release** for the tag. This starts the
   [publication workflow](https://github.com/citylearn-project/CityLearn/blob/master/.github/workflows/pypi_deploy.yml),
   which builds the package, installs it, runs a short simulation and uploads
   it to PyPI. The workflow fails unless the tag is `v` followed by the version
   in `citylearn/__init__.py`. It can also be started by hand from the tag;
   use one of the two ways for each release.
3. **Check PyPI.** Confirm that both jobs of the workflow, `build` and `publish`, succeeded, then
   install the new version in a clean environment:

   ```console
   python -m pip install citylearn==X.Y.Z
   ```

4. **Check the website:**
   - `https://www.citylearn.net/X.Y.Z/` shows the new version, marked as
     current in the version selector.
   - For a final release, `https://www.citylearn.net/` and
     `https://www.citylearn.net/stable/` show the new version too. A
     pre-release (with `a`, `b` or `rc` in the version) does not change them.
   - `https://www.citylearn.net/dev/` still shows `master`.

## PyPI credentials

The publication workflow can sign in to PyPI in two ways:

- **API credentials (in use).** The `PYPI_USERNAME` and `PYPI_PASSWORD` secrets
  of the repository.
- **Trusted publishing (prepared, off).** PyPI gives the workflow a token that
  lasts a few minutes, so GitHub stores no PyPI secret. The trusted publisher is
  registered on PyPI for the `citylearn` project, with the owner
  `citylearn-project`, the repository `CityLearn`, the workflow
  `pypi_deploy.yml` and the environment `pypi`.

To switch to trusted publishing:

1. Set the repository variable `PYPI_TRUSTED_PUBLISHING` to `true` (Settings →
   Secrets and variables → Actions → Variables).
2. After one successful release, delete the `PYPI_USERNAME` and `PYPI_PASSWORD`
   secrets.

## Documentation site

The [Sphinx workflow](https://github.com/citylearn-project/CityLearn/blob/master/.github/workflows/sphinx.yml)
publishes the website to GitHub Pages:

| URL | Content | Built when |
|---|---|---|
| `/` | The latest final release, so the home page and existing links open it. A page that exists only in `master` redirects to `/dev/<page>`. | With each final release, from its tag. The redirects are refreshed on every push to `master`. |
| `/stable/` | The latest final release too. A pre-release does not replace it. | With each final release. |
| `/<version>/` (for example `/3.6.0/`) | The documentation of the tag `v<version>`. | When the tag is pushed, or when the workflow is run by hand with that tag. |
| `/dev/` | The documentation of `master`, with the changes that are not released yet. | Every push to `master`. |
| `/versions.json` | The list of published versions. | Every deployment. |

The latest release shows no list of versions. The pages of `/dev/` and of the
other releases open with a notice that says which version they describe, with a
selector to change version, which reads `/versions.json`.

**To publish a version again, or an older one:** open **Actions → Sphinx build
→ Run workflow** on `master` and enter the tag, for example `v3.6.0`. The run
replaces `/3.6.0/`, and `/` and `/stable/` when that version is the latest
final release.

Two things to know:

- Only one deployment runs at a time, and GitHub keeps at most one waiting. If
  a third starts, the one that was waiting is cancelled; run it again.
- In Settings → Environments → `github-pages`, deployments must be allowed
  from `master` and from the tags `v*`.

## Handle a vulnerability report

The [security policy](https://github.com/citylearn-project/CityLearn/security/policy)
tells reporters what to expect. When a report arrives:

1. **Acknowledge it within 14 days.** Tell the reporter whether you can
   reproduce the problem and how severe it is, with
   [CVSS](https://www.first.org/cvss/), and agree a disclosure date.
2. **Escalate when it is serious.** If the vulnerability is being exploited, or
   the incident is severe (for example, a compromised release), notify the
   Linux Foundation CRA steward immediately at steward@linuxfoundation.org,
   while you work on the fix.
3. **Prepare the fix** in the private fork of the advisory, with a test that
   fails without it. For a confirmed vulnerability of medium or higher
   severity, the aim is a release within 60 days of the report.
4. **Release the fix,** publish the advisory and request a CVE identifier where
   one applies. Credit the reporter unless they prefer otherwise.
5. **Name the fix in the release notes,** under a **Security** heading, with
   the identifiers of the advisory and of the CVE.

## Next

This is the last page of [Contribute](https://www.citylearn.net/contribute.html).
Continue with [Project](https://www.citylearn.net/project.html): how to cite
CityLearn, its releases, the studies that use it and the CityLearn Challenge.
