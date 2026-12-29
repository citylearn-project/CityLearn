# Contributing to CityLearn

Thank you for your interest in CityLearn. Contributions of every size are
welcome, from a corrected typo to a new feature. This guide explains how to
contribute, what a pull request needs and what happens after you open one.

- [Ways to contribute](#ways-to-contribute)
- [Choose your path](#choose-your-path)
- [Make a small change](#make-a-small-change)
- [Make a larger change](#make-a-larger-change)
- [Set up the development environment](#set-up-the-development-environment)
- [Titles of commits, pull requests and issues](#titles-of-commits-pull-requests-and-issues)
- [What every pull request needs](#what-every-pull-request-needs)
- [After you open a pull request](#after-you-open-a-pull-request)
- [Security](#security)
- [Sign off your commits](#sign-off-your-commits)
- [AI-assisted contributions](#ai-assisted-contributions)

If you need help to use CityLearn, see
[Getting help](https://www.citylearn.net/getting_help.html). Everyone who takes
part in the project follows the [Code of Conduct](CODE_OF_CONDUCT.md). The code
is distributed under the [MIT license](LICENSE) and the documentation under
[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/),
and contributions are accepted under the same licenses.
[GOVERNANCE.md](GOVERNANCE.md) describes the roles in the project, how someone
becomes a committer and how decisions are taken.

## Ways to contribute

| You want to | Do this |
|---|---|
| Report a bug | Open a [bug report](https://github.com/citylearn-project/CityLearn/issues/new/choose). State the CityLearn, Python and NumPy versions, the dataset or schema, the shortest code that reproduces the problem and the full error message. |
| Ask a question | Follow [Getting help](https://www.citylearn.net/getting_help.html). |
| Report a security vulnerability | Report it privately, as the [security policy](SECURITY.md) describes. Do not open an issue. |
| Suggest a feature | Open a [feature request](https://github.com/citylearn-project/CityLearn/issues/new/choose). |
| Improve the documentation | Open a pull request. Most documentation fixes are [small changes](#make-a-small-change). |
| Fix a bug or add a feature | Open a pull request. [Choose your path](#choose-your-path) first. |
| Add a dataset | Open a feature request first. A bundled dataset must be publishable under an open license, and the [dataset reference](docs/dataset_reference.md) describes the files that it needs. |

A maintainer replies to a new issue or pull request within seven days. If you
receive no reply by then, add a comment to remind us.

## Choose your path

| | Small change | Larger change |
|---|---|---|
| Examples | A typo, a broken link, a clearer sentence, a bug fix of a few lines that leaves simulation results as they are | A new feature, a change to the physics, the KPIs, the public API, a schema or a bundled dataset, or work in several parts |
| Open an issue first | No | Yes, so that the scope and the design are agreed before you write code |
| Local setup | None for a text fix | The development environment |
| Checks to run | None for a text fix; the tests of the code that you changed | The full test suite and the checks for the type of change |

A bug fix that changes simulation results is a larger change, even when it is a
few lines. If you are not sure which path applies, open an issue and ask.

**Discuss a change of scope with the maintainers.** A new domain, a new module
or another large addition to what CityLearn simulates has to fit the [roadmap](ROADMAP.md) of
the project. Open a feature request that describes the idea and what it would
add, as early as you can: you can start a prototype, and the discussion saves
you work that would not be merged. The maintainers answer whether the idea fits
the roadmap, and how to divide the work. A pull request of this kind that was
not discussed may be declined.

Two terms appear in this guide:

- A **bundled dataset** is a dataset that ships with CityLearn, under
  `data/datasets/`.
- A **versioned setting** is an option that selects the behaviour of an earlier
  release, such as `physics_version`. It lets a study that was published with
  one release give the same numbers with a newer one. The
  [migration guide](docs/migration.md) describes each versioned setting.

## Make a small change

**A text fix.** On the website, select **Edit on GitHub** at the top of the
page, then the pencil icon. In the repository, open the file and select the
pencil icon. GitHub
creates the fork and the branch, and it signs off the commit for you. Then open
the pull request. The automatic checks verify the change, so you run nothing on
your machine. One page is generated and cannot be edited this way:
`docs/KPI_V2_TREE.md` comes from `citylearn/misc/kpi_catalogue.yml`.

**A small code fix.**

1. [Set up the development environment](#set-up-the-development-environment).
2. Fix the bug and add a test that fails without your fix. Put it in the file
   that already tests that code: `tests/unit/` holds the fast tests of one
   component, and `tests/` holds the others.
3. Run that test file, the fast tests and the linter:

   ```console
   python -m pytest -q tests/unit/test_battery.py
   python -m pytest -q tests/unit
   python -m ruff check citylearn tests scripts/manual scripts/ci
   git diff --check
   ```

   `git diff --check` reports whitespace errors in changes that are not staged
   yet, so run it before `git add`.
4. Commit with `git commit -s`, push the branch and open a pull request against
   `master`.

## Make a larger change

1. **Agree on the change.** Open an issue, or comment on the existing one, and
   describe what you intend to do. A maintainer confirms the scope and the
   design before you write code, and checks the change against the roadmap.
2. [Set up the development environment](#set-up-the-development-environment).
3. **Work on one topic.** Keep the pull request standalone against `master`, so
   that it can be reviewed, tested and reverted on its own. Open a series of
   dependent pull requests only when the issue agreed on it.
4. **Keep earlier results reproducible.** If your change alters a result or an
   existing KPI on a bundled dataset, keep the earlier behaviour available
   through a versioned setting, and write an upgrade note in the pull request
   description, under "Does it change simulation results?": what changes and
   which setting keeps the earlier behaviour. The maintainers add it to the
   [migration guide](docs/migration.md) when they prepare the release. A new KPI also needs
   a version: raise the KPI definition version (`KPI_DEFINITION_VERSION` in
   `citylearn/internal/provenance.py`), which every KPI table and export
   manifest records. A new optional feature that is off by default and leaves
   the existing numbers as they are needs no versioned setting.
5. **Add tests** for the new behaviour.
6. **Run the checks.** Run the full test suite, the linter and the whitespace
   check:

   ```console
   python -m pytest -q
   python -m ruff check citylearn tests scripts/manual scripts/ci
   git diff --check
   ```

   Then find your change in the
   [checks by type of change](docs/developer_guide.md#checks-by-type-of-change).
   The table names the files to update and the check to run for a schema key, a
   KPI, a versioned setting, the physics, a guide or a notebook.
7. **Update the documentation.** The same table names the reference page for
   each type of change. Update the guide in `docs/` that describes the feature,
   and search the other guides for text that your change made false.
8. Commit with `git commit -s`, push the branch and open a pull request against
   `master`.

## Set up the development environment

CityLearn requires Python 3.10 or newer. Fork the repository on GitHub, then
clone your fork and create a branch for your change. The repository includes the
datasets, so the clone downloads more than 700 MB:

```console
git clone https://github.com/<your-account>/CityLearn.git
cd CityLearn
git remote add upstream https://github.com/citylearn-project/CityLearn.git
git switch -c fix-battery-capacity-unit
```

Create a virtual environment and install the package in editable mode with the
test dependencies. On Windows, activate the environment with
`.venv\Scripts\activate`.

```console
python -m venv .venv
source .venv/bin/activate
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -r test_requirements.txt
python -m pip install -e .
```

The test dependencies include PyTorch. The third command installs the CPU-only
PyTorch first, which avoids several GB of CUDA libraries; leave it out if you
have a GPU.

The [developer guide](docs/developer_guide.md) lists the optional dependencies,
every check with its command, the coding rules and the steps to build the
documentation.

## Titles of commits, pull requests and issues

**Commits and pull requests** use the same form:

```text
type(scope): summary
```

| Type | Use it for |
|---|---|
| `feat` | A new feature |
| `fix` | A bug fix |
| `docs` | Documentation only |
| `test` | Tests only |
| `perf` | A change that makes the code faster and leaves results as they are |
| `refactor` | A change to the structure of the code that leaves behaviour as it is |
| `ci` | The workflows and the automatic checks |
| `build` | Packaging and dependencies |

The scope is optional. It names the area in lower case, for example `battery`,
`ev`, `kpi`, `schema`, `market`, `datasets` or `runtime`. Write the summary in
the imperative, without a capital letter at the start or a full stop at the end,
in 72 characters or fewer:

```text
fix(battery): clamp the state of charge at 15 s steps
docs(schema): describe the charger power limit
```

**Issues** have a title that states the problem or the request in one plain
sentence, without a prefix in brackets. The template that you choose sets the
category.

```text
Battery state of charge exceeds the capacity at 15 s steps
Add a cap on the charging power of an EV charger
```

The template also gives the sections of the issue. Put one problem or one
request in each issue, and name the part of the project that it concerns, with
the words of the labels below.

**Labels** are added by the maintainers. The template sets the type: `bug` or
`enhancement`. Two groups of labels say what the issue concerns:

| Group | Labels |
|---|---|
| The part of the project | `area: kpi`, `area: datasets`, `area: agents`, `area: performance`, `area: reproducibility`, `area: docs`, `area: ci`, `area: hygiene`, and `area: physics` for physics that no simulation label covers |
| The part of the simulation | `sim: buildings`, `sim: heat-pumps`, `sim: batteries`, `sim: evs`, `sim: electrical`, `sim: market`, `sim: robustness`, `sim: schema` |

The label [`good first issue`](https://github.com/citylearn-project/CityLearn/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22)
marks an issue that suits a first contribution, and `help wanted` marks one where
the maintainers welcome a pull request. Before you start, check that the issue has
no open pull request, and say in a comment that you are working on it.

## What every pull request needs

- **One topic, against `master`.** Leave unrelated code and data files as they
  are, and do not reformat them.
- **A title in the agreed form.** See
  [Titles of commits, pull requests and issues](#titles-of-commits-pull-requests-and-issues).
- **Signed-off commits.** See [Sign off your commits](#sign-off-your-commits).
- **A complete description.** Every pull request has the three sections of the
  template: what changes and why, whether simulation results change, and how
  you checked the change.
  Maintainers write the release notes from this description.
- **Tests.** New behaviour has a test, and a bug fix has a test that fails
  without the fix.
- **Code in the style of the project.** New and changed code follows the
  [code style](docs/developer_guide.md#code-style): names with units, type
  hints, docstrings, explicit errors. This holds even in a file where older
  code does not follow it. A new Python file starts with the two lines of the
  license header that the code style gives.
- **Passing checks.** Every automatic check passes before a pull request is
  merged. Do not skip, disable or loosen a check or a test to get a change
  through, and do not silence a lint rule without writing the reason.
- **Reproducible results.** Results on the bundled datasets stay the same, or
  the earlier behaviour stays available through a versioned setting.
- **Up-to-date documentation.** The documentation is what most users see of
  CityLearn, and the project treats an undocumented change as unfinished. Update
  every page that describes what you changed, in the same pull request, and
  document each new option where a user looks for it: what it does, its default,
  its unit and an example. The documentation is written in English.
- **No edit to `docs/releases.md` or `docs/migration.md`.** Maintainers compile
  the release notes and the upgrade notes when they prepare a release, from the
  descriptions of the pull requests, which prevents conflicts between open pull
  requests.

## After you open a pull request

1. **The automatic checks run.** They take up to 30 minutes. They run the
   linter, the tests on Python 3.10 to 3.14, the installation on Windows and
   macOS, the example notebooks, the simulation audits and the documentation
   build, and they verify the sign-off of every commit. A pull request that
   changes only the documentation runs fewer checks and takes less time. Until
   your first pull request is merged, a maintainer approves each run before it
   starts.
2. **A maintainer replies within seven days.**
3. **A maintainer reviews the change.** The review confirms that the pull
   request meets [what every pull request needs](#what-every-pull-request-needs),
   and that the change is correct and fits the project.
4. **You answer the review.** Push more commits to the same branch. The checks
   run again on each push. If GitHub reports a conflict with `master`, update
   your branch with the last three commands of
   [Sign off your commits](#sign-off-your-commits).
5. **A maintainer merges the pull request** when every automatic check passes
   and every review comment is resolved. Maintainers follow the same rule for
   their own pull requests.
6. **The change is released.** It is published on PyPI with the next release,
   and the release notes describe it.

If a maintainer decides not to merge a pull request, the maintainer explains the
reason in the pull request.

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

## Sign off your commits

CityLearn uses the [Developer Certificate of Origin](https://developercertificate.org)
(DCO), as every LF Energy project does. With the sign-off you state that you
have the right to submit the change under the license that applies to it.

Add the sign-off with the `-s` option. Git adds a `Signed-off-by` line with the
name and the email address of your Git configuration:

```console
git commit -s -m "fix(battery): correct the unit of the capacity"
```

GitHub adds the sign-off for you when you edit a file on the website. Use the
name by which the community knows you, not an anonymous identifier. If the DCO
check fails because the last commit has no sign-off, add it and push again:

```console
git commit --amend -s --no-edit
git push --force-with-lease
```

When several commits lack the sign-off, update your branch from the project and
sign them all:

```console
git fetch upstream
git rebase --signoff upstream/master
git push --force-with-lease
```

## AI-assisted contributions

You can use AI coding assistants to draft code, tests or documentation. You
review, understand and verify every change before you submit it, and every
commit carries your own sign-off. Write the pull request description for human
reviewers, without the working notes, temporary paths or logs of the assistant.

A person answers for every contribution. We close pull requests, and may hide
reviews and comments, that an AI tool posts on its own, without a person who has
read and checked them. An AI tool cannot sign off a commit: the sign-off is a
person's statement.
