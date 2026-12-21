# Governance

CityLearn is an [LF Energy](https://lfenergy.org/projects/citylearn/) Sandbox project. It is
governed in the open: anyone can take part, whatever their employer, and everyone
who takes part follows the [Code of Conduct](CODE_OF_CONDUCT.md).

The [Technical Charter](https://github.com/lf-energy/foundation/blob/main/project_charters/citylearn_charter.pdf)
is the founding document of the project at the Linux Foundation. It sets the
mission of the project, the responsibilities of its Technical Steering Committee
and its rules on intellectual property. This document describes how the project
works within the charter.

## Roles

### Contributor

A contributor is anyone who opens an issue, reviews a change or submits a pull
request. Contributions follow the [contributing guide](CONTRIBUTING.md), and every
commit carries a DCO sign-off.

### Committer

A committer has write access to the repository. Committers review and merge pull
requests, triage issues, publish releases as the
[publishing guide](docs/publishing.md) describes, and handle vulnerability reports.
[COMMITTERS.csv](COMMITTERS.csv) lists the current and the emeritus committers.
The other documents of the project also call the current committers maintainers.

To become a committer:

1. Contribute to the project over several months, through code, reviews,
   documentation or datasets.
2. Open a pull request that adds your name to `COMMITTERS.csv`, or ask a
   committer to open it for you.
3. The pull request is merged when a majority of the committers approve it. The
   lead then updates the permissions on GitHub.

A committer who can no longer take part asks to move to emeritus status. The
committers can also move a committer to emeritus status after twelve months
without activity. An emeritus committer returns through the same process.

### Technical Steering Committee

The committers form the Technical Steering Committee (TSC). The TSC decides the
roadmap, the release schedule, the rules of the repository and who becomes a
committer.

The meetings of the TSC are open to everyone. The
[project calendar](https://zoom-lfx.platform.linuxfoundation.org/meetings/citylearn)
shows the scheduled meetings and how to join them.

### Lead

The TSC elects a lead, who is the point of contact for LF Energy and represents
the project at the LF Energy Technical Advisory Council.

## Decisions

Technical questions are settled in the issue or pull request where they arise,
by agreement between the people involved. When they cannot agree, the committers
decide by a simple majority, with one vote for each committer.

A committer merges a pull request once the automated checks pass. A change to
simulated results, schemas or the public API also follows the compatibility
rules of the [contributing guide](CONTRIBUTING.md).

## Releases

The committers publish releases from `master`. The
[publishing guide](docs/publishing.md) describes the procedure and the version
policy, and the [release notes](docs/releases.md) record each release.

## Communication

Project work is discussed in public:

- [GitHub Discussions](https://github.com/citylearn-project/CityLearn/discussions),
  where questions are asked and answered;
- [GitHub issues and pull requests](https://github.com/citylearn-project/CityLearn/issues),
  where bug reports, feature requests and technical decisions are recorded;
- the [project meetings](https://zoom-lfx.platform.linuxfoundation.org/meetings/citylearn),
  which are open to everyone.

## Changes to this document

A change to this document is proposed in a pull request and merged when a
majority of the committers approve it.
