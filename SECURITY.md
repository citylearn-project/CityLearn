# Security Policy

CRA stewardship: This project is supported under the Linux Foundation CRA
stewardship framework, as described at https://www.linuxfoundation.org/security.
Security vulnerabilities should be reported through the mechanisms described
below, which we will coordinate with our CRA steward. For actively exploited
vulnerabilities and severe incidents that may require CRA escalation, please use
the project's emergency security reporting mechanisms as appropriate.

## Supported versions

Security fixes are released in a new CityLearn version built from `master`.
Earlier releases do not receive backported fixes, so upgrade to the
[latest release](https://pypi.org/project/CityLearn/) to get them.

## Report a vulnerability

Do not report a suspected vulnerability in a public issue or pull request.
Report it privately through GitHub:

1. Open [Report a vulnerability](https://github.com/citylearn-project/CityLearn/security/advisories/new),
   which is also under the **Security** tab of the repository.
2. Describe the problem and submit the report. Only the maintainers and the
   people you add to the report can read it.

A useful report states:

- the CityLearn version (`python -m pip show citylearn`), the Python version and
  the operating system;
- what an attacker can do, and what they need for it (for example, a file that
  the user must load);
- the shortest steps, code or file that reproduce the problem;
- a fix or mitigation, if you have one in mind.

If the vulnerability is already being exploited, or the release process itself
is compromised (the PyPI package, the repository or its workflows), say so in
the first line of the report.

If you cannot use GitHub's private reporting, open an
[issue](https://github.com/citylearn-project/CityLearn/issues/new/choose) that
asks the maintainers for a private contact, and leave every detail of the
vulnerability out of it.

## What to expect

- We acknowledge your report within 14 days.
- We tell you whether we can reproduce the problem and how severe we consider
  it, and we agree a disclosure date with you.
- For a confirmed vulnerability of medium or higher severity, we aim to release
  a fix within 60 days of your report.
- When the fix is released, we publish a GitHub security advisory, request a CVE
  identifier where one applies, and name the fix in the
  [release notes](docs/releases.md). We credit you unless you prefer otherwise.

Please keep the details private until the fix is released or the agreed date
has passed.

## Scope

CityLearn is a simulation library that runs on your own machine with the files
you give it. Three kinds of input run code by design, so use them only from
sources you trust:

- **Schemas.** The `type` of an agent, reward function, building or device in a
  schema is a Python class path that CityLearn imports and calls.
- **Work orders.** `citylearn run_work_order` runs each line of the work-order
  file as a shell command.
- **Pickle files.** `FileHandler.read_pickle()` and occupant models other than
  tree classifiers are loaded with `pickle`, which can run code from the file.

A report that depends on a user loading an untrusted schema, work order or
pickle file therefore describes intended behaviour. Ideas to harden these paths
are welcome as ordinary issues.

We treat the following as vulnerabilities, among others:

- a dataset's data files (CSV, Parquet, LSTM checkpoints, tree-classifier
  occupant models or SUMO traces) that run code, or that read or write files
  outside the dataset and output folders;
- a dataset download or cache that can be redirected or tampered with;
- a compromise of the release process: the PyPI package, the GitHub Actions
  workflows or the documentation site;
- a credential committed to the repository.

## For maintainers

1. Acknowledge the report within 14 days and assess its severity with
   [CVSS](https://www.first.org/cvss/).
2. If the vulnerability is being exploited, or the incident is severe (for
   example, a compromised release), notify the Linux Foundation CRA steward
   immediately at steward@linuxfoundation.org, while you work on the fix.
3. Prepare the fix in the private fork of the advisory, with a regression test.
4. Release the fix, publish the advisory and request a CVE identifier where one
   applies.
5. Add the fix to the release notes under a **Security** heading, with the
   advisory and CVE identifiers.
