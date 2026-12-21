=============================
Contributing with an AI agent
=============================

You can use an AI coding assistant or agent to draft code, tests or
documentation for CityLearn. This page says what you remain responsible for,
and how to give the agent the context of the project. The rules are the same as
for any other contribution, and you remain the author.

What you are responsible for
****************************

* **Review and understand every change** before you submit it. If you cannot
  explain a line, do not send it.
* **Verify it.** Run the tests and the checks yourself, as the
  `contributing guide <https://github.com/citylearn-project/CityLearn/blob/master/CONTRIBUTING.md>`_
  describes.
* **Sign off every commit** with your own name. The sign-off states that you
  have the right to submit the change.
* **Write the pull request description for the reviewers.** Leave out the
  working notes, temporary paths and logs of the assistant.
* **Tick the box** in the pull request template that says you reviewed and
  verified every change yourself.

Give the agent the context of the project
*****************************************

The repository has a file written for agents,
`AGENTS.md <https://github.com/citylearn-project/CityLearn/blob/master/AGENTS.md>`_.
Many coding agents read it on their own; if yours does not, ask it to read the
file first. It tells the agent:

* what CityLearn is and where things are in the repository;
* how to check a change: the tests, the linter and the audits;
* which rules protect the users, above all that results on the bundled datasets
  must stay the same;
* the code style, and the form of commits and pull requests;
* how to keep the documentation current;
* when to stop and ask you.

The file does not replace the
`section on AI-assisted contributions <https://github.com/citylearn-project/CityLearn/blob/master/CONTRIBUTING.md#ai-assisted-contributions>`_
of the contributing guide. That section gives the rules to you, and
``AGENTS.md`` gives the same rules to the agent.

Next
****

:doc:`guides/developer_guide`
