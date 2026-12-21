============
Getting help
============

Use this page to find an answer in the documentation, ask a question or report a
problem. The maintainers answer on GitHub: questions in
`Discussions <https://github.com/citylearn-project/CityLearn/discussions>`_,
and bugs and feature requests in the
`issue tracker <https://github.com/citylearn-project/CityLearn/issues>`_. Both
are public, so an answer also helps the next person who searches for it.

Look in the documentation first
*******************************

.. list-table::
   :header-rows: 1

   * - If you want to
     - Read
    * - Install CityLearn, add an optional dependency or fix an installation error
      - :doc:`installation`, and :doc:`compatibility` for older releases
    * - Find a short answer to a common question
      - :doc:`faq`
   * - Run a first simulation and read its results
     - :doc:`quickstart` and :doc:`read_results`
   * - Check what a term means
     - :doc:`glossary`
   * - Run CityLearn from Python or the command line and export the results
     - :doc:`guides/running_simulations`
   * - Describe a community
     - :doc:`overview/schema` and :doc:`guides/schema_reference`
   * - Use a public dataset or build your own
     - :doc:`datasets` and :doc:`guides/dataset_reference`
   * - Understand a KPI or the scorecard
     - :doc:`kpis` and :doc:`guides/scorecard`
   * - Update a project to a new release of CityLearn
     - :doc:`Releases <guides/releases>` and :doc:`compatibility`

Ask a question
**************

Search `Discussions <https://github.com/citylearn-project/CityLearn/discussions>`_
and the `open and closed issues <https://github.com/citylearn-project/CityLearn/issues?q=is%3Aissue>`_
first, because another user may have asked the same question. If the question is
new, `start a discussion <https://github.com/citylearn-project/CityLearn/discussions/new?category=q-a>`_
in the **Q&A** category. You need a GitHub account. State:

- what you want to do, and the code, schema or command that you ran;
- the documentation pages that you read;
- the CityLearn version (``python -c "from citylearn import __version__; print(__version__)"``),
  the Python version and the operating system.

Report a bug
************

`Open an issue <https://github.com/citylearn-project/CityLearn/issues/new/choose>`_
and choose **Bug report** when CityLearn stops with an error or returns a result
that differs from what the documentation describes. A report is quickest to
resolve when it includes:

- the CityLearn, Python and NumPy versions and the operating system;
- the dataset name or the schema;
- the shortest code that reproduces the problem;
- the full error message, including the traceback.

Report a security vulnerability
*******************************

Do not report a suspected vulnerability in a public issue. Follow the
`security policy <https://github.com/citylearn-project/CityLearn/security/policy>`_,
which explains how to report it privately.

Suggest a feature
*****************

`Open an issue <https://github.com/citylearn-project/CityLearn/issues/new/choose>`_,
choose **Feature request** and describe the problem that the feature would solve,
the behaviour that you expect and any alternative that you considered.

What happens next
*****************

A maintainer replies within seven days. If no one has replied by
then, add a comment to remind us. A fix reaches installed copies of CityLearn
with a new release, and the :doc:`Releases <guides/releases>` page describes what
each release fixes. To propose the fix yourself, follow the
`contributing guide <https://github.com/citylearn-project/CityLearn/blob/master/CONTRIBUTING.md>`_.

Everyone who takes part in the project follows the
`Code of Conduct <https://github.com/citylearn-project/CityLearn/blob/master/CODE_OF_CONDUCT.md>`_.

Next step
*********

:doc:`how_it_works` explains the ideas behind the simulation, one page at a time.
