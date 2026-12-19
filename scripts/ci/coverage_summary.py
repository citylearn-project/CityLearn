# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Summarise statement and branch coverage from a coverage.py JSON report.

The weekly coverage workflow (``.github/workflows/coverage.yml``) measures both with ``--cov-branch`` and prints this
Markdown table in the run summary, so the two figures can be read separately: the ``TOTAL`` of the terminal report
combines them into one percentage.

Usage: python scripts/ci/coverage_summary.py COVERAGE_JSON
"""

import argparse
import json
from pathlib import Path


def coverage_rows(totals):
    """Return ``(label, covered, total)`` for the statements and branches in the ``totals`` of a JSON report."""

    return [
        ('Statements', totals['covered_lines'], totals['num_statements']),
        ('Branches', totals.get('covered_branches', 0), totals.get('num_branches', 0)),
    ]


def markdown_table(rows):
    """Return the rows as a Markdown table; a row without anything to cover shows ``n/a``."""

    lines = ['| Coverage | Covered | Total | Percent |', '|---|---:|---:|---:|']

    for label, covered, total in rows:
        percent = f'{100 * covered / total:.1f}%' if total else 'n/a'
        lines.append(f'| {label} | {covered} | {total} | {percent} |')

    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('coverage_json', type=Path, help='JSON report written by --cov-report=json:PATH.')
    args = parser.parse_args(argv)

    if not args.coverage_json.is_file():
        print(f'No coverage report at {args.coverage_json}.')
        return

    totals = json.loads(args.coverage_json.read_text(encoding='utf-8'))['totals']
    print(markdown_table(coverage_rows(totals)))


if __name__ == '__main__':
    main()
