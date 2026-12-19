# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Coverage CI helper: the weekly report states statement and branch coverage separately."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts' / 'ci'))

import coverage_summary

sys.path.remove(str(ROOT / 'scripts' / 'ci'))

WORKFLOW = ROOT / '.github' / 'workflows' / 'coverage.yml'


def test_summary_reports_statements_and_branches_separately(tmp_path, capsys):
    report = tmp_path / 'coverage.json'
    totals = dict(covered_lines=890, num_statements=1000, covered_branches=300, num_branches=400, percent_covered=85.0)
    report.write_text(json.dumps(dict(totals=totals)), encoding='utf-8')

    coverage_summary.main([str(report)])

    assert capsys.readouterr().out.splitlines() == [
        '| Coverage | Covered | Total | Percent |',
        '|---|---:|---:|---:|',
        '| Statements | 890 | 1000 | 89.0% |',
        '| Branches | 300 | 400 | 75.0% |',
    ]


def test_summary_without_branch_data_or_report(tmp_path, capsys):
    rows = coverage_summary.coverage_rows(dict(covered_lines=1, num_statements=2))
    assert coverage_summary.markdown_table(rows).splitlines()[-1] == '| Branches | 0 | 0 | n/a |'

    coverage_summary.main([str(tmp_path / 'missing.json')])
    assert capsys.readouterr().out.startswith('No coverage report at ')


def test_coverage_workflow_measures_branches_and_prints_the_summary():
    workflow = WORKFLOW.read_text(encoding='utf-8')
    assert '--cov-branch' in workflow and '--cov-report=json:' in workflow
    assert 'python scripts/ci/coverage_summary.py' in workflow and 'GITHUB_STEP_SUMMARY' in workflow
