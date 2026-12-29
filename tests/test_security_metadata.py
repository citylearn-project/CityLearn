# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""OpenSSF Scorecard workflow and Security Insights metadata checks."""

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
CODEQL_WORKFLOW = ROOT / '.github' / 'workflows' / 'codeql.yml'
SCORECARD_WORKFLOW = ROOT / '.github' / 'workflows' / 'scorecard.yml'
SECURITY_INSIGHTS = ROOT / '.github' / 'security-insights.yml'
PINNED_ACTION_RE = re.compile(r'^[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+@[0-9a-f]{40}$')


def _collect_strings(node):
    if isinstance(node, dict):
        for key, value in node.items():
            yield key, value
            yield from _collect_strings(value)
    elif isinstance(node, list):
        for item in node:
            yield from _collect_strings(item)


def test_codeql_workflow_pins_actions_and_analyses_python_on_master_and_pull_requests():
    workflow = yaml.safe_load(CODEQL_WORKFLOW.read_text(encoding='utf-8'))
    triggers = workflow.get('on') or workflow.get(True)
    assert triggers['push']['branches'] == ['master']
    assert triggers['pull_request']['branches'] == ['master']
    assert 'schedule' in triggers
    assert workflow['permissions'] == {'contents': 'read'}

    job = workflow['jobs']['analyze']
    assert job['permissions'] == {
        'actions': 'read',
        'contents': 'read',
        'security-events': 'write',
    }

    steps = job['steps']
    assert len(steps) == 3

    for step in steps:
        assert PINNED_ACTION_RE.match(step['uses']), step['uses']

    init_step = next(step for step in steps if step['uses'].startswith('github/codeql-action/init@'))
    assert init_step['with']['languages'] == 'python'
    assert init_step['with']['build-mode'] == 'none'

    analyze_step = next(step for step in steps if step['uses'].startswith('github/codeql-action/analyze@'))
    assert analyze_step['with']['category'] == '/language:python'


def test_scorecard_workflow_pins_actions_and_targets_master():
    workflow = yaml.safe_load(SCORECARD_WORKFLOW.read_text(encoding='utf-8'))
    triggers = workflow.get('on') or workflow.get(True)
    assert triggers['push']['branches'] == ['master']
    assert 'schedule' in triggers
    assert 'branch_protection_rule' in triggers
    assert workflow['permissions'] == {}

    job = workflow['jobs']['analysis']
    assert job['permissions'] == {
        'contents': 'read',
        'security-events': 'write',
        'id-token': 'write',
    }

    steps = job['steps']
    assert len(steps) == 4

    for step in steps:
        assert PINNED_ACTION_RE.match(step['uses']), step['uses']

    scorecard_step = next(step for step in steps if step['uses'].startswith('ossf/scorecard-action@'))
    assert scorecard_step['with']['publish_results'] is True


def test_every_workflow_declares_least_privilege_top_level_permissions():
    workflows = sorted((ROOT / '.github' / 'workflows').glob('*.yml'))
    assert workflows

    for path in workflows:
        workflow = yaml.safe_load(path.read_text(encoding='utf-8'))
        assert 'permissions' in workflow, path.name
        assert workflow['permissions'] in ({}, {'contents': 'read'}), f'{path.name}: {workflow["permissions"]}'


def test_security_insights_declares_osps_baseline_fields_over_https():
    insights = yaml.safe_load(SECURITY_INSIGHTS.read_text(encoding='utf-8'))
    assert insights['header']['schema-version'] == '2.2.0'

    project = insights['project']
    assert project['name'] == 'CityLearn'
    assert len(project['repositories']) == 1
    assert project['repositories'][0]['url'] == 'https://github.com/citylearn-project/CityLearn'
    assert project['vulnerability-reporting']['reports-accepted'] is True
    assert project['documentation']['detailed-guide'] == 'https://www.citylearn.net/'
    assert project['documentation']['code-of-conduct'].endswith('/CODE_OF_CONDUCT.md')

    repository = insights['repository']
    assert repository['status'] == 'active'
    assert len(repository['release']['distribution-points']) >= 2
    assert any(c.get('email') for c in repository['security']['champions'])

    tools = {tool['name']: tool for tool in repository['security']['tools']}
    assert tools['CodeQL']['type'] == 'SAST'
    assert tools['CodeQL']['integration']['ci'] is True

    for key, value in _collect_strings(insights):
        if isinstance(value, str) and (key in ('url', 'uri', 'homepage', 'roadmap', 'policy', 'evidence') or value.startswith('http')):
            assert value.startswith('https://'), f'{key}: {value}'
