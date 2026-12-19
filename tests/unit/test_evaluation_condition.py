# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""EvaluationCondition lists the evaluation conditions only."""

from citylearn.citylearn import EvaluationCondition


def test_members_are_the_conditions():
    assert [condition.name for condition in EvaluationCondition] == [
        'WITH_STORAGE_AND_PV',
        'WITHOUT_STORAGE_BUT_WITH_PV',
        'WITHOUT_STORAGE_AND_PV',
        'WITHOUT_STORAGE_AND_PARTIAL_LOAD_BUT_WITH_PV',
        'WITHOUT_STORAGE_AND_PARTIAL_LOAD_AND_PV',
    ]


def test_no_member_name_starts_with_an_underscore():
    assert [name for name in EvaluationCondition.__members__ if name.startswith('_')] == []


def test_values_and_aliases_are_unchanged():
    assert {name: condition.value for name, condition in EvaluationCondition.__members__.items()} == {
        'WITH_STORAGE_AND_PV': '',
        'WITHOUT_STORAGE_BUT_WITH_PV': '_without_storage',
        'WITHOUT_STORAGE_AND_PV': '_without_storage_and_pv',
        'WITH_STORAGE_AND_PARTIAL_LOAD_AND_PV': '',
        'WITHOUT_STORAGE_BUT_WITH_PARTIAL_LOAD_AND_PV': '_without_storage',
        'WITHOUT_STORAGE_AND_PARTIAL_LOAD_BUT_WITH_PV': '_without_storage_and_partial_load',
        'WITHOUT_STORAGE_AND_PARTIAL_LOAD_AND_PV': '_without_storage_and_partial_load_and_pv',
    }
    assert EvaluationCondition.WITH_STORAGE_AND_PARTIAL_LOAD_AND_PV is EvaluationCondition.WITH_STORAGE_AND_PV
    assert EvaluationCondition.WITHOUT_STORAGE_BUT_WITH_PARTIAL_LOAD_AND_PV is EvaluationCondition.WITHOUT_STORAGE_BUT_WITH_PV
