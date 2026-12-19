# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Public agent base classes and reference rule-based controllers."""

import importlib

_LAZY_EXPORTS = {
    "Agent": ("citylearn.agents.base", "Agent"),
    "NoControlAgent": ("citylearn.agents.base", "NoControlAgent"),
    "BusinessAsUsualAgent": ("citylearn.agents.baseline", "BusinessAsUsualAgent"),
    "RBCBasicPolicy": ("citylearn.agents.baseline", "RBCBasicPolicy"),
    "RBCSmartPolicy": ("citylearn.agents.baseline", "RBCSmartPolicy"),
    "RBCCommunityPolicy": ("citylearn.agents.baseline", "RBCCommunityPolicy"),
    "RBCMarketPolicy": ("citylearn.agents.baseline", "RBCMarketPolicy"),
    "ZeroActionAgent": ("citylearn.agents.baseline", "ZeroActionAgent"),
    "RBC": ("citylearn.agents.rbc", "RBC"),
    "HourRBC": ("citylearn.agents.rbc", "HourRBC"),
    "BasicRBC": ("citylearn.agents.rbc", "BasicRBC"),
    "OptimizedRBC": ("citylearn.agents.rbc", "OptimizedRBC"),
    "BasicBatteryRBC": ("citylearn.agents.rbc", "BasicBatteryRBC"),
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = importlib.import_module(module_name)
        return getattr(module, attr_name)

    raise AttributeError(f"module 'citylearn.agents' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
