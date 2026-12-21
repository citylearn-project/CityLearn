# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

import importlib

__version__ = '3.10.3'

# CityLearn does not configure logging. Without application configuration, Python's last-resort handler
# still prints WARNING and above to stderr; configure logging (e.g. logging.basicConfig) to see INFO.

_LAZY_EXPORTS = {
    "CityLearnEnv": ("citylearn.citylearn", "CityLearnEnv"),
    "MarketClearingResult": ("citylearn.market", "MarketClearingResult"),
    "MarketMechanism": ("citylearn.market", "MarketMechanism"),
    "MultiCommunityEnv": ("citylearn.multi_community", "MultiCommunityEnv"),
    "SettlementMechanism": ("citylearn.market", "SettlementMechanism"),
    "UniformDoubleAuction": ("citylearn.market", "UniformDoubleAuction"),
    "compare_exports": ("citylearn.comparison", "compare_exports"),
    "compare_manifests": ("citylearn.comparison", "compare_manifests"),
}

__all__ = [
    "CityLearnEnv",
    "MarketClearingResult",
    "MarketMechanism",
    "MultiCommunityEnv",
    "SettlementMechanism",
    "UniformDoubleAuction",
    "__version__",
    "compare_exports",
    "compare_manifests",
]


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        module_name, attr_name = _LAZY_EXPORTS[name]
        module = importlib.import_module(module_name)
        return getattr(module, attr_name)

    raise AttributeError(f"module 'citylearn' has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
