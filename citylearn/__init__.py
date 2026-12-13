import importlib

__version__ = '3.9.3'

# CityLearn does not configure logging. Without application configuration, Python's last-resort handler
# still prints WARNING and above to stderr; configure logging (e.g. logging.basicConfig) to see INFO.

_LAZY_EXPORTS = {
    "CityLearnEnv": ("citylearn.citylearn", "CityLearnEnv"),
    "CityLearnParallelEnv": ("citylearn.parallel_env", "CityLearnParallelEnv"),
    "MultiCommunityEnv": ("citylearn.multi_community", "MultiCommunityEnv"),
    "MultiCommunityParallelEnv": ("citylearn.multi_community", "MultiCommunityParallelEnv"),
    "compare_exports": ("citylearn.comparison", "compare_exports"),
    "compare_manifests": ("citylearn.comparison", "compare_manifests"),
}

__all__ = [
    "CityLearnEnv",
    "CityLearnParallelEnv",
    "MultiCommunityEnv",
    "MultiCommunityParallelEnv",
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
