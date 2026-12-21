# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Errors that name the installation command of a missing optional dependency."""

import os
from typing import TYPE_CHECKING, Union

if TYPE_CHECKING:
    import pandas as pd

TORCH_CPU_INSTALL = 'pip install torch --index-url https://download.pytorch.org/whl/cpu'


def missing_dependency(feature: str, package: str, extra: str) -> ImportError:
    """Return an ``ImportError`` that tells the user which CityLearn extra provides ``package``."""

    message = (
        f'{feature} needs {package}, which is an optional dependency of CityLearn. '
        f'Install it with: pip install "citylearn[{extra}]"'
    )

    if package == 'PyTorch':
        message += (
            f'. The default PyTorch wheels include several GB of CUDA libraries; for a CPU-only '
            f'PyTorch, run "{TORCH_CPU_INSTALL}" first.'
        )

    return ImportError(message)


def write_parquet(frame: 'pd.DataFrame', path: Union[str, os.PathLike]) -> None:
    """Write ``frame`` to a Parquet file without its index.

    Raises
    ------
    ImportError
        If no Parquet engine is installed. The message names the CityLearn extra that provides one.
    """

    try:
        frame.to_parquet(path, index=False)
    except ImportError as error:
        raise missing_dependency('Exporting to Parquet', 'pyarrow', 'parquet') from error
