# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

import re
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from citylearn.exporter import EpisodeExporter


def test_parquet_exports_without_pyarrow_name_the_extra(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, 'pyarrow', None)
    env = SimpleNamespace(render_file_format='parquet', new_folder_path=str(tmp_path))
    exporter = EpisodeExporter(env)
    monkeypatch.setattr(exporter, 'ensure_output_dir', lambda: None)
    kpis = pd.DataFrame({'cost_function': ['cost'], 'name': ['District'], 'value': [1.0]})

    with pytest.raises(ImportError, match=re.escape('pip install "citylearn[parquet]"')):
        exporter.export_final_kpis(evaluated_kpis=kpis, include_business_as_usual=False)

    with pytest.raises(ImportError, match=re.escape('pip install "citylearn[parquet]"')):
        exporter._write_parquet_rows('series.parquet', [{'value': 1.0}])
