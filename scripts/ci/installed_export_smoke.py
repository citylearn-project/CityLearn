# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Exercise the installed wheel, including the final KPI provenance manifest.

Run with ``python -I`` so the source tree cannot hide missing packaged modules.
"""

import argparse
import csv
import json
from importlib.metadata import version
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import citylearn
from citylearn.citylearn import CityLearnEnv
from citylearn.internal.ev_departure_audit import DEFINITION_VERSION


def check_sumo_converter():
    with TemporaryDirectory(prefix="citylearn-sumo-") as directory:
        path = Path(directory)
        (path / "stops.xml").write_text(
            '<stops><stopinfo id="ev" parkingArea="depot" started="60" ended="120"/></stops>',
            encoding="utf-8",
        )
        (path / "battery.xml").write_text(
            '<battery-export><timestep time="60"><vehicle id="ev" actualBatteryCapacity="7500" '
            'maximumBatteryCapacity="20000" energyCharged="0"/></timestep></battery-export>',
            encoding="utf-8",
        )
        (path / "initial.json").write_text('{"ev": 8000}', encoding="utf-8")
        subprocess.run(
            [sys.executable, "-I", "-m", "citylearn", "convert_sumo_trace", "stops.xml", "battery.xml",
             "--initial-charge-wh", "initial.json", "--charger", "depot", "schedule.csv",
             "--step-seconds", "60", "--steps", "3"],
            check=True,
            cwd=path,
        )
        with (path / "schedule.csv").open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert [row["electric_vehicle_charger_state"] for row in rows] == ["3", "1", "3"]
        assert float(rows[1]["electric_vehicle_trip_energy_kwh"]) == 0.5


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--schema", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source_root = Path(__file__).resolve().parents[2]
    installed_module = Path(citylearn.__file__).resolve()
    assert installed_module.parent != source_root / "citylearn", installed_module
    # pyproject.toml reads the version from citylearn/__init__.py; the built metadata must agree.
    assert version("citylearn") == citylearn.__version__, (version("citylearn"), citylearn.__version__)
    check_sumo_converter()

    env = CityLearnEnv(
        str(args.schema.resolve()),
        episode_time_steps=4,
        central_agent=False,
        render_directory=args.output.resolve(),
        export_kpis_on_episode_end=False,
        offline=True,
        random_seed=0,
    )
    try:
        env.reset()
        from citylearn.internal.balance_audit import IndependentBalanceAudit
        with IndependentBalanceAudit(env) as audit:
            while not (env.terminated or env.truncated):
                env.step([[0.0] * len(names) for names in env.action_names])
            assert audit.finish()['status'] == 'pass'
        env.export_final_kpis(filepath="installed_kpis.csv")
        output = Path(env.new_folder_path)
        assert (output / "installed_kpis.csv").is_file()
        manifest = json.loads((output / "installed_kpis.manifest.json").read_text())
        assert isinstance(manifest, dict) and manifest
        assert manifest['comparison_context']['definition_version'] == 'paired-experiment-v1'
        assert manifest['kpi_family_audit']['definition_version'] == 'kpi-families-audit-v1'
        assert manifest['temporal_reproducibility']['definition_version'] == 'temporal-evidence-v1'
        assert manifest['input_file_changes'] == {}
        assert manifest['runtime_versions']['numpy']
        assert manifest['reward']['resolved_class'] == 'citylearn.reward_function.RewardFunction'
        assert env.get_kpi_family_audit()['district']['executed_intervals_count'] > 0
        assert manifest['business_as_usual_reference']['definition_version'] == 'immediate-full-charge-v4'
        assert manifest['business_as_usual_reference']['evaluated']
        assert manifest['final_inventory'] is not None
        assert DEFINITION_VERSION in json.dumps(manifest)
        assert 'district_ev_departure_audit_target_coverage_ratio' in (output / 'installed_kpis.csv').read_text()
        service = json.loads((output / 'installed_kpis.deferrable_service.json').read_text())
        assert service['definition_version'] == 'deferrable-service-audit-v1'
        assert manifest['deferrable_service_audit']['definition_version'] == service['definition_version']
        assert 'district_deferrable_appliance_audit_offered_count' in (output / 'installed_kpis.csv').read_text()
        assert list(output.glob("exported_data_business_as_usual_ep*.csv"))
        print(f"Installed {citylearn.__version__}: KPI, BAU and manifest export passed")
    finally:
        env.close()


if __name__ == "__main__":
    main()
