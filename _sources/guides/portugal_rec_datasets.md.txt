# Portugal REC datasets

Four synthetic datasets of Portuguese renewable energy communities (RECs), with
4, 15, 30 and 100 residential and commercial members. They cover the years 2023
and 2024 in steps of 15 minutes. The demand and the PV generation of each
member come with its EV charging sessions and appliance requests, and with the
weather, the prices and the carbon intensity.

Some scenarios add members that join and leave, lower import limits, grid
interruptions, equipment faults and missing observations, each one labelled.
Comparison scenarios remove one condition at a time and keep every other input.
A controller can therefore be tested on whether it keeps delivering the
requested services, on the same inputs every time.

The datasets are edition v3.4 of the dataset *Synthetic electricity demand and
flexibility datasets for Portuguese energy communities* (Fonseca et al.). The
field `dataset_contract_version` of each schema reads
`"portugal-native-2023-2024-v3.3"`: it names the format of the schema and the
data, which has not changed since edition v3.3. The time series are Parquet
files, so install CityLearn with the `parquet` extra:
`pip install "citylearn[parquet]"`.

## Datasets

REC-4 and REC-15 are residential. REC-30 and REC-100 add commercial members,
charging at the workplace and visiting vehicles.

| | REC-4 | REC-15 | REC-30 | REC-100 |
|---|---:|---:|---:|---:|
| Dataset name | `pt_rec_4` | `pt_rec_15` | `pt_rec_30` | `pt_rec_100` |
| Residential / commercial members | 4 / 0 | 15 / 0 | 24 / 6 | 80 / 20 |
| Three-phase connections | 0 | 1 | 7 | 28 |
| Sum of import limits (kW) | 28.8 | 107.0 | 324.3 | 1,168.4 |
| Members with PV / capacity (kWp) | 1 / 3.8 | 4 / 16.8 | 10 / 89.5 | 36 / 312.5 |
| Members with batteries / capacity (kWh) | 1 / 10.2 | 1 / 10.2 | 3 / 25.6 | 20 / 220.2 |
| Chargers (kW) | 2 (3.7-7.4) | 6 (3.7-7.4) | 15 (3.7-22.1) | 65 (3.7-22.1) |
| EVs: resident / visitor | 2 / 0 | 6 / 0 | 9 / 10 | 37 / 48 |
| Appliances: controlled / fixed | 2 / 5 | 10 / 18 | 19 / 27 | 64 / 84 |
| Download size | 7 MB | 13 MB | 84 MB | 113 MB |

These are the members and equipment of the Normal scenarios; Topology,
Combined and All-in add or remove some of them. Most members have a
single-phase connection, most often with an import limit of 6.9 kW. Some larger
homes and commercial members have three-phase connections of up to 82.8 kW.

## Scenarios

A scenario is a schema that chooses the members, the period, the data files and
the events. Its file paths are relative to the dataset folder, so the scenarios
share the same records. The `schema.json` at the root of each dataset is a copy
of its Normal scenario.

| Scenario | Dataset | Schema in `evaluation/` | Conditions |
|---|---|---|---|
| REC-4 Normal | `pt_rec_4` | `rec_4.json` | Ordinary conditions |
| REC-15 Normal | `pt_rec_15` | `rec_15.json` | Ordinary conditions |
| REC-30 Normal | `pt_rec_30` | `rec_30_normal.json` | Ordinary conditions |
| REC-30 Topology | `pt_rec_30` | `rec_30_topology.json` | Members and equipment that change |
| REC-30 Safety | `pt_rec_30` | `rec_30_safety.json` | Lower import limits for some members |
| REC-30 Robustness | `pt_rec_30` | `rec_30_robustness.json` | Faults and grid interruptions |
| REC-30 Combined | `pt_rec_30` | `rec_30_combined.json` | Topology, Safety and Robustness together |
| REC-100 Normal | `pt_rec_100` | `rec_100_normal.json` | Ordinary conditions |
| REC-100 All-in | `pt_rec_100` | `rec_100_allin.json` | Members that change, faults, grid interruptions and demand response |

Six comparison scenarios in `evaluation/references/` each remove one condition
from a main scenario. Every other input file, including every service request,
is the same. *No disturbances* removes the faults and the grid interruptions
together.

| Comparison | Of | Change |
|---|---|---|
| `rec_30_combined_no_disturbances`, `rec_100_allin_no_disturbances` | Combined, All-in | Removes the faults and the grid interruptions |
| `rec_30_combined_nominal_limits` | Combined | Restores the import limits of the three restricted members |
| `rec_100_allin_no_dr` | All-in | Removes the demand-response requests |
| `rec_30_topology_frozen_2024`, `rec_100_allin_frozen_2024` | Topology, All-in | Keeps the membership changes of 2023 and removes those of 2024 |

To tune a controller on 2023 and evaluate it on 2024, end the simulation window
at step 35039, the last interval of 2023 in UTC.

The Safety scenario lowers import limits only; it does not model voltage,
protection or the safety of each phase of the network. The Robustness, Combined
and All-in scenarios label their faults; withhold these labels from the
controller in a study of fault detection.

## Load a scenario

Pass a dataset name to load its Normal scenario. The first call downloads the
dataset into the cache. To load another scenario, pass the path of its schema
in the dataset folder:

```python
from pathlib import Path

from citylearn.citylearn import CityLearnEnv
from citylearn.data import DataSet

# The Normal scenario of REC-30, for one day of 96 steps of 15 minutes.
env = CityLearnEnv("pt_rec_30", episode_time_steps=96)
print(len(env.buildings), "members,", env.seconds_per_time_step, "s per step,", env.interface, "interface")
env.close()

# Another scenario of the same dataset: its schema is in the evaluation folder.
folder = Path(DataSet().get_dataset("pt_rec_30")).parent
env = CityLearnEnv(str(folder / "evaluation" / "rec_30_combined.json"), episode_time_steps=96)
print(len(env.buildings), "members,", env.seconds_per_time_step, "s per step,", env.interface, "interface")
env.close()
```

It prints:

```text
30 members, 900 s per step, entity interface
26 members, 900 s per step, entity interface
```

Every scenario uses the entity interface and turns on [energy sharing](feature_energy_sharing.md)
(`community_market` with `type: "settlement"`).
Combined starts with 26 of its members; the others join later. Begin with a
short window, such as one day, before a run of two years. A window of 96
states gives 95 actions.

## Conventions

- **Calendar.** 70,176 time stamps, each at the start of its interval, from 1
  January 2023 00:00 UTC to 31 December 2024 23:45 UTC. A day in Lisbon has 92
  or 100 intervals when the clocks change. The `month`, `hour` and `minutes`
  columns are in Lisbon time, and so are the exported time stamps, with their
  UTC offset (`2023-06-27T03:00:00+01:00`). The `day_type` column is the
  weekday in Lisbon, 1 Monday to 7 Sunday, and 8 on the public holidays that
  fall from Monday to Friday: the national holidays and 13 June, the holiday
  of the city of Lisbon. A holiday on a Saturday or a Sunday keeps 6 or 7.
- **Units.** Demand, PV and appliance profiles in kWh per interval (multiply by
  four for the average kW); battery capacity in kWh; power limits in kW;
  prices in EUR/kWh; carbon intensity in kg CO2e/kWh; SOC as a fraction.
  Missing observations are -9999.
- **Yearly figures.** The yearly figures in the catalogues are for 2023; the
  time series cover both years.
- **Charging sessions.** A session runs from its arrival interval up to, but
  not including, its departure interval. Sessions still connected at the end
  of the record are cut there; the end of the file is not a deadline.
- **Advance information.** Each charger announces an arriving vehicle one hour
  (four intervals) ahead, with its expected arrival time and SOC. When it
  connects, each session gives its departure time and its target SOC.
- **Prices.** Buying from the grid costs `max(Portuguese OMIE day-ahead price
  / 1000, 0)` EUR/kWh, without network tariffs, taxes or retail margins.
  Energy exchanged inside the community is settled at 80 % of that price, and
  energy sold to the grid is worth nothing.
- **Names.** The names of members and equipment are unique within a dataset
  only.

## Schema settings

- **Fault labels.** `rec_30_robustness.json`, `rec_30_combined.json`,
  `rec_100_allin.json` and the comparisons that keep their faults turn faults
  on (`robustness.enabled: true`). The controller receives the labels in
  `observations["meta"]["robustness"]` and
  `observations["meta"]["runtime_status"]`. The `robustness_*` columns of the
  `district` table stay off unless you turn on `entity_robustness`.
- **Demand-response columns.** Every schema of `pt_rec_30` and `pt_rec_100`
  turns on the `entity_demand_response` bundle, also where there are no
  requests. The `dr_*` columns of the `district` table are then 0, so the
  tables have the same shape in every scenario.
  `observations["meta"]["demand_response"]` appears only when demand response
  is on.
- **Physics checks.** All 19 schemas set `physics_invariant_checks: true`,
  which checks the physical balances at each step and makes each step slower.
  Pass `physics_invariant_checks=False` to `CityLearnEnv` when you train and do
  not need the checks.
- **Forecast settings.** `derived_forecasts.cold_start: "current_step"` is read
  as `"previous_step"`, so the forecasts use only past data. The keys
  `price_publication_time_local` and `price_unpublished_fallback` come from the
  generator of the data; CityLearn does not read them.

## Folder contents

CityLearn ships only the files that the schemas read:

| Path | Contents |
|---|---|
| `schema.json` | Copy of the Normal scenario |
| `evaluation/*.json`, `evaluation/references/*.json` | Main and comparison scenarios |
| `evaluation/native_inputs/<scenario>/` | Member time series, chargers and appliance schedules of each scenario |
| `evaluation/campaign_2024/` | Inputs for the members and equipment of 2024 |
| `evaluation/events/` | Fault events |
| `shared/` | Weather, OMIE price and carbon intensity |
| `catalogs/`, `deferrables/` | Activity catalogues and appliance profiles read by the schemas |

The data tables described in the article (member end uses, charging sessions,
appliance requests, catalogues), the provenance records, the checksums and the
documentation are in the dataset deposit, not in CityLearn. The `2023` in some
internal paths comes from the generator.

## Report results

Report energy, cost and carbon together with the service delivered: lower
consumption can come from a vehicle that left below its target or an appliance
that never ran. Evaluate the service of each request: the EV energy delivered
against the energy requested, and each appliance start against its window and
deadline.

| Limitation | Consequence |
|---|---|
| Designed inventories; members shared between datasets | Suitable for controlled comparisons; not representative of Portuguese RECs, and the datasets are not independent samples. |
| Prescribed charging targets and appliance windows | Service requirements are modelling assumptions, not measured user preferences. |
| Residential demand 30-36 % above SHEERM measurements | Self-sufficiency is likely lower than for the measured homes; normalise or test sensitivity where absolute levels matter. |
| Longer EV connections than in measured sessions | May favour controllers that schedule charging. |
| Arrival SOC prescribed for each charging session | Travel continuity over consecutive days is not tested. |
| Experimental price rules; average carbon intensity | Results are not savings under a real tariff or marginal emission reductions. |
| Event rates derived from pilot communities | Robustness studies should also vary them. |

## Licence and attribution

The authors' original data and documentation are licensed under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Give appropriate credit,
link to the licence and indicate changes. CC BY 4.0 is not a blanket licence for
the collection: material derived from third-party sources keeps its own terms.

| Source | Use | Terms |
|---|---|---|
| [OMIE](https://www.omie.es/) Portuguese day-ahead prices | Transformed price benchmark (converted, floored at zero); not original OMIE observations | OMIE public-information terms; credit the source |
| [REN](https://datahub.ren.pt/en/api-instructions), [REE](https://www.ree.es/en/datos/apidata) and [APA](https://apambiente.pt/clima/fator-de-emissao-de-gases-de-efeito-de-estufa-para-eletricidade-produzida-em-portugal) | Calculated carbon-intensity series | Provider terms; raw responses not included |
| [PVGIS](https://joint-research-centre.ec.europa.eu/photovoltaic-geographical-information-system-pvgis_en), European Commission JRC | Irradiance and weather inputs | JRC free-use terms; acknowledgement requested |
| [ERA5](https://doi.org/10.24381/cds.adbb2d47) via [Open-Meteo](https://open-meteo.com/) | Humidity and weather | CC BY 4.0; credit Copernicus C3S and Open-Meteo |
| [E-REDES](https://www.e-redes.pt/) standard consumption profiles | Historical household prior | Provider terms; source workbooks not included |
| [SHEERM](https://doi.org/10.5281/zenodo.13972210) | Calibration and comparison of household load | CC BY 4.0 |
| [REFIT](https://doi.org/10.5281/zenodo.5063428), Murray and Stankovic | Domestic appliance programmes | CC BY 4.0 |
| [Building Data Genome 2](https://doi.org/10.1038/s41597-020-00712-x) | Commercial calibration statistics only | Upstream BDG2 licence; no hourly extracts included |
| [SINTEF residential EV charging](https://doi.org/10.5281/zenodo.13896176), [FIKElectricity](https://doi.org/10.1038/s41597-023-02698-8) | Comparison | CC BY 4.0 |

The dataset deposit holds the licence of each file, the full attribution, the
generator and the tools to rebuild the data, the data dictionary and the
validation reports.

## Citation

When you use the data, cite the dataset and its article:

- Fonseca et al., *Synthetic electricity demand and flexibility datasets for
  Portuguese energy communities*, dataset edition v3.4. Zenodo, DOI
  10.5281/zenodo.24182353 (reserved; it resolves once the record is published,
  so it is not linked yet).
- Fonseca et al., "Synthetic electricity demand and flexibility datasets for
  Portuguese energy communities", *Scientific Data* (under review).
