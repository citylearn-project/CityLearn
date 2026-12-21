# SPDX-License-Identifier: MIT
# Copyright Contributors to the CityLearn Project

"""Publish the canonical Markdown guides without maintaining duplicate copies."""

from pathlib import Path
import ast
from urllib.parse import urlsplit


def scorecard_names(root):
    tree = ast.parse((root / "citylearn/internal/kpi.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            if node.target.id == "SCORECARD_DEFAULT_KPIS":
                return ast.literal_eval(node.value)
    raise RuntimeError("SCORECARD_DEFAULT_KPIS was not found")


DATASET_ORIGINS = (
    # (name prefix, description); the first matching prefix wins.
    ("citylearn_challenge_2022_phase_all_plus_evs", "CityLearn Challenge 2022 buildings with EVs; the dataset of Get started"),
    ("citylearn_challenge_2022_phase_all_demand_response", "CityLearn Challenge 2022 buildings with demand-response requests"),
    ("citylearn_challenge_2022_phase_all_robustness", "CityLearn Challenge 2022 buildings with faults"),
    ("citylearn_challenge_2020", "CityLearn Challenge 2020"),
    ("citylearn_challenge_2021", "CityLearn Challenge 2021"),
    ("citylearn_challenge_2022", "CityLearn Challenge 2022"),
    ("citylearn_challenge_2023", "CityLearn Challenge 2023"),
    ("citylearn_three_phase", "Feature demonstration"),
    ("pt_rec_", "Portuguese renewable energy community ([Portugal REC datasets](portugal_rec_datasets.md))"),
    ("", "Neighbourhood"),
)
PARQUET_SUFFIXES = (".parquet", ".pq", ".parq")


def _schema_values(node, key):
    """Every value stored under `key` anywhere in a schema."""
    if isinstance(node, dict):
        for name, value in node.items():
            if name == key:
                yield value
            yield from _schema_values(value, key)
    elif isinstance(node, list):
        for value in node:
            yield from _schema_values(value, key)


def _enabled(section):
    return isinstance(section, dict) and bool(section.get("enabled", False))


def _duration(seconds):
    if seconds % 3600 == 0:
        return f"{seconds // 3600} h"
    if seconds % 60 == 0:
        return f"{seconds // 60} min"
    return f"{seconds} s"


def dataset_catalogue_rows(root):
    """One row per public dataset, read from its schema and files."""
    import json

    rows = []
    for directory in sorted((root / "data/datasets").iterdir()):
        path = directory / "schema.json"
        if not path.is_file():
            continue
        schema = json.loads(path.read_text(encoding="utf-8"))
        files = [file for file in directory.rglob("*") if file.is_file()]
        buildings = schema.get("buildings", {})
        step = int(schema["seconds_per_time_step"])
        rows_in_window = int(schema["simulation_end_time_step"]) - int(schema["simulation_start_time_step"]) + 1
        building_types = [str(b.get("type", "")) for b in buildings.values() if isinstance(b, dict)]
        features = []
        if schema.get("electric_vehicles_def"):
            features.append("EVs")
        if any(_schema_values(buildings, "deferrable_appliances")):
            features.append("flexible appliances")
        if any(_schema_values(buildings, "electrical_storage")):
            features.append("batteries")
        if any(value for key in ("cooling_storage", "heating_storage", "dhw_storage")
               for value in _schema_values(buildings, key)):
            features.append("thermal storage")
        if any(isinstance(limits, dict) and limits.get("per_phase") for limits in _schema_values(buildings, "limits")):
            features.append("phase limits")
        if _enabled(schema.get("demand_response")):
            features.append("demand response")
        if any(value is True for key in ("simulate_power_outage", "stochastic_power_outage")
               for value in _schema_values(buildings, key)):
            features.append("power outages")
        market = schema.get("community_market")
        if _enabled(market):
            kind = market.get("type", "settlement") if isinstance(market, dict) else "settlement"
            features.append({"settlement": "energy sharing", "uniform_double_auction": "peer-to-peer market"}.get(kind, "community market"))
        operations = {event.get("operation") for event in schema.get("topology_events") or [] if isinstance(event, dict)}
        if operations & {"add_member", "remove_member"}:
            features.append("members that change")
        elif schema.get("topology_mode") == "dynamic" or operations:
            features.append("equipment that changes")
        if _enabled(schema.get("robustness")):
            features.append("faults")
        if any("Dynamics" in name for name in building_types) or any(file.suffix == ".pth" for file in files):
            features.append("learned temperature model (PyTorch)")
        origin = next(text for prefix, text in DATASET_ORIGINS if directory.name.startswith(prefix))
        rows.append({
            "name": directory.name,
            "origin": origin,
            # A building with `include: false` is not a member at the start: it joins later or only lends equipment.
            "buildings": sum(1 for b in buildings.values() if not isinstance(b, dict) or b.get("include", True) is not False),
            "evs": len(schema.get("electric_vehicles_def") or {}),
            "step": _duration(step),
            "days": rows_in_window*step/86400,
            "format": "Parquet (pyarrow)" if any(file.suffix in PARQUET_SUFFIXES for file in files) else "CSV",
            "size_mb": sum(file.stat().st_size for file in files)/1.0e6,
            "features": features,
        })
    return rows


def dataset_catalogue(root):
    lines = [
        "# Dataset catalogue", "",
        "Every public dataset, with its size and what it contains. To choose one, start with the",
        "families on [Datasets and benchmarks](../datasets.rst).", "",
        "Pass a name to `CityLearnEnv` to download and keep the dataset on first use; the size",
        "is the download. *Default window* is the period that the schema simulates, which",
        "`simulation_start_time_step` and `simulation_end_time_step` can shorten; `episode_time_steps`",
        "splits it into episodes. *Buildings* counts the members at the start; a building that joins",
        "later or only lends equipment is not counted.",
        "Parquet datasets need `pip install \"citylearn[parquet]\"`, and datasets with a learned",
        "temperature model need PyTorch; see [Install CityLearn](../installation.rst).", "",
        "## All public datasets", "",
        "| Dataset | Origin | Buildings | EVs | Step | Default window | Format | Size | Features |",
        "|---|---|---:|---:|---:|---:|---|---:|---|",
    ]
    for row in dataset_catalogue_rows(root):
        days = row["days"]
        window = f"{days:.0f} days" if days >= 1.5 else f"{days*24:.0f} h"
        size = f"{row['size_mb']:.0f} MB" if row["size_mb"] >= 1 else "< 1 MB"
        lines.append(
            f"| `{row['name']}` | {row['origin']} | {row['buildings']} | {row['evs']} | {row['step']} | {window} "
            f"| {row['format']} | {size} | {', '.join(row['features']) or '-'} |"
        )
    lines += ["", "To build your own dataset, see the [Dataset reference](dataset_reference.md).", ""]
    return "\n".join(lines)


def _slug(title):
    """Heading anchor of a Markdown title, as MyST and GitHub write it."""
    return "".join(c for c in title.lower() if c.isalnum() or c in "- _").strip().replace(" ", "-")


def kpi_reference_sections(root):
    """The section of ``docs/kpis_reference.md`` under each second-level heading: {title: Markdown text}."""
    sections, title, fenced = {}, None, False
    for line in (root / "docs/kpis_reference.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("```"):
            fenced = not fenced
        if not fenced and line.startswith("## "):
            title = line[3:].strip()
            sections[title] = []
        elif title is not None:
            sections[title].append(line)
    return {title: "\n".join(lines).strip() for title, lines in sections.items()}


def _calculation(section):
    """A section of the KPI reference as it reads inside a family page."""
    import re

    local = {_slug(line.lstrip("#").strip()) for line in section.splitlines() if line.startswith("###")}

    def link(match):
        return match.group(0) if match.group(1) in local else f"](kpis_reference.md#{match.group(1)})"

    return re.sub(r"\]\(#([^)]+)\)", link, section)


def kpi_family_pages():
    """One page for each KPI family of the catalogue: {page name: Markdown text}."""
    from citylearn.internal.kpi_catalogue import kpi_entries, load

    reference = kpi_reference_sections(Path(__file__).resolve().parents[3])

    families = load()
    names = {name: family for name, (family, _) in kpi_entries(families).items()}
    # The pages follow the sections of the KPIs reference, their parent in the menu, so that "Next" walks the menu.
    order = list(reference)
    families = sorted(families, key=lambda family: order.index(family["title"]["en"]))
    pages = {}
    for index, family in enumerate(families):
        title = family["title"]["en"]
        full = sorted(name for name, family_id in names.items() if family_id == family["id"])
        levels = sorted({level for kpi in family["kpis"] for level in kpi["levels"]})
        lines = [
            f"# KPIs: {title}", "",
            " ".join(family["intro"]["en"].split()), "",
            "| | |", "|---|---|",
            f"| KPIs in this family | {len(full)} |",
            f"| Levels | {', '.join(levels)} |",
            "| Formulas | [How it is calculated](#how-it-is-calculated), below |", "",
            "## The KPIs", "",
            "A name starts with its level, `building_` or `district_`. In a name, `{a,b}` stands for each",
            "alternative and `{,_x}` for a part that can be absent. Which rows appear in a run depends on what",
            "the community contains.", "",
        ]

        def entry(kpi):
            meaning = " ".join(str(kpi["en"]).split())
            return [f"`{kpi['names']}`", "", f"> {kpi['unit']}; {' and '.join(kpi['levels'])} rows. {meaning}", ""]

        current = [kpi for kpi in family["kpis"] if kpi.get("status") is None]
        older = [kpi for kpi in family["kpis"] if kpi.get("status") is not None]
        for kpi in current:
            lines += entry(kpi)
        lines += [
            "## How it is calculated", "",
            f"The formulas and the rules of this family. The same text is the section \"{title}\" of the",
            f"[KPIs reference](kpis_reference.md#{_slug(title)}), which also has the rules shared by all the families.", "",
            _calculation(reference[title]), "",
        ]
        if older:
            lines += [
                "## Older names", "",
                "These rows are kept so that existing studies still run. A new study uses the name given as",
                "the replacement.", "",
            ]
            for kpi in older:
                lines += [f"`{kpi['names']}`", "", f"> Use `{kpi['replacement']}` instead.", ""]
        lines += ["## Every name", "", "```text", *full, "```", "", "## Next", ""]
        following = families[(index + 1) % len(families)]
        if index + 1 < len(families):
            lines.append(f"[KPIs: {following['title']['en']}](kpi_family_{following['id']}.md)")
        else:
            lines.append("This is the last family. The [KPI catalogue](KPI_V2_TREE.md) lists every name with its meaning.")
        pages[f"kpi_family_{family['id']}"] = "\n".join(lines) + "\n"
    return pages


def kpi_family_toctree():
    """The hidden menu of the KPI family pages, in the order of the sections of the KPIs reference."""
    menu = (Path(__file__).resolve().parents[1] / "kpis.rst").read_text(encoding="utf-8")
    cards = [line.split("|") for line in menu.splitlines() if line.startswith("   guides/kpi_family_")]
    order = list(kpi_reference_sections(Path(__file__).resolve().parents[3]))
    cards = sorted(cards, key=lambda card: order.index(card[1].strip()))
    entries = [f"{title.strip()} <{page.strip().removeprefix('guides/')}>" for page, title, *_ in cards]
    return "\n".join(["```{toctree}", ":hidden:", ":maxdepth: 1", "", *entries, "```"])


def website_guide_content(content):
    """Adapt a canonical Markdown guide to its place on the website."""
    # The website copy lives two levels deeper than the canonical Markdown file.
    return content.replace("(../assets/", "(../../../assets/")


def prepare_guides(app):
    root = Path(app.confdir).parents[1]
    source = root / "docs"
    destination = Path(app.srcdir) / "guides"
    destination.mkdir(exist_ok=True)
    for path in sorted(source.glob("*.md")):
        if path.name == "retired_datasets.md":
            continue
        content = website_guide_content(path.read_text(encoding="utf-8"))
        (destination / path.name).write_text(content, encoding="utf-8")
    names = scorecard_names(root)
    lines = [
        "# Names in the default scorecard", "",
        "The rows that `env.scorecard()` returns, listed here by level: the whole community (`district`)",
        "and each building. [How to read the scorecard](scorecard.md) explains them, and the",
        "[KPIs reference](kpis_reference.md) defines each one. `env.evaluate_v2()` returns every KPI.", "",
    ]
    for level in ("district", "building"):
        lines += ["## " + level.capitalize(), ""]
        lines += ["- `" + name + "`" for name in names if name.startswith(level + "_")]
        lines += [""]
    lines += ["## Next", "", "[What you can simulate](../features.rst), the parts that a community can have.", ""]
    (destination / "scorecard_kpi_names.md").write_text("\n".join(lines), encoding="utf-8")
    # The family pages are reference pages: in the menu they sit under the KPIs reference. The menu goes
    # before the first section, so that the pages hang from the page itself and not from its last section.
    reference = destination / "kpis_reference.md"
    head, first_section, rest = reference.read_text(encoding="utf-8").partition("\n## ")
    reference.write_text(head + "\n" + kpi_family_toctree() + "\n" + first_section + rest, encoding="utf-8")
    (destination / "dataset_catalogue.md").write_text(dataset_catalogue(root), encoding="utf-8")
    for name, content in kpi_family_pages().items():
        (destination / f"{name}.md").write_text(content, encoding="utf-8")


def setup(app):
    app.connect("builder-inited", prepare_guides)
    app.connect("html-page-context", guide_source_link)
    app.connect("doctree-resolved", local_site_links)
    return {"version": "1", "parallel_read_safe": True, "parallel_write_safe": True}


def guide_source_link(app, pagename, templatename, context, doctree):
    """Point edit links at maintained sources, not generated guide copies."""
    if not pagename.startswith("guides/"):
        return
    if pagename in ("guides/scorecard_kpi_names", "guides/dataset_catalogue") or pagename.startswith("guides/kpi_family_"):
        context["display_github"] = False
    else:
        context["meta"] = dict(context.get("meta") or {})
        context["meta"]["github_url"] = (
            "https://github.com/citylearn-project/CityLearn/blob/master/docs/"
            + pagename.removeprefix("guides/") + ".md"
        )


def local_site_links(app, doctree, docname):
    """Keep canonical website links inside local/offline documentation builds."""
    from docutils import nodes

    if app.builder.format != "html":
        return
    for node in doctree.findall(nodes.reference):
        url = urlsplit(node.get("refuri", ""))
        if url.netloc not in ("www.citylearn.net", "citylearn.net"):
            continue
        target = url.path.lstrip("/")
        target = target[:-5] if target.endswith(".html") else target
        target = target or "index"
        if target in app.env.found_docs and not url.query:
            node["refuri"] = app.builder.get_relative_uri(docname, target)
            if url.fragment:
                node["refuri"] += "#" + url.fragment
