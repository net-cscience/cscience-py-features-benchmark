"""Private, offline development reports. All paired rows use the same gallery and placements."""

import csv
import html
import json
from collections import Counter, defaultdict
from dataclasses import asdict

import numpy as np

from ..dataset import save
from ..study import write_table
from .evaluation import CONTROLS, paired_interval
from .inputs import SCENARIOS, SEED, TRIALS

REFERENCE = {
    "mvk-full-v1": {
        "text": (0.8414, 0.662),
        "matched-crop-25": (0.7938, 0.621),
        "context-25": (0.8424, 0.699),
        "context-50": (0.8064, 0.701),
    },
    "lhe-full-v1": {
        "text": (0, 0.004),
        "matched-crop-25": (0.122, 0.099),
        "context-25": (0.195, 0.114),
        "context-50": (0.2163, 0.083),
    },
}
UNRESTRICTED = {"mvk-full-v1": 0.7562, "lhe-full-v1": 0.17125}


def coverage(gallery, variant, frames, counts, large, tables):
    needed = [Counter(pin["label"] for pin in q["pins"]) for q in gallery.queries]
    eligible = 0
    for query, required in zip(gallery.queries, needed, strict=True):
        frame = frames.get(query["target"], {})
        eligible += all(len(frame.get(k, ())) >= n for k, n in required.items())
    for label in sorted(set(gallery.labels) | set(counts) | {k for counter in needed for k in counter}):
        matches = [
            len(frames.get(q["target"], {}).get(label, ())) >= counter[label]
            for q, counter in zip(gallery.queries, needed, strict=True)
            if label in counter
        ]
        tables["coverage"].append(
            {
                "dataset": gallery.dataset,
                "variant": variant,
                "label": label,
                "target_queries": len(matches),
                "sufficient_instances": sum(matches),
                "frames": counts[label],
                "large_frames": large[label],
            }
        )
    return eligible


def pair(tables):
    baseline_groups = {
        r["subgroup"]: r for r in tables["subgroups"] if (r["variant"], r["rule"]) == ("supplied", "spot")
    }
    for row in tables["subgroups"]:
        baseline = baseline_groups.get(row["subgroup"])
        row["hit5_change_vs_spot"] = row["noisy_hit_at_5"] - baseline["noisy_hit_at_5"] if baseline else None
    by_run = defaultdict(dict)
    for r in tables["per_query"]:
        by_run[r["variant"], r["rule"]][r["query"]] = r
    costs = {(r["variant"], r["rule"]): r for r in tables["comparison"]}
    for key, queries in by_run.items():
        variant, rule = key
        comparators = [(variant, "fixed"), ("text", "fixed"), ("supplied", "spot")]
        if rule == "floor-05":
            comparators.append((variant, "saved-selector"))
        for baseline in dict.fromkeys(comparators):
            if baseline == key or baseline not in by_run:
                continue
            other = by_run[baseline]
            if queries.keys() != other.keys():
                raise ValueError("Unpaired queries")
            for metric in ("noisy_hit_at_5", "noisy_mrr", "noisy_hit_at_1", "exact_mrr"):
                changes = np.array([queries[q][metric] - other[q][metric] for q in queries])
                groups = np.array([r["group"] for r in queries.values()])
                lo, hi = paired_interval(changes, groups)
                regressions = [g for g in sorted(set(groups)) if changes[groups == g].mean() < 0]
                costs_delta = {}
                for field in ("index_bytes", "inference_s", "decode_s", "postprocess_s"):
                    a, b = costs[key][field], costs[baseline][field]
                    costs_delta["delta_" + field] = None if a is None or b is None else a - b
                tables["paired"].append(
                    dict(
                        variant=variant,
                        rule=rule,
                        baseline="/".join(baseline),
                        metric=metric,
                        groups=len(set(groups)),
                        delta=changes.mean(),
                        low95=lo,
                        high95=hi,
                        regressions=regressions,
                        **costs_delta,
                    )
                )


def historical(gallery, tables):
    name = gallery.experiment.name
    if name not in REFERENCE:
        return
    lookup = {(r["variant"], r["rule"]): r for r in tables["comparison"]}
    for variant, (hit, mrr) in REFERENCE[name].items():
        for rule in ("floor-05", "saved-selector") if variant == "context-25" else ("floor-05",):
            target, rr = (hit, mrr) if rule == "floor-05" else (UNRESTRICTED[name], None)
            row = lookup.get((variant, rule))
            status = "unverified"
            if row:
                ok = abs(row["noisy_hit_at_5"] - target) <= 0.00005001 and (
                    rr is None or abs(row["noisy_mrr"] - rr) <= 0.00050001
                )
                status = "matches rounding" if ok else "mismatch, inspect grid, provenance and folds"
            tables["historical"].append(
                {
                    "variant": variant,
                    "rule": rule,
                    "reference_hit5": target,
                    "reference_mrr": rr,
                    "measured_hit5": row and row["noisy_hit_at_5"],
                    "measured_mrr": row and row["noisy_mrr"],
                    "status": status,
                }
            )
    paths = [
        gallery.workspace / "SPOT-YOLOE-comparison.csv",
        gallery.workspace / "studies" / "SPOT-YOLOE-comparison.csv",
        *sorted((gallery.workspace / "studies").glob("comparison-*.csv")),
    ]
    for path in paths:
        if path.exists():
            with path.open(encoding="utf-8-sig", newline="") as f:
                for ref in csv.DictReader(f):
                    if ref.get("dataset") != gallery.dataset:
                        continue
                    row = lookup.get((ref.get("variant"), "saved-selector"))
                    if row and row["study"] and ref.get("study", "").endswith(row["study"]):
                        for metric in ("noisy_hit_at_5", "noisy_mrr"):
                            value = ref.get("held_out_" + metric)
                            if value:
                                tables["crosscheck"].append(
                                    {
                                        "file": path.name,
                                        "variant": row["variant"],
                                        "study": row["study"],
                                        "metric": metric,
                                        "delta": row[metric] - float(value),
                                    }
                                )


def quality(row):
    return row["noisy_hit_at_5"], row["noisy_mrr"], row["noisy_hit_at_1"]


def candidate(tables):
    choices = [r for r in tables["comparison"] if r["rule"] in CONTROLS]
    if not choices:
        return None
    winner = max(choices, key=quality)
    return {"variant": winner["variant"], "rule": winner["rule"], "setting": asdict(CONTROLS[winner["rule"]])}


def display(value):
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:.5f}"
    return html.escape(str(value))


def report(directory, gallery, tables, notes, *, stage="development"):
    pair(tables)
    if stage == "development":
        historical(gallery, tables)
        best = candidate(tables)
        save(
            directory / "candidate.json",
            {
                "stage": stage,
                "recommend_default": False,
                "candidate": best,
                "inputs": gallery.inputs,
                "seed": SEED,
                "trials": TRIALS,
                "scenarios": SCENARIOS,
            },
        )
    for name, records in tables.items():
        if records:
            write_table(
                directory / (name + ".csv"),
                (
                    {k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()}
                    for row in records
                ),
            )
    title = html.escape(gallery.dataset.upper() + " · " + stage)
    page = [
        """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <style>body{background:#0e1621;color:#e2edf9;font:15px/1.5 system-ui;margin:3vw}
    h1,h2{font-weight:550}h1,a{color:#71e2d0}div{overflow:auto;max-height:70vh}
    table{border-collapse:collapse;font-variant-numeric:tabular-nums;white-space:nowrap}
    th,td{padding:.5em .9em;text-align:right;border-bottom:1px solid #304050}
    th{background:#22354a;top:0;position:sticky}tr:hover{background:#1c2a3e}
    p{max-width:900px}summary{cursor:pointer;margin:16px 0;color:#b6d6fa}</style>""",
        f"<title>{title}</title><h1>{title}</h1>",
        f"<p>{len(gallery.samples):,} gallery frames · {len(gallery.queries)} queries · 5 × 100 paired placements per query</p>",
        (
            "<p>Values are fractions. Rank zero counts as a miss. Intervals resample whole source groups. "
            "Very few groups give unstable estimates. A dash means unavailable. Query time measures one fixed "
            "placement, including candidate construction. Index size counts serialized predictions.</p>"
        ),
    ]
    if stage != "independent test":
        page.append("<p>Exploratory only. Keep production defaults pending independent evaluation.</p>")
    page.extend(f"<p>{html.escape(note)}</p>" for note in notes)
    for name in (
        "comparison",
        "historical",
        "crosscheck",
        "paired",
        "subgroups",
        "coverage",
        "errors",
        "per_video",
        "per_query",
        "conditions",
    ):
        data = tables.get(name)
        if not data:
            continue
        page.append(
            f'<details {"open" if name in ("comparison", "historical") else ""}><summary>{name.replace("_", " ").title()} · {len(data)} rows</summary><a href="{name}.csv">CSV</a><div><table><thead><tr>'
        )
        page.extend(f"<th>{html.escape(k)}</th>" for k in data[0])
        page.append("</tr></thead><tbody>")
        for row in data:
            page.append("<tr>" + "".join(f"<td>{display(v)}</td>" for v in row.values()) + "</tr>")
        page.append("</tbody></table></div></details>")
    (directory / "report.html").write_text("".join(page) + "</html>", encoding="utf-8")
