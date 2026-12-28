"""Validate and merge cached OPM runs by method and preselected SPE10 case."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from flow_bench import make_deck, metrics, write_json


ERRORS = (
    "oil_abs_stb",
    "oil_ape_pct",
    "fwct_mae",
    "pressure_mae_psi",
    "bt_status_diff",
    "bt_abs_days",
)


def save_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8") as out:
        w = csv.DictWriter(out, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def read_run(sources, case, method, rep, field, wells):
    filename = Path("runs") / method / case / f"r{rep}.json"
    matches = [
        json.loads((s / filename).read_text(encoding="utf-8"))
        for s in sources
        if (s / filename).exists()
    ]
    if not matches:
        raise FileNotFoundError(str(filename))
    deck, audit = make_deck(field, wells)
    digest = hashlib.sha256(deck.encode("ascii")).hexdigest()
    for run in matches:
        if (
            (run["case"], run["method"], run["realization"]) != (case, method, rep)
            or run["wells_xy"] != wells.tolist()
            or run["deck_sha256"] != digest
            or run["clipping"] != audit
        ):
            raise ValueError(f"{filename}: deck, audit or identity mismatch")
        if (
            run["flow_version"] != matches[0]["flow_version"]
            or run["curves"] != matches[0]["curves"]
        ):
            raise ValueError(f"{filename}: conflicting duplicate runs")
        curves = run["curves"]
        if not np.array_equal(curves["TIME"], np.arange(1, 366)) or any(
            len(v) != 365 or not np.all(np.isfinite(v)) for v in curves.values()
        ):
            raise ValueError(f"{filename}: bad time series")
    return matches[0]


def merge(fields, roots, methods, cases, out, reps):
    ids = list(dict.fromkeys(["gt", *methods]))
    if not cases or len(set(cases)) != len(cases) or len(ids) < 2:
        raise ValueError("Supply distinct cases and at least one non-GT method")
    rows, by_case, versions, counts = [], [], set(), {}
    for case in cases:
        for method in ids:
            with np.load(fields / method / (case + ".npz"), allow_pickle=False) as src:
                models, wells = src["field"], src["wells"]
                if method == "gt":
                    if len(models) != 1:
                        raise ValueError(f"{case}: expected one GT")
                    obs, zone = wells, str(src["zone"].item())
                    if zone not in ("tarbert", "mixed", "ness"):
                        raise ValueError(f"{case}: bad zone {zone}")
                elif not np.array_equal(wells, obs):
                    raise ValueError(f"{case}: unequal wells for {method}")
            n = len(models[:reps])
            if not n or counts.setdefault(method, n) != n:
                raise ValueError(f"{case}: inconsistent member counts for {method}")
            group = []
            for r, model in enumerate(models[:reps]):
                run = read_run(roots, case, method, r, model, wells)
                versions.add(run["flow_version"])
                if method == "gt":
                    truth = run["curves"]
                values = metrics(run["curves"], truth)
                rows.append(
                    dict(
                        case=case,
                        zone=zone,
                        method=method,
                        realization=r,
                        deck_sha256=run["deck_sha256"],
                        **run["clipping"],
                        **values,
                    )
                )
                group.append(values)
            rec = dict(
                case=case,
                zone=zone,
                method=method,
                n_runs=n,
                n_both_breakthrough=sum(v["bt_abs_days"] is not None for v in group),
            )
            for metric in ERRORS:
                values = [v[metric] for v in group if v[metric] is not None]
                rec[metric] = float(np.mean(values)) if values else None
            by_case.append(rec)
    if len(versions) != 1:
        raise ValueError(f"Inconsistent simulator versions: {versions}")
    table = []
    for zone in ["all", "tarbert", "mixed", "ness"]:
        for method in ids:
            block = [
                r
                for r in by_case
                if r["method"] == method and (zone == "all" or r["zone"] == zone)
            ]
            if not block:
                continue
            rec = dict(
                zone=zone,
                method=method,
                n_cases=len(block),
                n_runs=sum(r["n_runs"] for r in block),
                n_both_breakthrough=sum(r["n_both_breakthrough"] for r in block),
                n_cases_bt_scored=sum(r["bt_abs_days"] is not None for r in block),
            )
            for key in ERRORS:
                values = [v[key] for v in block if v[key] is not None]
                rec[key] = float(np.mean(values)) if values else None
            table.append(rec)
    out.mkdir(parents=True, exist_ok=True)
    save_rows(out / "flow_members.csv", rows)
    save_rows(out / "flow_cases.csv", by_case)
    save_rows(out / "flow_zones.csv", table)
    write_json(
        out / "flow_audit.json",
        dict(
            flow_version=versions.pop(),
            methods_reps=counts,
            case_ids=cases,
            controls=(
                "wells[0] injects 500 rb/day with 10000 psia BHP limit; "
                "remaining BHP 4000 psia"
            ),
            comparison=(
                "365 days, linearly interpolated daily OPM summaries. "
                "Mean absolute error per realization, then equal weight per case."
            ),
            breakthrough=(
                "First day FWCT >= 1%. Day differences use only pairs with both "
                "observed. bt_status_diff counts discrepant statuses as 1, others as 0."
            ),
        ),
    )
    print(f"Verified {len(rows)} distinct runs in {len(cases)} cases", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--fields",
        type=Path,
        required=True,
        help="test directory with gt and method subdirs",
    )
    p.add_argument(
        "--sources",
        type=Path,
        nargs="+",
        required=True,
        help="flow_bench output roots",
    )
    p.add_argument("--methods", nargs="+", required=True)
    p.add_argument(
        "--manifest",
        type=Path,
        help="Defaults to the parent of --fields / manifest.json",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reps", type=int, help="Use the same limit as flow_bench, e.g. 1")
    args = p.parse_args(argv)
    if args.reps is not None and args.reps < 1:
        p.error("--reps must be positive")
    manifest = args.manifest or args.fields.parent / "manifest.json"
    merge(
        args.fields,
        args.sources,
        args.methods,
        json.loads(manifest.read_text(encoding="utf-8"))["flow_cases"],
        args.out,
        args.reps,
    )


if __name__ == "__main__":
    main()
