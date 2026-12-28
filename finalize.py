"""Run paired SPE10 assessment, ledger audit, and waterflood aggregation on completed runs."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from assess import main as assess, uncertainty
from audit import BASE, MODELS, choose, save_rows, verify
from flow_report import merge
from protocol import SEED, coords, name, stable_seed

ROOT = Path("runs")
ALL = [*BASE, *MODELS]
MEMBERS = {m: (1 if m in ("gt", "ok") else 5) for m in ("gt", *ALL)}
SETS = {"test": ALL, "val24": list(MODELS), "uq20": ["crf", "sgs", *MODELS]}
EXPECTED_CASES = {"val24": 24, "test": 336, "uq20": 12}
REPS = {"test": 5, "val24": 5, "uq20": 20}
STEPS = 200
UQ20_SEED_OFFSET = 50_000_000


def wait_for(ready, label, wait):
    while not ready():
        if not wait:
            raise RuntimeError(f"Incomplete {label}")
        time.sleep(20)
    print(time.ctime(), "Ready", label, flush=True)


def calculate(root, part, methods, out, workers, wait):
    folder = root / part
    expected = EXPECTED_CASES[part]

    def ready():
        return all(
            len(list((folder / m).glob("*.npz"))) == expected for m in ["gt", *methods]
        )

    wait_for(ready, part, wait)
    verify(root, part, methods, out)
    assess(
        [
            "--fields",
            str(folder),
            "--methods",
            *methods,
            "--workers",
            str(workers),
            "--out",
            str(out),
            "--max-well-abs",
            "0",
        ]
    )
    if part == "val24":
        choose(out)


def ledger_ready(root):
    for m in MODELS:
        base = root / "models" / m
        if not (
            (base / "done.json").is_file()
            and (base / "config.json").is_file()
            and (base / "best.pt").is_file()
            and all((base / f"e{i:03d}.json").is_file() for i in range(1, 41))
        ):
            return False
    return all(
        len(list((root / split / m).glob("*.npz"))) == EXPECTED_CASES[split]
        for split in SETS
        for m in ("gt", *MODELS)
    )


def ledger(root, manifest):
    model_hash = sha256(Path(__file__).with_name("model.py").read_bytes()).hexdigest()
    train_hash = sha256(Path(__file__).with_name("train.py").read_bytes()).hexdigest()
    protocol_hash = sha256(
        Path(__file__).with_name("protocol.py").read_bytes()
    ).hexdigest()
    sampler_hash = sha256(
        Path(__file__).with_name("sample.py").read_bytes()
    ).hexdigest()

    results = []
    checkpoints = {}
    epochs = {}
    for m in MODELS:
        base = root / "models" / m
        spec = json.loads((base / "config.json").read_text(encoding="utf-8"))
        assert spec["lam"] == MODELS[m] and spec["epochs"] == 40 and spec["steps"] == 0
        assert spec["source"] == manifest["source_sha256"] and spec["seed"] == SEED
        assert spec["train_split"] == manifest["ranges"]
        assert spec["model_sha256"] == model_hash
        assert spec["train_sha256"] == train_hash
        assert spec["protocol_sha256"] == protocol_hash
        checkpoints[m] = sha256((base / "best.pt").read_bytes()).hexdigest()
        hist = [
            json.loads((base / f"e{i:03d}.json").read_text(encoding="utf-8"))
            for i in range(1, 41)
        ]
        assert all(
            r["epoch"] == i and r["train_cases"] == 3248 and r["val_cases"] == 224
            for i, r in enumerate(hist, 1)
        )
        best = min(hist, key=lambda r: r["val"])
        assert (
            best["val"]
            == json.loads((base / "done.json").read_text(encoding="utf-8"))["best"]
        )
        epochs[m] = best["epoch"]
        for row in hist:
            results.append(dict(method=m, **row))
    save_rows(root / "training.csv", results)

    groups = {}
    completed_files = 0
    for split in SETS:
        truth_dir = root / split / "gt"
        truth = sorted(p.stem for p in truth_dir.glob("*.npz"))
        if split == "test":
            assert truth == sorted(map(name, coords("test")))
        elif split == "val24":
            assert truth == sorted(manifest["validation_cases"])
        elif split == "uq20":
            assert truth == sorted(manifest["flow_cases"])
        gt_origins = {}
        gt_wells = {}
        for key in truth:
            with np.load(truth_dir / (key + ".npz"), allow_pickle=False) as f:
                gt_origins[key] = tuple(map(int, f["origin"]))
                gt_wells[key] = f["wells"]
        reps = REPS[split]
        seed_offset = UQ20_SEED_OFFSET if split == "uq20" else 0
        for m in MODELS:
            method_dir = root / split / m
            found = sorted(p.stem for p in method_dir.glob("*.npz"))
            assert found == truth, (m, split)
            expected_cfg = dict(
                tag=m,
                epoch=epochs[m],
                lam=MODELS[m],
                steps=STEPS,
                reps=reps,
                checkpoint=checkpoints[m],
                sampler=sampler_hash,
            )
            for key in truth:
                with np.load(method_dir / (key + ".npz"), allow_pickle=False) as f:
                    field = f["field"]
                    assert (
                        field.shape == (reps, 2, 32, 32, 32)
                        and np.isfinite(field).all()
                    ), (m, split, key)
                    assert np.array_equal(f["wells"], gt_wells[key]), (m, split, key)
                    cfg = json.loads(str(f["config"].item()))
                    assert cfg == expected_cfg, (m, split, key)
                    assert int(f["steps"]) == STEPS, (m, split, key)
                    assert (
                        int(f["noise_seed"])
                        == stable_seed(gt_origins[key], 7) + seed_offset
                    ), (m, split, key)
            groups[f"{m}_{split}"] = dict(cases=len(truth), members=len(truth) * reps)
            completed_files += len(truth)
    (root / "task_audit.json").write_text(
        json.dumps(
            dict(completed_files=completed_files, groups=groups),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        "Audited",
        completed_files,
        "sampled case files, epochs",
        len(results),
        flush=True,
    )


def find_run(roots, method, case, rep):
    rel = Path("runs") / method / case / f"r{rep}.json"
    matches = [r / rel for r in roots if (r / rel).is_file()]
    if not matches:
        raise FileNotFoundError(str(rel))
    return matches[0]


def flow_ensemble(root, roots, out, methods, cases):
    # Prediction intervals are based on the ensemble of simulator outputs, never on the mean property field.
    rows = []
    keys = ("FOPT", "FWCT", "FPR", "FWIT", "WBHP", "FWPT")
    by_key = {m: [] for m in ["gt", *methods]}
    for case in cases:
        with np.load(root / "test" / "gt" / (case + ".npz"), allow_pickle=False) as f:
            zone = str(f["zone"].item())
        for m in by_key:
            curves = []
            for i in range(MEMBERS[m]):
                f = find_run(roots, m, case, i)
                d = json.loads(f.read_text(encoding="utf-8"))["curves"]
                curves.append([d[k] for k in keys])
            arr = np.array(curves, dtype=np.float64)
            assert arr.shape == (MEMBERS[m], len(keys), 365)
            by_key[m].append(arr)
            if m == "gt":
                truth = arr[0]
            rec = dict(
                case=case,
                zone=zone,
                method=m,
                reps=len(arr),
                injected_stb=arr[:, 3, -1].mean(),
                limit_fraction=(arr[:, 4] >= 9999).mean(),
                hit_limit_members=int((arr[:, 4] >= 9999).any(1).sum()),
            )
            for i, k in enumerate(keys[:3]):
                series = slice(-1, None) if k == "FOPT" else slice(None)
                stats = uncertainty(arr[:, i, series], truth[i, series])
                for stat in [
                    "ensemble_mae",
                    "crps",
                    "coverage90",
                    "width90",
                    "coverage_range",
                ]:
                    rec[k + "_" + stat] = stats.get(stat)
            rows.append(rec)
    save_rows(out / "flow_ensemble_cases.csv", rows)
    groups = []
    for zone in ("all", "tarbert", "mixed", "ness"):
        for method in by_key:
            sel = [
                r
                for r in rows
                if (r["zone"] == zone or zone == "all") and r["method"] == method
            ]
            g = dict(zone=zone, method=method, cases=len(sel))
            for k in sel[0]:
                if k in ("case", "zone", "method"):
                    continue
                if k == "hit_limit_members":
                    g[k] = sum(r[k] for r in sel)
                else:
                    g[k] = (
                        np.mean([r[k] for r in sel]) if sel[0][k] is not None else None
                    )
            groups.append(g)
    save_rows(out / "flow_ensemble_zones.csv", groups)
    np.savez_compressed(
        out / "daily.npz",
        case_ids=cases,
        channels=keys,
        days=np.arange(1, 366),
        **{m: np.stack(arr) for m, arr in by_key.items()},
    )


def flow(root, manifest, methods, out, wait, flow_roots=None):
    roots = flow_roots or [root / f"flow_{m}" for m in ["gt", *methods]]
    cases = manifest["flow_cases"]

    def ready():
        return all(
            any((r / "runs" / m / case / f"r{i}.json").is_file() for r in roots)
            for m in ["gt", *methods]
            for case in cases
            for i in range(MEMBERS[m])
        )

    wait_for(ready, "flow", wait)
    merge(root / "test", roots, methods, cases, out, None)
    flow_ensemble(root, roots, out, methods, cases)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--wait", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument(
        "--parts",
        nargs="+",
        choices=[*SETS, "ledger", "flow", "baselines", "flowbase"],
        default=["val24", "test", "uq20", "ledger", "flow"],
    )
    p.add_argument(
        "--flow-roots",
        type=Path,
        nargs="+",
        help="Optional flow_bench.py output roots (defaults to <root>/flow_<method>).",
    )
    args = p.parse_args(argv)
    if args.workers < 1:
        p.error("--workers must be positive")
    manifest = json.loads((args.root / "manifest.json").read_text(encoding="utf-8"))
    for part in args.parts:
        if part == "ledger":
            wait_for(lambda: ledger_ready(args.root), part, args.wait)
            ledger(args.root, manifest)
        elif part in ("flow", "flowbase"):
            flow(
                args.root,
                manifest,
                ALL if part == "flow" else list(BASE),
                args.root / (part + "_report"),
                args.wait,
                args.flow_roots,
            )
        else:
            calculate(
                args.root,
                "test" if part == "baselines" else part,
                list(BASE) if part == "baselines" else SETS[part],
                args.root / ("scores_" + part),
                args.workers,
                args.wait,
            )
        print(time.ctime(), "COMPLETE", part, flush=True)


if __name__ == "__main__":
    main()
