"""Fixed-well SPE10 baselines. GSTools CondSRF uses RandMeth, not SGS.

python baselines.py --fields results/fields --reps 5 --workers 4 --seed 42

The only property data supplied to any estimator are four full well columns.
All methods save [R, C, Z, Y, X] in porosity and ln(1 + K/mD), plus well
coordinates [4, (x,y)] and a JSON string 'metadata'. Start a different
directory to change settings. A restart validates and skips completed cases.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

# Process-level parallelism. Avoid n_workers x n_cores threads on shared nodes.
if __name__ in ("__main__", "__mp_main__"):
    for key in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "RAYON_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[key] = "1"

import gstools as gs
import numpy as np
import scipy

from variogram import fit_variogram_model

BOUNDS = np.array([0.5, 10.0], dtype=np.float32)
SHAPE = (32, 32, 32)
VERSION = "fixed-wells-v1"


def load_observations(path):
    with np.load(path, allow_pickle=False) as src:
        wells = src["wells"]
        if (
            wells.shape != (4, 2)
            or wells.dtype.kind not in "iu"
            or np.any((wells < 0) | (wells >= 32))
            or len(np.unique(wells, axis=0)) != 4
        ):
            raise ValueError(
                f"{path}: expected four unique integer (x,y) coordinates in [0,31]"
            )
        mask = np.zeros(SHAPE, dtype=bool)
        mask[:, wells[:, 1], wells[:, 0]] = True
        field = src["field"]
        if field.shape != (1, 2, *SHAPE) or field.dtype != np.float32:
            raise ValueError(f"{path}: invalid GT field {field.shape} {field.dtype}")
        observed = field[0][:, mask].copy()
        if not np.isfinite(observed).all() or np.any(
            (observed < 0) | (observed > BOUNDS[:, None])
        ):
            raise ValueError(f"{path}: nonfinite or out-of-range conditioning data")
    return wells, mask, observed


def seed_for(base, case, method, rep, ch):
    name = f"{VERSION}/{base}/{case}/{method}/{rep}/{ch}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(name).digest()[:4], "little")


def config(case, observations, method, reps, seed):
    n = 1 if method == "ok" else reps
    return dict(
        version=VERSION,
        method=method,
        case=case,
        reps=n,
        obs_sha256=hashlib.sha256(observations.astype("<f4").tobytes()).hexdigest(),
        seed=None if method == "ok" else seed,
        seeds=[]
        if method == "ok"
        else [[seed_for(seed, case, method, r, c) for c in range(2)] for r in range(n)],
        bounds=[[0.0, float(b)] for b in BOUNDS],
        gstools=gs.__version__,
        scipy=scipy.__version__,
        numpy=np.__version__,
    )


def check_output(field, mask, observed, cfg):
    if field.shape != (cfg["reps"], 2, *SHAPE) or field.dtype != np.float32:
        raise ValueError("incorrect output shape/dtype")
    if not np.isfinite(field).all() or np.any(
        (field < 0) | (field > BOUNDS[None, :, None, None, None])
    ):
        raise ValueError("nonfinite or out-of-bound output")
    if not np.all(field[:, :, mask] == observed[None]):
        raise ValueError("well mismatch")


def validate_existing(path, wells, mask, observed, cfg):
    with np.load(path, allow_pickle=False) as src:
        meta = json.loads(src["metadata"].item())
        if meta["config"] != cfg or not np.array_equal(src["wells"], wells):
            raise ValueError(
                f"{path}: settings or wells changed. Use a fresh output directory."
            )
        check_output(src["field"], mask, observed, cfg)


def publish(path, field, wells, meta):
    # Hard-link from a complete temporary file to publish without overwriting.
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".baseline-", delete=False
    ) as tmp:
        temp = Path(tmp.name)
    try:
        with temp.open("wb") as handle:
            np.savez_compressed(
                handle,
                field=field,
                wells=wells,
                metadata=json.dumps(meta, allow_nan=False, sort_keys=True),
            )
        os.link(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def model_info(model):
    return dict(
        var=float(model.var),
        nugget=float(model.nugget),
        len_scale=float(model.len_scale),
        family="Exponential",
    )


def generate_ok_crf(outputs, configs, pos, observed):
    grid = [np.arange(s, dtype=float) for s in SHAPE]
    models = []
    for c, values in enumerate(observed.astype(float)):
        if np.ptp(values) == 0:
            models.append({"constant": float(values[0])})
            for fields in outputs.values():
                fields[:, c] = values[0]
            continue
        model = fit_variogram_model(pos, values)
        models.append(model_info(model))
        ok = gs.krige.Ordinary(model, pos, values, exact=True)
        if "crf" in outputs:
            # CondSRF caches the OK estimate and kriging variance on this grid.
            crf = gs.CondSRF(ok, generator="RandMeth", mode_no=1000)
            for r, seeds in enumerate(configs["crf"]["seeds"]):
                outputs["crf"][r, c] = crf.structured(grid, seed=seeds[c])
            mean = ok.field
        else:
            mean = ok.structured(grid)[0]
        if "ok" in outputs:
            outputs["ok"][0, c] = mean
    return models


def finish(field, mask, observed, cfg):
    if not np.isfinite(field).all():
        raise ValueError(f"{cfg['method']} generated non-finite values")
    err = np.abs(field[:, :, mask] - observed[None])
    upper = BOUNDS[None, :, None, None, None]
    spatial = (2, 3, 4)
    audit = dict(
        raw_well_mae=err.mean(-1).tolist(),
        raw_well_max=err.max(-1).tolist(),
        fraction_below=(field < 0).mean(spatial).tolist(),
        fraction_above=(field > upper).mean(spatial).tolist(),
    )
    if err.max() > 1.0e-3:
        raise ValueError(
            f"unexpected pre-projection well error {err.max()} in {cfg['method']}"
        )
    np.clip(field, 0, upper, out=field)
    field[:, :, mask] = observed[None]  # eliminate floating point residuals only
    check_output(field, mask, observed, cfg)
    return audit


def run_case(path, methods, reps, seed):
    start = time.monotonic()
    gs.config.NUM_THREADS = 1
    wells, mask, observed = load_observations(path)
    pos = list(np.argwhere(mask).T.astype(float))
    paths = {m: path.parent.parent / m / path.name for m in methods}
    outputs, configs, report = {}, {}, {}
    for m, out in paths.items():
        cfg = config(path.stem, observed, m, reps, seed)
        if out.exists():
            validate_existing(out, wells, mask, observed, cfg)
            report[m] = "verified"
            continue
        configs[m] = cfg
        outputs[m] = np.empty((cfg["reps"], 2, *SHAPE), dtype=np.float32)

    def save(m, models):
        audit = finish(outputs[m], mask, observed, configs[m])
        meta = dict(config=configs[m], models=models, **audit)
        publish(paths[m], outputs[m], wells, meta)
        report[m] = dict(
            pre_max=float(np.max(audit["raw_well_max"])),
            post_max=0.0,
            clipped_fraction=(
                np.mean(audit["fraction_below"], 0)
                + np.mean(audit["fraction_above"], 0)
            ).tolist(),
        )

    base = {m: arr for m, arr in outputs.items() if m in ("ok", "crf")}
    if base:
        models = generate_ok_crf(base, configs, pos, observed)
        for m in base:
            save(m, models)
    if "sgs" in outputs:
        from baseline_sgs import simulate_sgs

        models = simulate_sgs(outputs["sgs"], configs["sgs"]["seeds"], mask, observed)
        save("sgs", models)
    return dict(case=path.stem, seconds=round(time.monotonic() - start, 3), **report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fields", required=True, type=Path)
    parser.add_argument(
        "--methods", nargs="+", choices=["ok", "crf", "sgs"], default=["ok", "crf"]
    )
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.reps < 1 or args.workers < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--reps, --workers, and --limit must be positive")
    paths = sorted((args.fields / "gt").glob("*.npz"))[: args.limit]
    if not paths:
        parser.error(f"No GT cases in {args.fields / 'gt'}")
    for method in args.methods:
        (args.fields / method).mkdir(exist_ok=True)
    print(
        f"{len(paths)} cases, methods={args.methods}, GSTools {gs.__version__}, "
        f"reps={args.reps}, workers={args.workers}, seed={args.seed}",
        flush=True,
    )
    failures = []
    with ProcessPoolExecutor(max_workers=min(args.workers, len(paths))) as pool:
        tasks = {
            pool.submit(run_case, p, args.methods, args.reps, args.seed): p
            for p in paths
        }
        for i, task in enumerate(as_completed(tasks), 1):
            try:
                print(f"[{i}/{len(paths)}]", json.dumps(task.result()), flush=True)
            except Exception as exc:
                failures.append(tasks[task].name)
                print(f"FAILED {tasks[task]}: {exc!r}", file=sys.stderr, flush=True)
    if failures:
        raise SystemExit(f"{len(failures)} cases failed: {failures}")
    print(f"DONE {len(paths)} cases", flush=True)


if __name__ == "__main__":
    main()
