"""Recompute paired SPE10 metrics from the saved, fixed-well 3D fields.

python assess.py --fields fields --methods ok crf ddpm_f1 --out scores --workers 4

Files are fields/<method>/<case>.npz including method gt. No prior summary
is used for aggregation. See summary.json for units and exact definitions.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from itertools import combinations
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import generate_binary_structure, label
from scipy.spatial.distance import pdist


SIZE = 32
CHANNELS = ("poro", "perm")
NEIGHBORS = {6: generate_binary_structure(3, 1), 26: generate_binary_structure(3, 3)}
FREQ = np.fft.fftfreq(SIZE) * SIZE
K = np.sqrt(sum(x**2 for x in np.ix_(FREQ, FREQ, FREQ))).astype(int).ravel()
SHELL_COUNT = np.bincount(K)
LAG_EDGES = np.linspace(0, 20, 16)
LAGS = (LAG_EDGES[:-1] + LAG_EDGES[1:]) / 2
# Pairs at or beyond 20 voxels go into one extra bin, discarded below.
PAIR_BIN = np.digitize(pdist(np.indices((SIZE, SIZE)).reshape(2, -1).T), LAG_EDGES) - 1
PAIR_COUNT = np.bincount(PAIR_BIN)[: len(LAGS)]


def connectivity(field, threshold, neighbors):
    components, n = label(field > threshold, structure=NEIGHBORS[neighbors])
    if n == 0:
        return 0.0
    counts = np.bincount(components.ravel())[1:]
    return float(counts.max() / counts.sum())


def semivariogram(horizontal):
    differences = pdist(horizontal.reshape(-1, 1), metric="sqeuclidean")
    return np.bincount(PAIR_BIN, weights=differences)[: len(LAGS)] / (2 * PAIR_COUNT)


def radial_psd(field):
    power = np.abs(np.fft.fftn(field)) ** 2
    return np.bincount(K, weights=power.ravel()) / SHELL_COUNT


def hf_fraction(psd):
    # Count Fourier modes, not shells. Drop DC and incomplete outer shells.
    power = psd * SHELL_COUNT
    total = power[1:16].sum()
    return float(power[9:16].sum() / total) if total else 0.0


def curves(field):
    psd = np.stack([radial_psd(a) for a in field])
    gamma = np.stack([semivariogram(a[16]) for a in field])
    return psd, gamma


def uncertainty(samples, truth):
    """R x N predictions, N truth values. A finite empirical CDF per voxel."""
    n = len(samples)
    ordered = np.sort(samples, axis=0)
    error = samples.mean(axis=0) - truth
    # For sorted members the dot product equals sum_{i<j} |x_i - x_j|.
    pair_sum = np.einsum("i,ij->j", np.arange(1 - n, n, 2), ordered)
    mad = np.abs(samples - truth).mean()
    result = {
        "ensemble_mae": np.abs(error).mean(),
        "ensemble_rmse": np.sqrt(np.mean(error**2)),
        "spread": samples.std(axis=0).mean(),
        "crps": mad - pair_sum.mean() / n**2,
    }
    if n > 1:
        result["crps_fair"] = mad - pair_sum.mean() / (n * (n - 1))
        for nominal in (50, 90, 95):
            q = (1 - nominal / 100) / 2
            lo, hi = np.quantile(samples, [q, 1 - q], axis=0)
            result[f"coverage{nominal}"] = ((lo <= truth) & (truth <= hi)).mean()
            result[f"width{nominal}"] = (hi - lo).mean()
        result["coverage_range"] = (
            (ordered[0] <= truth) & (truth <= ordered[-1])
        ).mean()
    return result


def read_field(path, is_truth=False):
    with np.load(path, allow_pickle=False) as data:
        field = data["field"]
        wells = data["wells"]
        if (
            field.ndim != 5
            or field.shape[1:] != (2, SIZE, SIZE, SIZE)
            or not len(field)
            or not np.issubdtype(field.dtype, np.floating)
            or not np.isfinite(field).all()
        ):
            raise ValueError(f"{path}: invalid or nonfinite field {field.shape}")
        if (
            wells.shape != (4, 2)
            or not np.issubdtype(wells.dtype, np.integer)
            or (wells < 0).any()
            or (wells >= SIZE).any()
            or len(set(map(tuple, wells))) != 4
        ):
            raise ValueError(
                f"{path}: expected four distinct (x, y) wells inside the patch"
            )
        if not is_truth:
            return field.astype(np.float64), wells
        origin = data["origin"]
        zone = str(data["zone"].item())
        if (
            len(field) != 1
            or origin.shape != (3,)
            or not np.issubdtype(origin.dtype, np.integer)
            or (origin < 0).any()
            or (origin > np.array([85, 220, 60]) - SIZE).any()
        ):
            raise ValueError(f"{path}: invalid truth or patch origin")
        z = int(origin[0])
        expected = "tarbert" if z + SIZE <= 35 else "ness" if z >= 35 else "mixed"
        if zone != expected:
            raise ValueError(f"{path}: inconsistent zone {zone}, expected {expected}")
        return field[0].astype(np.float64), wells, tuple(map(int, origin)), zone


def evaluate_case(job):
    root, methods, name, tolerance = job
    gt, wells, origin, zone = read_field(root / "gt" / name, is_truth=True)
    mask = np.zeros(gt.shape[1:], dtype=bool)
    mask[:, wells[:, 1], wells[:, 0]] = True
    threshold = np.median(gt[1])
    conn = {n: connectivity(gt[1], threshold, n) for n in NEIGHBORS}
    gt_psd, gt_gamma = curves(gt)
    sorted_gt = np.sort(gt.reshape(2, -1), axis=1)
    sorted_off = np.sort(gt[:, ~mask], axis=1)
    psds, gammas = [gt_psd], [gt_gamma]
    case_rows, rep_rows = [], []
    meta = dict(
        case_id=Path(name).stem,
        zone=zone,
        z=origin[0],
        y=origin[1],
        x=origin[2],
        wells_xy=json.dumps(wells.tolist(), separators=(",", ":")),
    )
    for method in methods:
        path = root / method / name
        pred, positions = read_field(path)
        if set(map(tuple, positions)) != set(map(tuple, wells)):
            raise ValueError(f"{path}: conditioning wells differ from ground truth")
        if method == "ok" and len(pred) != 1:
            raise ValueError(f"{path}: ordinary kriging should be deterministic")
        ensemble = {}
        for c, attr in enumerate(CHANNELS):
            stats = uncertainty(pred[:, c, ~mask], gt[c, ~mask])
            ensemble.update(
                {f"{key}_off_{attr}": value for key, value in stats.items()}
            )
            ensemble[f"max_well_std_{attr}"] = pred[:, c, mask].std(axis=0).max()
        rows = []
        psd_sum = np.zeros_like(gt_psd)
        gamma_sum = np.zeros_like(gt_gamma)
        for rep, field in enumerate(pred):
            psd, gamma = curves(field)
            psd_sum += psd
            gamma_sum += gamma
            metrics = {}
            for c, attr in enumerate(CHANNELS):
                well_error = np.abs(field[c, mask] - gt[c, mask])
                if tolerance is not None and well_error.max() > tolerance:
                    raise ValueError(
                        f"{path}: member {rep} {attr} well error {well_error.max()} > {tolerance}"
                    )
                # Equal empirical weights and equal voxel counts imply sorted matching.
                metrics[f"wasserstein_{attr}"] = np.abs(
                    np.sort(field[c].ravel()) - sorted_gt[c]
                ).mean()
                metrics[f"wasserstein_off_{attr}"] = np.abs(
                    np.sort(field[c, ~mask]) - sorted_off[c]
                ).mean()
                metrics[f"mae_wells_{attr}"] = well_error.mean()
                metrics[f"max_abs_wells_{attr}"] = well_error.max()
                metrics[f"mae_off_{attr}"] = np.abs(
                    field[c, ~mask] - gt[c, ~mask]
                ).mean()
                metrics[f"variogram_mae_{attr}"] = np.abs(gamma[c] - gt_gamma[c]).mean()
                metrics[f"hf_fraction_{attr}"] = hf_fraction(psd[c])
                metrics[f"hf_fraction_gt_{attr}"] = hf_fraction(gt_psd[c])
                metrics[f"hf_error_{attr}"] = abs(
                    hf_fraction(psd[c]) - hf_fraction(gt_psd[c])
                )
            metrics["perm_threshold"] = threshold
            metrics["high_perm_fraction"] = (field[1] > threshold).mean()
            for n in NEIGHBORS:
                suffix = "" if n == 6 else "_26"
                connected = connectivity(field[1], threshold, n)
                metrics[f"connectivity_gt{suffix}"] = conn[n]
                metrics[f"connectivity_pred{suffix}"] = connected
                metrics[f"connectivity_error{suffix}"] = abs(conn[n] - connected)
            rep_rows.append(dict(**meta, method=method, realization=rep, **metrics))
            rows.append(metrics)
        means = {
            k: (max if k.startswith("max_abs") else np.mean)([r[k] for r in rows])
            for k in rows[0]
        }
        case_rows.append(
            dict(**meta, method=method, reps=len(pred), **means, **ensemble)
        )
        psds.append(psd_sum / len(pred))
        gammas.append(gamma_sum / len(pred))
    return meta, case_rows, rep_rows, np.stack(psds), np.stack(gammas)


def write_csv(path, rows, keys=None):
    if keys is None:
        keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def moments(values):
    return {
        "mean": float(np.mean(values)),
        "sd": float(np.std(values, ddof=1)) if len(values) > 1 else None,
    }


def summarize(out, results, methods, protocol):
    metas, cases, reps, spectra, gamma = zip(*results)
    zones = np.array([m["zone"] for m in metas])
    origins = np.array([[m["z"], m["y"], m["x"]] for m in metas])
    wells = np.array([json.loads(m["wells_xy"]) for m in metas])
    keys = {
        (tuple(ori), tuple(sorted(map(tuple, w)))) for ori, w in zip(origins, wells)
    }
    if len(keys) != len(metas):
        raise ValueError("Duplicate case with identical origin and conditioning wells")
    counts = {}
    for rows in cases:
        for r in rows:
            if counts.setdefault(r["method"], r["reps"]) != r["reps"]:
                raise ValueError(f"Inconsistent ensemble size for {r['method']}")
    all_methods = ["gt", *methods]
    spectra, gamma = np.stack(spectra), np.stack(gamma)
    write_csv(out / "realizations.csv", [row for group in reps for row in group])
    write_csv(out / "cases.csv", [row for group in cases for row in group])
    np.savez_compressed(
        out / "case_curves.npz",
        case_id=[m["case_id"] for m in metas],
        zone=zones,
        origin=origins,
        wells=wells,
        methods=all_methods,
        channels=CHANNELS,
        k=np.arange(len(SHELL_COUNT)),
        shell_count=SHELL_COUNT,
        lag=LAGS,
        pair_count=PAIR_COUNT,
        psd=spectra,
        semivariogram=gamma,
    )
    stats, differences, profiles = [], [], []
    summary = {"protocol": protocol, "reps_per_case": counts, "zones": {}}
    for zone in ("all", "tarbert", "mixed", "ness"):
        ids = np.arange(len(cases)) if zone == "all" else np.flatnonzero(zones == zone)
        if not len(ids):
            continue
        nm = {"n_cases": len(ids), "n_origins": len(np.unique(origins[ids], axis=0))}
        zone_stats = dict(**nm, methods={})
        summary["zones"][zone] = zone_stats
        columns = {}
        for m, method in enumerate(methods):
            metrics = {}
            columns[method] = {}
            for metric in cases[0][m]:
                if metric in metas[0] or metric in ("method", "reps"):
                    continue
                vals = np.array([cases[i][m][metric] for i in ids])
                columns[method][metric] = vals
                metrics[metric] = moments(vals)
                stats.append(
                    dict(
                        zone=zone,
                        method=method,
                        metric=metric,
                        **nm,
                        reps=counts[method],
                        **metrics[metric],
                    )
                )
            zone_stats["methods"][method] = metrics
        for ref, target in combinations(methods, 2):
            for key in sorted(columns[ref].keys() & columns[target].keys()):
                delta = columns[target][key] - columns[ref][key]
                differences.append(
                    dict(
                        zone=zone,
                        target=target,
                        reference=ref,
                        metric=key,
                        **nm,
                        **moments(delta),
                        fraction_lower=float((delta < 0).mean()),
                    )
                )
        for j, method in enumerate(all_methods):
            for c, attr in enumerate(CHANNELS):
                for curve, arr, abscissa in (
                    ("psd", spectra, np.arange(len(SHELL_COUNT))),
                    ("semivariogram", gamma, LAGS),
                ):
                    for b, x in enumerate(abscissa):
                        profiles.append(
                            dict(
                                zone=zone,
                                method=method,
                                channel=attr,
                                curve=curve,
                                abscissa=x,
                                **nm,
                                **moments(arr[ids, j, c, b]),
                            )
                        )
    write_csv(out / "summary.csv", stats)
    write_csv(
        out / "paired.csv",
        differences,
        [
            "zone",
            "target",
            "reference",
            "metric",
            "n_cases",
            "n_origins",
            "mean",
            "sd",
            "fraction_lower",
        ],
    )
    write_csv(out / "curves.csv", profiles)
    (out / "summary.json").write_text(
        json.dumps(summary, allow_nan=False, indent=2) + "\n", encoding="utf-8"
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fields", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Exploratory only. Explicitly select common case IDs.",
    )
    parser.add_argument(
        "--max-well-abs", type=float, help="Fail on any larger well error."
    )
    args = parser.parse_args(argv)
    methods = ["gt", *args.methods]
    if len(set(methods)) != len(methods) or any(
        Path(m).name != m or m in ("", ".", "..") for m in methods
    ):
        parser.error("Provide distinct method directory names excluding gt")
    if args.workers < 1 or (
        args.max_well_abs is not None
        and (not np.isfinite(args.max_well_abs) or args.max_well_abs < 0)
    ):
        parser.error("Invalid workers or max-well-abs")
    files = {
        m: {
            f.name
            for f in (args.fields / m).glob("*.npz")
            if not f.name.startswith(".")
        }
        for m in methods
    }
    matched = set.intersection(*files.values())
    dropped = {m: sorted(paths - matched) for m, paths in files.items()}
    sizes = {m: len(paths) for m, paths in files.items()}
    if not matched or (not args.allow_partial and any(dropped.values())):
        parser.error(
            f"Case mismatch: {sizes}, common={len(matched)}. Check inputs before evaluation."
        )
    protocol = {
        "exploratory": args.allow_partial,
        "input_counts": sizes,
        "excluded_files": dropped,
        "case_count": len(matched),
        "max_well_abs_tolerance": args.max_well_abs,
        "units": "poro=fraction, perm=ln(1 + K in mD). No output clipping in assessment.",
        "sampling": "One case per (origin, well network). Four full-depth columns. off excludes these columns.",
        "aggregation": "Per-case mean over members, except max_abs_wells takes max. Cases equally weighted. "
        "SD across case values uses ddof=1 and is absent for a single case. "
        "Overlapping cases are dependent. No significance test. paired.csv uses target minus reference.",
        "wasserstein": "Voxel empirical W1 on whole patch. wasserstein_off excludes conditioned wells.",
        "connectivity": "Largest component / active voxel count, zero if empty. Active if strictly above "
        "truth patch median perm. 6-neighbor default, _26 for 26 neighbors.",
        "curves": "case_curves.npz axes case, method (GT first), channel, bin. PSD is the mean unnormalised "
        "3D FFT power per shell k=floor(radius). Semivariogram is half mean squared difference "
        "for all unordered pairs in z=16, 15 equal bins [0,20) in voxel units.",
        "high_frequency": "Sum of mode powers in shells k=9..15 / k=1..15, excluding DC and outer shells. "
        "Zero if denominator is zero.",
        "ensemble": "Voxel-wise, conditioned on a fixed well network. Spread is mean population SD, "
        "CRPS is empirical E|X-y| - E|X-X'|/2. Fair CRPS excludes diagonal pairs and assumes "
        "independent members. Single-member CRPS equals MAE, with no interval metrics.",
        "intervals": "Central 50/90/95% empirical intervals with linear quantiles, inclusive endpoints. "
        "Small ensembles limit attainable coverage. coverage_range uses min/max and has "
        "reference (R-1)/(R+1) for iid continuous predictions and exchangeable truth.",
    }
    jobs = [
        (args.fields, args.methods, name, args.max_well_abs) for name in sorted(matched)
    ]
    print(
        f"Assessing {len(jobs)} paired cases, counts={sizes}, exploratory={args.allow_partial}",
        flush=True,
    )
    if args.workers == 1:
        results = list(map(evaluate_case, jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(evaluate_case, jobs))
    args.out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.out) as tmp:
        staging = Path(tmp)
        summarize(staging, results, args.methods, protocol)
        for file in sorted(staging.iterdir(), key=lambda p: p.name == "summary.json"):
            os.replace(file, args.out / file.name)
    print(f"Saved {args.out / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
