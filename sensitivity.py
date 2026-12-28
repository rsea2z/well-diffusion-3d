"""Descriptive sensitivity to thresholds and joint property fidelity on paired SPE10 fields."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import time

import numpy as np

from assess import connectivity, read_field
from audit import BASE, MODELS, save_rows


def correlation(field, off):
    x, y = field[:, off]
    x = x - x.mean()
    y = y - y.mean()
    n = np.sqrt((x * x).sum() * (y * y).sum())
    if n == 0:
        return None
    return float((x * y).sum() / n)


def component(field, threshold):
    a = field > threshold
    return connectivity(field, threshold, 6), a.mean()


def evaluate(task):
    folder, key, methods = task
    truth, wells, _, zone = read_field(folder / "gt" / key, True)
    off = np.ones(truth.shape[1:], bool)
    off[:, wells[:, 1], wells[:, 0]] = False
    corr = correlation(truth, off)
    levels = (0.50, 0.75, 0.90)
    targets = np.quantile(truth[1], levels)
    base = [component(truth[1], v) for v in targets]
    out = []
    for m in methods:
        a, pts = read_field(folder / m / key)
        assert np.array_equal(pts, wells)
        for i, s in enumerate(a):
            c = correlation(s, off)
            row = dict(
                case=key.stem,
                zone=zone,
                method=m,
                rep=i,
                corr_gt=corr,
                corr_pred=c,
                corr_abs_error=None if c is None or corr is None else abs(c - corr),
            )
            own = np.quantile(s[1], levels)
            for p, t, b, t2 in zip(levels, targets, base, own):
                stem = f"q{round(p * 100)}_"
                row[stem + "gt_threshold"] = t
                row[stem + "gt_connectivity"] = b[0]
                row[stem + "gt_fraction"] = b[1]
                for label, value in [("common", t), ("own", t2)]:
                    conn, frac = component(s[1], value)
                    row[stem + label + "_error"] = abs(b[0] - conn)
                    row[stem + label + "_fraction"] = frac
                    row[stem + label + "_empty"] = int(frac == 0)
            out.append(row)
    return out


def run(folder, out, methods, workers):
    keys = sorted(p.name for p in (folder / "gt").glob("*.npz"))
    assert len(keys) == 336
    tasks = [(folder, Path(k), methods) for k in keys]
    rows = []
    if workers == 1:
        for group in map(evaluate, tasks):
            rows.extend(group)
    else:
        with ProcessPoolExecutor(workers) as pool:
            for group in pool.map(evaluate, tasks):
                rows.extend(group)
    out.mkdir(exist_ok=True, parents=True)
    save_rows(out / "members.csv", rows)
    groups = []
    for z in ("all", "tarbert", "mixed", "ness"):
        for m in methods:
            sel = [
                r for r in rows if r["method"] == m and (z == "all" or r["zone"] == z)
            ]
            n = len({r["case"] for r in sel})
            assert len(sel) == n * (1 if m == "ok" else 5)
            g = dict(zone=z, method=m, n_cases=n)
            valid = {}
            for r in sel:
                if r["corr_abs_error"] is not None:
                    valid.setdefault(r["case"], []).append(r)
            g["n_corr_cases"] = len(valid)
            g["undefined_corr_members"] = len(sel) - sum(map(len, valid.values()))
            for key in ("corr_gt", "corr_pred", "corr_abs_error"):
                g[key] = (
                    np.mean(
                        [np.mean([r[key] for r in case]) for case in valid.values()]
                    )
                    if valid
                    else None
                )
            for key in list(sel[0])[7:]:
                g[key] = np.mean([r[key] for r in sel])
            groups.append(g)
    save_rows(out / "zones.csv", groups)
    print("Saved", len(rows), "members over", len(keys), "cases", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fields", type=Path, default=Path("runs/test"))
    p.add_argument("--out", type=Path, default=Path("runs/sensitivity"))
    p.add_argument("--methods", nargs="+", default=[*BASE, *MODELS])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args(argv)
    if a.workers < 1:
        p.error("--workers must be positive")
    if a.wait:
        while not all(
            len(list((a.fields / m).glob("*.npz"))) == 336 for m in a.methods
        ):
            time.sleep(20)
    run(a.fields, a.out, a.methods, a.workers)


if __name__ == "__main__":
    main()
