"""Directional continuity of individual realizations, averaged within each conditioning case."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from assess import read_field
from audit import BASE, MODELS, save_rows

DIRECTIONS = ("z", "y", "x")
LAGS = (1, 2, 4, 8, 16)
METHODS = ("gt", *BASE, *MODELS)


def profile(a):
    # Use full volumes to retain pairs in every direction, including observed wells.
    out = np.empty((len(a), 2, 3, len(LAGS)))
    for i in range(3):
        b = np.moveaxis(a, 2 + i, -1)
        for j, lag in enumerate(LAGS):
            out[:, :, i, j] = 0.5 * np.square(b[..., lag:] - b[..., :-lag]).mean(
                axis=(2, 3, 4)
            )
    return out


def one(path):
    gt, pts, _, zone = read_field(path, True)
    ref = profile(gt[None])
    fields = []
    for m in METHODS:
        if m == "gt":
            val = ref
        else:
            a, w = read_field(path.parent.parent / m / path.name)
            assert len(a) == (1 if m == "ok" else 5) and np.array_equal(pts, w)
            val = profile(a)
        fields.append(np.stack((val.mean(0), np.abs(val - ref).mean(0))))
    return zone, np.stack(fields)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fields", type=Path, default=Path("runs/test"))
    p.add_argument("--out", type=Path, default=Path("runs/directional"))
    p.add_argument("--workers", type=int, default=5)
    a = p.parse_args(argv)
    if a.workers < 1:
        p.error("--workers must be positive")
    paths = sorted((a.fields / "gt").glob("*.npz"))
    assert len(paths) == 336
    if a.workers == 1:
        results = list(map(one, paths))
    else:
        with ProcessPoolExecutor(a.workers) as pool:
            results = list(pool.map(one, paths))
    zones, data = zip(*results)
    data = np.stack(data)
    assert np.isfinite(data).all()
    a.out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        a.out / "directional.npz",
        case_ids=[p.stem for p in paths],
        zones=zones,
        methods=METHODS,
        quantities=["semivariance", "absolute_error"],
        channels=["poro", "perm"],
        directions=DIRECTIONS,
        lags=LAGS,
        data=data,
    )
    rows = []
    for z in ("all", "tarbert", "mixed", "ness"):
        idx = np.ones(len(paths), bool) if z == "all" else np.array(zones) == z
        for i, m in enumerate(METHODS):
            for c, prop in enumerate(("poro", "perm")):
                for d, label in enumerate(DIRECTIONS):
                    prof = data[idx, i, :, c, d, :].mean(0)
                    rows.append(
                        dict(
                            zone=z,
                            method=m,
                            channel=prop,
                            direction=label,
                            cases=int(idx.sum()),
                            mae=prof[1].mean(),
                            **{"lag_" + str(lag): v for lag, v in zip(LAGS, prof[0])},
                        )
                    )
    save_rows(a.out / "profiles.csv", rows)
    print("Verified directional curves over", len(paths), "cases", flush=True)


if __name__ == "__main__":
    main()
