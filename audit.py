"""Eligibility and blind-well checks for the paired SPE10 experiments. No post-hoc selection on test."""

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from assess import uncertainty as ensemble_metrics
from protocol import SEED, SPLITS, coords, name, stable_seed, wells, zone

MODELS = {"ddpm_f0": 0.0, "ddpm_f005": 0.05, "ddpm_f01": 0.1, "ddpm_f1": 1.0}
BASE = ("ok", "crf", "sgs")


def save_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def blind_wells(pts, origin):
    # Four masked-out vertical probes. Sampling uses only positions, never property values.
    rng = np.random.default_rng(stable_seed(origin, 30))
    grid = np.stack(np.meshgrid(np.arange(32), np.arange(32)), axis=-1).reshape(-1, 2)
    blind = []
    for p in grid[rng.permutation(len(grid))]:
        if np.min(((pts - p) ** 2).sum(1)) < 36:
            continue
        if blind and np.min(((np.array(blind) - p) ** 2).sum(1)) < 36:
            continue
        blind.append(p)
        if len(blind) == 4:
            return np.array(blind)
    raise ValueError("blind well placement")


def verify(root, split, methods, out):
    source = np.load(root.parent / "volume.npz")["data"]
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_sha256"] == sha256(source.tobytes()).hexdigest()
    assert manifest["seed"] == SEED and manifest["ranges"] == {
        k: list(v) for k, v in SPLITS.items()
    }
    cover = np.zeros(source.shape[1:], np.uint8)
    for i, part in enumerate(SPLITS):
        for z, y, x in coords(part):
            cover[z : z + 32, y : y + 32, x : x + 32] |= 1 << i
    assert set(np.unique(cover)) <= {0, 1, 2, 4} and manifest["voxel_overlap"] == 0
    assert manifest["covered_voxels"] == [int((cover == v).sum()) for v in (1, 2, 4)]
    field = root / split
    keys = sorted(p.stem for p in (field / "gt").glob("*.npz"))
    if split == "test":
        assert keys == sorted(map(name, coords("test")))
    elif split == "uq20":
        assert keys == sorted(manifest["flow_cases"])
    elif split == "val24":
        assert keys == sorted(manifest["validation_cases"])
    else:
        raise ValueError(split)
    checkpoints, epochs = {}, {}
    sampler = sha256(Path(__file__).with_name("sample.py").read_bytes()).hexdigest()
    for m in methods:
        assert keys == sorted(p.stem for p in (field / m).glob("*.npz")), m
        if m in MODELS:
            base = root / "models" / m
            checkpoints[m] = sha256((base / "best.pt").read_bytes()).hexdigest()
            spec = json.loads((base / "config.json").read_text(encoding="utf-8"))
            assert (
                spec["lam"] == MODELS[m] and spec["epochs"] == 40 and spec["steps"] == 0
            )
            assert spec["source"] == manifest["source_sha256"] and spec["seed"] == SEED
            assert spec["train_split"] == manifest["ranges"]
            for f in ("train", "protocol"):
                assert (
                    spec[f + "_sha256"]
                    == sha256(
                        Path(__file__).with_name(f + ".py").read_bytes()
                    ).hexdigest()
                )
            hist = [
                json.loads((base / f"e{i:03d}.json").read_text(encoding="utf-8"))
                for i in range(1, 41)
            ]
            assert all(
                r["epoch"] == i and r["train_cases"] == 3248 and r["val_cases"] == 224
                for i, r in enumerate(hist, 1)
            )
            best = min(hist, key=lambda r: r["val"])
            epochs[m] = best["epoch"]
            assert (
                best["val"]
                == json.loads((base / "done.json").read_text(encoding="utf-8"))["best"]
            )
    rows = []
    for key in keys:
        with np.load(field / "gt" / (key + ".npz"), allow_pickle=False) as f:
            z, y, x = map(int, f["origin"])
            loc = (z, y, x)
            pts = f["wells"]
            ref = f["field"][0]
            assert name(loc) == key and zone(z) == str(f["zone"].item())
            assert loc in coords("val" if split == "val24" else "test")
            assert np.array_equal(wells(stable_seed(loc, 1)), pts)
            assert np.array_equal(ref, source[:, z : z + 32, y : y + 32, x : x + 32])
        probes = blind_wells(pts, loc)
        ref_obs = ref[:, :, pts[:, 1], pts[:, 0]]
        mask = np.zeros((32, 32, 32), bool)
        mask[:, pts[:, 1], pts[:, 0]] = True
        obs_hash = sha256(ref[:, mask].astype("<f4").tobytes()).hexdigest()
        for m in methods:
            n = 1 if m == "ok" else 20 if split == "uq20" else 5
            with np.load(field / m / (key + ".npz"), allow_pickle=False) as f:
                a = f["field"]
                assert a.shape == (n, 2, 32, 32, 32) and np.isfinite(a).all(), (key, m)
                assert np.array_equal(f["wells"], pts)
                assert np.equal(a[:, :, :, pts[:, 1], pts[:, 0]], ref_obs[None]).all()
                assert a.min() >= 0 and a[:, 0].max() <= 0.5 and a[:, 1].max() <= 10.0
                clip = [0.0, 0.0]
                if m in MODELS:
                    cfg = json.loads(str(f["config"].item()))
                    assert (
                        cfg["tag"] == m and cfg["lam"] == MODELS[m] and cfg["reps"] == n
                    )
                    assert cfg["epoch"] == epochs[m] and cfg["sampler"] == sampler
                    assert (
                        cfg["checkpoint"] == checkpoints[m]
                        and int(f["steps"]) == cfg["steps"] == 200
                    )
                    assert int(f["noise_seed"]) == stable_seed(loc, 7) + (
                        50_000_000 if split == "uq20" else 0
                    )
                else:
                    meta = json.loads(str(f["metadata"].item()))
                    assert meta["config"]["method"] == m and meta["config"]["reps"] == n
                    assert (
                        meta["config"]["case"] == key
                        and meta["config"]["obs_sha256"] == obs_hash
                    )
                    assert meta["config"]["seed"] == (None if m == "ok" else 42)
                    clip = np.mean(
                        np.array(meta["fraction_below"]) + meta["fraction_above"],
                        axis=0,
                    )
            rec = dict(
                case=key,
                zone=zone(z),
                method=m,
                probe_xy=json.dumps(probes.tolist(), separators=(",", ":")),
                reps=n,
            )
            for c, ch in enumerate(("poro", "perm")):
                # Preserve [R, Z, Q] ordering before flattening.
                v = (
                    a[:, c][:, :, probes[:, 1], probes[:, 0]]
                    .reshape(n, -1)
                    .astype(float)
                )
                truth = ref[c][:, probes[:, 1], probes[:, 0]].ravel().astype(float)
                scores = ensemble_metrics(v, truth)
                for k in (
                    "ensemble_mae",
                    "ensemble_rmse",
                    "crps",
                    "spread",
                    "coverage90",
                    "width90",
                ):
                    rec[ch + "_" + k] = scores.get(k)
                if m not in MODELS:
                    rec[ch + "_clipped_fraction"] = float(clip[c])
                else:
                    rec[ch + "_clipped_fraction"] = None
                rec[ch + "_at_bounds"] = float(
                    ((a[:, c] == 0) | (a[:, c] == [0.5, 10.0][c])).mean()
                )
            rows.append(rec)
    out.mkdir(parents=True, exist_ok=True)
    save_rows(out / "blind_cases.csv", rows)
    groups = []
    for layer in ("all", "tarbert", "mixed", "ness"):
        for method in methods:
            selected = [
                r
                for r in rows
                if r["method"] == method and (layer == "all" or r["zone"] == layer)
            ]
            g = dict(zone=layer, method=method, cases=len(selected))
            for key in selected[0]:
                if key in ["case", "method", "zone", "probe_xy", "reps"]:
                    continue
                g[key] = (
                    float(np.mean([r[key] for r in selected]))
                    if selected[0][key] is not None
                    else None
                )
            groups.append(g)
    save_rows(out / "blind_zones.csv", groups)
    info = dict(
        split=split,
        cases=len(keys),
        methods=list(methods),
        checkpoints=checkpoints,
        best_epochs=epochs,
        paired=True,
        observed_well_max=0,
        train_test_validation_voxel_overlap=0,
        heldout_columns_per_case=4,
        min_distance=6,
    )
    (out / "verification.json").write_text(
        json.dumps(info, indent=2) + "\n", encoding="utf-8"
    )
    print("VERIFIED", info, flush=True)


def choose(scores):
    # Equal weight to each geological zone. Normalize by the fixed ranges of each attribute.
    data = json.loads((scores / "summary.json").read_text(encoding="utf-8"))
    values = {}
    for m in MODELS:
        layers = []
        for z in ("tarbert", "mixed", "ness"):
            s = data["zones"][z]["methods"][m]
            layers.append(
                np.mean(
                    [
                        s["wasserstein_off_poro"]["mean"] / 0.5,
                        s["wasserstein_off_perm"]["mean"] / 10.0,
                        s["connectivity_error"]["mean"],
                    ]
                )
            )
        values[m] = float(np.mean(layers))
    report = {
        "balanced_validation_score": values,
        "winner": min(values, key=values.get),
        "primary": "ddpm_f1",
        "rule": "mean over zones of (off-well W1(phi)/0.5 + off-well W1(ln1pK)/10 + 6-neighbor absolute connectivity error)/3",
    }
    (scores / "selection.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(report, flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["val24", "test", "uq20"], required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--root", type=Path, default=Path("runs"))
    p.add_argument("--methods", nargs="+")
    a = p.parse_args(argv)
    methods = (
        a.methods
        or {
            "val24": list(MODELS),
            "test": [*BASE, *MODELS],
            "uq20": ["crf", "sgs", *MODELS],
        }[a.split]
    )
    verify(a.root, a.split, methods, a.out)
    if a.split == "val24":
        choose(a.out)


if __name__ == "__main__":
    main()
