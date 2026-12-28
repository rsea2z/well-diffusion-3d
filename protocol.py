"""Prepare the SPE10 volume, non-overlapping slabs, four-well guides and case lists."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import QhullError

SEED = 271828
SPLITS = {"train": (0, 144), "val": (144, 180), "test": (180, 220)}
SCALE = np.array([0.5, 10.0], np.float32)[..., None, None, None]

BANK = 8192


def atomic_npz(path, **kw):
    path = Path(path)
    path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_suffix(".part")
    with tmp.open("wb") as fh:
        np.savez(fh, **kw)
    tmp.replace(path)


def coords(split):
    lo, hi = SPLITS[split]
    return [
        (z, y, x)
        for z in range(0, 54, 4)
        for y in range(lo, hi - 31, 4)
        for x in range(0, 29, 4)
    ]


def crop(a, key):
    z, y, x = key
    return a[:, z : z + 32, y : y + 32, x : x + 32]


def name(key):
    return "z%02d_y%03d_x%02d" % tuple(key)


def zone(z):
    return "tarbert" if z + 32 <= 35 else ("ness" if z >= 35 else "mixed")


def stable_seed(key, salt):
    z, y, x = map(int, key)
    return SEED + 2_000_000 * salt + (z * 220 + y) * 60 + x


def wells(seed):
    rng = np.random.default_rng(seed)
    pts = []
    for _ in range(2000):
        x, y = map(int, rng.integers(0, 32, size=2))
        if all((x - a) ** 2 + (y - b) ** 2 >= 100 for a, b in pts):
            pts.append((x, y))
            if len(pts) == 4:
                return np.asarray(pts, dtype=np.int32)
    raise RuntimeError("Unable to place wells")


XY = np.stack(np.meshgrid(np.arange(32), np.arange(32)), axis=-1).reshape(-1, 2)


def interp(pts):
    # Linear interpolation per layer of vertical wells, nearest outside the hull.
    dist2 = np.sum((XY[:, None, :] - pts[None, :, :]) ** 2, axis=-1)
    try:
        w = LinearNDInterpolator(pts, np.eye(4))(XY)
    except QhullError:
        w = np.full((len(XY), 4), np.nan)
    missing = ~np.isfinite(w).all(1)
    w[missing] = np.eye(4)[dist2[missing].argmin(1)]
    pos = pts[:, 1] * 32 + pts[:, 0]
    w[pos] = np.eye(4)
    assert np.allclose(w.sum(1), 1)
    dm = 1 / (1 + 0.15 * np.sqrt(dist2.min(1)))
    return pos.astype("int64"), w.T.astype("f"), dm.astype("f")


REFERENCE_SHA256 = "73d280367a30cc425db0f7be36b329a940e48c93a34e10d84298bfc49b563879"


def read_values(path):
    """Read the plain ASCII files and SPE10 include files, x changing fastest."""
    chunks = []
    with path.open(encoding="ascii") as f:
        for line in f:
            line = line.partition("--")[0].replace("/", " ").strip()
            if not line or line.upper() in {"PORO", "PERMX", "PERMY", "PERMZ"}:
                continue
            if "*" in line:
                for token in line.split():
                    count, mark, value = token.partition("*")
                    chunks.append(((value + " ") * int(count)) if mark else token + " ")
            else:
                chunks.append(line)
    return np.fromstring(" ".join(chunks), sep=" ", dtype=np.float32)


def prepare(out, phi_file, perm_file):
    phi = read_values(phi_file)
    k = read_values(perm_file)
    n = 85 * 220 * 60
    if phi.size != n or k.size != 3 * n:
        raise ValueError(
            f"Expected {n} porosities and {3 * n} permeabilities, found {phi.size} and {k.size}"
        )
    # The original Case 2 ASCII release has zeros where the simulation deck
    # applies a small floor. Convert only the known, unmodified input variant.
    if (
        hashlib.sha256(phi.astype("<f4").tobytes()).hexdigest()
        == "28b22dbdeba30c73316da2fadc1b6e8213496ff5800c42988a42c204899c75a1"
    ):
        phi[phi == 0] = 1e-7
        phi[[1413, 1448, 1452]] = 1e-6
        phi[1121994] = 0
    raw = np.stack((phi, np.log1p(np.maximum(k[:n], 0)))).reshape(2, 85, 220, 60)
    if not (np.isfinite(raw).all() and (raw >= 0).all() and (raw <= SCALE).all()):
        raise ValueError("Check the input units and grid ordering")
    digest = hashlib.sha256(raw.tobytes()).hexdigest()
    print("Volume SHA-256", digest)
    if digest != REFERENCE_SHA256:
        print(
            "Warning: differs from the study checksum. Check source files, order and NumPy build before training."
        )
    atomic_npz(out, data=raw)


def build(source, out):
    raw = np.load(source)["data"]
    assert raw.shape == (2, 85, 220, 60) and (raw >= 0).all() and (raw <= SCALE).all()
    cover = np.zeros(raw.shape[1:], np.uint8)
    summary = {
        "source_sha256": hashlib.sha256(raw.tobytes()).hexdigest(),
        "seed": SEED,
        "ranges": SPLITS,
        "counts": {},
        "validation_cases": [],
        "flow_cases": [],
    }
    for bit, split in enumerate(SPLITS):
        ks = coords(split)
        for key in ks:
            z, y, x = key
            cover[z : z + 32, y : y + 32, x : x + 32] |= 1 << bit
        summary["counts"][split] = {
            t: sum(zone(k[0]) == t for k in ks) for t in ("tarbert", "mixed", "ness")
        }
    assert set(np.unique(cover)).issubset({0, 1, 2, 4})
    summary["voxel_overlap"] = 0
    summary["covered_voxels"] = [int((cover == (1 << i)).sum()) for i in range(3)]
    print(summary, flush=True)
    for split in ("test", "val"):
        for key in coords(split):
            w = wells(stable_seed(key, 1))
            atomic_npz(
                out / split / "gt" / (name(key) + ".npz"),
                field=crop(raw, key)[None],
                wells=w,
                origin=np.asarray(key),
                zone=zone(key[0]),
                well_seed=stable_seed(key, 1),
            )
    # Pre-select a balanced dynamic subset before seeing any predictions.
    for layer in ("tarbert", "mixed", "ness"):
        for split, tag, n in [
            ("test", "flow_cases", 4),
            ("val", "validation_cases", 8),
        ]:
            ks = [k for k in coords(split) if zone(k[0]) == layer]
            rng = np.random.default_rng(SEED + len(layer) + len(split))
            summary[tag].extend(
                name(ks[j]) for j in rng.choice(len(ks), n, replace=False)
            )
    (out / "manifest.json").write_text(json.dumps(summary, indent=2))
    # Match the selected validation windows and the independent larger ensemble.
    for subset, parent, keys in [
        ("val24", "val", summary["validation_cases"]),
        ("uq20", "test", summary["flow_cases"]),
    ]:
        dest = out / subset / "gt"
        dest.mkdir(exist_ok=True, parents=True)
        for key in keys:
            shutil.copyfile(out / parent / "gt" / (key + ".npz"), dest / (key + ".npz"))
    bank = [interp(wells(SEED + 100_000_000 + i)) for i in range(BANK)]
    idx, w, dm = map(np.stack, zip(*bank))
    atomic_npz(out / "train_conditions.npz", idx=idx, w=w, dm=dm)
    print("ready", bank[0][0], len(bank))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=("prepare", "build"))
    p.add_argument("--source", type=Path, default=Path("volume.npz"))
    p.add_argument("--out", type=Path, default=Path("runs"))
    p.add_argument("--phi", type=Path, default=Path("data/SPE10MODEL2_PHI.INC"))
    p.add_argument("--perm", type=Path, default=Path("data/SPE10MODEL2_PERM.INC"))
    a = p.parse_args()
    if a.task == "prepare":
        prepare(a.source, a.phi, a.perm)
    else:
        build(a.source, a.out)
