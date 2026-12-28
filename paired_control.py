"""All four nonzero cyclic re-pairings of the five validation-selected draws.

Run in the directory containing runs/. Uses OPM Flow from --flow, FLOW_BIN,
or PATH when --shard is given; without --shard, validates saved runs and
writes runs/pairing/control.csv without invoking Flow.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import numpy as np

from assess import uncertainty
from flow_bench import make_deck, resolve_flow, simulate

ROOT = Path("runs")
OUT = ROOT / "pairing"
METHOD = "ddpm_f005"
KEYS = ("FPR", "FOPT", "FWCT")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def cache(method, case, i, root=ROOT):
    return root / f"flow_{method}" / "runs" / method / case / f"r{i}.json"


def base(case, method=METHOD, root=ROOT):
    with np.load(root / "test" / method / f"{case}.npz", allow_pickle=False) as a:
        fields = a["field"]
        wells = a["wells"]
    assert fields.shape == (5, 2, 32, 32, 32)
    with np.load(root / "test" / "gt" / f"{case}.npz", allow_pickle=False) as a:
        assert np.array_equal(wells, a["wells"])
        truth = a["field"][0]
        zone = str(a["zone"].item())
    assert (
        fields[:, :, :, wells[:, 1], wells[:, 0]]
        == truth[None, :, :, wells[:, 1], wells[:, 0]]
    ).all()
    return fields, wells, truth, zone


def shifted(fields, s):
    b = fields.copy()
    b[:, 1] = np.roll(fields[:, 1], -s, axis=0)
    assert np.array_equal(b[:, 1], fields[(np.arange(5) + s) % 5, 1])
    return b


def run(cases, shard, jobs, flow=None, root=ROOT, out=None, method=METHOD):
    out_dir = root / "pairing" if out is None else out
    flow_bin = resolve_flow(flow)
    if not flow_bin:
        raise FileNotFoundError(
            "Install OPM Flow on PATH, set FLOW_BIN, or supply --flow /path/to/flow"
        )
    version = subprocess.check_output(
        [flow_bin, "--version"], stderr=subprocess.STDOUT, text=True, timeout=60
    ).strip()
    assert version == read(cache("gt", cases[0], 0, root=root))["flow_version"]
    args = SimpleNamespace(out=out_dir, flow=flow_bin, timeout=1800, version=version)
    with ThreadPoolExecutor(jobs) as pool:
        plans = {}
        for c in cases[shard::3]:
            a, w, *_ = base(c, method=method, root=root)
            for s in range(1, 5):
                for r, b in enumerate(shifted(a, s)):
                    plans[pool.submit(simulate, args, c, f"shift{s}", r, b, w)] = (
                        c,
                        s,
                        r,
                    )
        fail = []
        for i, fut in enumerate(as_completed(plans), 1):
            try:
                print(i, len(plans), plans[fut], fut.result()["runtime_s"], flush=True)
            except Exception as exc:
                fail.append((plans[fut], str(exc)))
        if fail:
            raise RuntimeError(fail)


def summarize(cases, root=ROOT, out=None, method=METHOD):
    out_dir = root / "pairing" if out is None else out
    rows = []
    for c in cases:
        a, w, v, z = base(c, method=method, root=root)
        truth = read(cache("gt", c, 0, root=root))
        off = np.ones(v.shape[1:], bool)
        off[:, w[:, 1], w[:, 0]] = False
        ref = np.corrcoef(v[:, off])[0, 1]
        for s in range(5):
            b = shifted(a, s)
            arr = []
            for i, field in enumerate(b):
                rec = read(
                    out_dir / "runs" / f"shift{s}" / c / f"r{i}.json"
                    if s
                    else cache(method, c, i, root=root)
                )
                deck, audit = make_deck(field, w)
                assert (
                    rec["deck_sha256"]
                    == hashlib.sha256(deck.encode("ascii")).hexdigest()
                )
                assert (
                    rec["flow_version"] == truth["flow_version"]
                    and rec["wells_xy"] == w.tolist()
                    and audit == rec["clipping"]
                )
                assert (
                    rec["realization"] == i
                    and rec["case"] == c
                    and rec["method"] == (f"shift{s}" if s else method)
                )
                assert rec["curves"]["TIME"] == list(range(1, 366))
                arr.append([rec["curves"][k] for k in KEYS])
            x = np.array(arr)
            assert x.shape == (5, 3, 365) and np.isfinite(x).all()
            rho = [np.corrcoef(t[:, off])[0, 1] for t in b]
            row = dict(
                case=c,
                zone=z,
                offset=s,
                r_gt=ref,
                r_mean=np.mean(rho),
                r_abs=np.mean(np.abs(rho - ref)),
            )
            for j, k in enumerate(KEYS):
                span = slice(-1, None) if k == "FOPT" else slice(None)
                t = np.array(truth["curves"][k])[span]
                row[k] = uncertainty(x[:, j, span], t)["crps"]
            rows.append(row)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "control.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    for k in ["r_mean", "r_abs", *KEYS]:
        g = np.array([r[k] for r in rows]).reshape(len(cases), 5)
        print(
            k,
            g.mean(0),
            "unpaired",
            g[:, 1:].mean(),
            "lower in",
            (g[:, 0] < g[:, 1:].mean(1)).sum(),
        )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=int, choices=(0, 1, 2))
    p.add_argument("--jobs", type=int, default=5)
    p.add_argument(
        "--flow",
        default=None,
        help="OPM Flow executable (defaults to FLOW_BIN or flow on PATH)",
    )
    args = p.parse_args(argv)
    if args.jobs < 1:
        p.error("--jobs must be positive")
    assert read(ROOT / "scores_val24" / "selection.json")["winner"] == METHOD
    cases = read(ROOT / "manifest.json")["flow_cases"]
    assert len(set(cases)) == len(cases) == 12
    if args.shard is None:
        summarize(cases)
    else:
        run(cases, args.shard, args.jobs, flow=args.flow)


if __name__ == "__main__":
    main()
