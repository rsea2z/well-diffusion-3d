"""SPE10 patch waterflood benchmark. Requires NumPy and the OPM Flow executable.

Run from Linux, including WSL. Place `flow` on PATH, set FLOW_BIN, or pass
--flow. Each method supplies one NPZ per case with
field[R, 2, z, y, x] = (porosity, ln(1+Kx/mD)) and wells[4, 2] = (x, y).
One injector, three producers. The GT cases and conditioning wells are shared
by every method. Each solver run has its own private temporary directory.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time

import numpy as np


# Adapted from SPE10 Model 2 (SPE10_MODEL2.DATA, Statoil, 2015).
# Database ODbL, contents DbCL: https://opendatacommons.org/licenses/
# All fields share this synthetic oil-water benchmark. No observed dynamics.
DECK = """RUNSPEC
TITLE
 SPE10 PATCH WATERFLOOD
DIMENS
 32 32 32 /
OIL
WATER
FIELD
EQLDIMS
 /
TABDIMS
 /
WELLDIMS
 4 32 1 4 /
UNIFOUT
START
 1 'FEB' 1967 /
GRID
DX
 32768*20 /
DY
 32768*10 /
DZ
 32768*2 /
TOPS
 1024*12000 /
{props}
PROPS
SWOF
 0.200 0.0000 1.0000 0
 0.250 0.0069 0.8403 0
 0.300 0.0278 0.6944 0
 0.350 0.0625 0.5625 0
 0.400 0.1111 0.4444 0
 0.450 0.1736 0.3403 0
 0.500 0.2500 0.2500 0
 0.550 0.3403 0.1736 0
 0.600 0.4444 0.1111 0
 0.650 0.5625 0.0625 0
 0.700 0.6944 0.0278 0
 0.750 0.8403 0.0069 0
 0.800 1.0000 0.0000 0 /
DENSITY
 53 64 0.0624 /
PVDO
 300 1.05 2.85
 800 1.02 2.99
 8000 1.01 3 /
PVTW
 6000 1.01 0.000003 0.3 0 /
ROCK
 6000 0.000001 /
SOLUTION
EQUIL
 12000 6000 12170 0 12000 0 1* 1* 0 /
SUMMARY
FPR
FOPT
FWCT
FWPT
FWIT
WBHP
 'INJ' /
SCHEDULE
WELSPECS
{specs}
/
COMPDAT
{completions}
/
WCONINJE
 'INJ' 'WATER' 'OPEN' 'RESV' 1* 500 10000 /
/
WCONPROD
 'P1' 'OPEN' 'BHP' 5* 4000 /
 'P2' 'OPEN' 'BHP' 5* 4000 /
 'P3' 'OPEN' 'BHP' 5* 4000 /
/
TSTEP
 1 2 4 7 7 9 11*30 5 /
END
"""


def resolve_flow(executable=None):
    """Resolve OPM Flow from an explicit path/name, FLOW_BIN, or PATH."""
    candidate = executable or os.environ.get("FLOW_BIN") or "flow"
    resolved = shutil.which(candidate)
    return str(Path(resolved).absolute()) if resolved else None


def make_deck(field, wells):
    if field.shape != (2, 32, 32, 32) or not np.isfinite(field).all():
        raise ValueError("Expected a finite field of shape (2, 32, 32, 32)")
    if (
        wells.shape != (4, 2)
        or not np.issubdtype(wells.dtype, np.integer)
        or np.any((wells < 0) | (wells > 31))
        or len(np.unique(wells, axis=0)) != 4
    ):
        raise ValueError("Expected four distinct integer (x,y) well locations")
    phi, logk = field.astype(np.float64)
    min_lk = np.log1p(0.001)
    audit = dict(
        n_cells=int(phi.size),
        poro_low=int((phi < 0.001).sum()),
        poro_high=int((phi > 0.5).sum()),
        perm_low=int((logk < min_lk).sum()),
        perm_high=int((logk > 10).sum()),
    )
    kx = np.expm1(np.clip(logk, min_lk, 10))
    # Eclipse I index varies fastest, consistent with C-order (z,y,x).
    props = []
    for key, arr in [
        ("PORO", np.clip(phi, 0.001, 0.5)),
        ("PERMX", kx),
        ("PERMY", kx),
        ("PERMZ", 0.1 * kx),
    ]:
        lines = [" ".join("%.8g" % x for x in row) for row in arr.reshape(-1, 8)]
        props.append(key + "\n" + "\n".join(lines) + "\n/")
    specs, comp = [], []
    for i, (x, y) in enumerate(wells + 1):
        name = f"P{i}" if i else "INJ"
        fluid = "OIL" if i else "WATER"
        specs.append(f" '{name}' 'G1' {x} {y} 12001 '{fluid}' /")
        comp.append(f" '{name}' {x} {y} 1 32 'OPEN' 2* 2 /")
    return (
        DECK.format(
            props="\n".join(props),
            specs="\n".join(specs),
            completions="\n".join(comp),
        ),
        audit,
    )


def eclipse_arrays(path):
    """Read standard unformatted big-endian Eclipse summaries only."""
    with path.open("rb") as f:

        def record():
            raw = f.read(4)
            if not raw:
                return None
            (size,) = struct.unpack(">I", raw)
            data = f.read(size)
            if len(data) != size or f.read(4) != raw:
                raise ValueError(f"Broken Fortran record in {path}")
            return data

        while (hdr := record()) is not None:
            label, count, code = struct.unpack(">8si4s", hdr)
            dtype = np.dtype(
                {
                    b"CHAR": "S8",
                    b"INTE": ">i4",
                    b"REAL": ">f4",
                    b"DOUB": ">f8",
                    b"LOGI": ">i4",
                }[code]
            )
            data = bytearray()
            while len(data) < count * dtype.itemsize:
                chunk = record()
                if not chunk:
                    raise ValueError(f"Missing data in {path}")
                data.extend(chunk)
            if len(data) != count * dtype.itemsize:
                raise ValueError(f"Bad array length in {path}")
            yield label.decode().strip(), np.frombuffer(data, dtype)


def read_curves(directory):
    spec = dict(eclipse_arrays(directory / "RUN.SMSPEC"))
    names = [v.decode().strip() for v in spec["KEYWORDS"]]
    units = [v.decode().strip().upper() for v in spec["UNITS"]]
    rows = np.array(
        [a for k, a in eclipse_arrays(directory / "RUN.UNSMRY") if k == "PARAMS"],
        dtype=float,
    )
    if rows.ndim != 2 or rows.shape[1] != len(names) or not np.isfinite(rows).all():
        raise ValueError("Invalid OPM summary values")
    curves = {}
    for key, unit in [
        ("TIME", "DAYS"),
        ("FOPT", "STB"),
        ("FWCT", ""),
        ("FWPT", "STB"),
        ("FWIT", "STB"),
        ("FPR", "PSIA"),
        ("WBHP", "PSIA"),
    ]:
        if names.count(key) != 1 or units[names.index(key)] != unit:
            raise ValueError(f"Unexpected {key} or units: {list(zip(names, units))}")
        curves[key] = rows[:, names.index(key)]
    days = curves["TIME"]
    if days[0] > 1.001 or np.any(np.diff(days) <= 0) or abs(days[-1] - 365) > 0.001:
        raise ValueError(
            f"Incomplete run or invalid time axis: {days[:2]} ... {days[-2:]}"
        )
    if (
        curves["FOPT"][-1] <= 0
        or curves["FWIT"][-1] <= 0
        or np.any(np.diff(curves["FOPT"]) < -0.01)
        or np.min(curves["FPR"]) <= 0
        or np.min(curves["FWCT"]) < -1e-5
        or np.max(curves["FWCT"]) > 1.00001
    ):
        raise ValueError("Unphysical summary or no oil production/water injection")
    # Compare on a common daily grid, regardless of adaptive substeps.
    return {
        k: np.interp(np.arange(1, 366), days, v).tolist() for k, v in curves.items()
    }


def write_json(path, obj):
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def simulate(args, case, method, rep, field, wells):
    folder = args.out / "runs" / method / case
    folder.mkdir(exist_ok=True, parents=True)
    target = folder / f"r{rep}.json"
    deck, audit = make_deck(field, wells)
    digest = hashlib.sha256(deck.encode("ascii")).hexdigest()
    if target.exists():
        result = json.loads(target.read_text(encoding="utf-8"))
        if result["deck_sha256"] != digest or result["flow_version"] != args.version:
            raise ValueError(
                f"Changed input or simulator for {target}; use a fresh --out"
            )
        return result
    started = time.monotonic()
    with tempfile.TemporaryDirectory(prefix="spe10_") as tmp:
        root = Path(tmp)
        with (root / "RUN.DATA").open("w", encoding="ascii", newline="\n") as fh:
            fh.write(deck)
        with (folder / f"r{rep}.log").open("w", encoding="utf-8") as log:
            subprocess.run(
                [args.flow, "RUN.DATA"],
                cwd=root,
                check=True,
                timeout=args.timeout,
                env={
                    **os.environ,
                    "OMP_NUM_THREADS": "1",
                    "OPENBLAS_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                },
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        curves = read_curves(root)
    result = dict(
        case=case,
        method=method,
        realization=rep,
        wells_xy=wells.tolist(),
        flow_version=args.version,
        deck_sha256=digest,
        clipping=audit,
        runtime_s=round(time.monotonic() - started, 3),
        curves=curves,
    )
    write_json(target, result)
    return result


def metrics(curves, truth):
    fwct = np.asarray(curves["FWCT"])

    def breakthrough(c):
        ids = np.flatnonzero(np.asarray(c["FWCT"]) >= 0.01)
        return int(ids[0]) + 1 if len(ids) else None

    bt, ref = breakthrough(curves), breakthrough(truth)
    return dict(
        oil_stb=curves["FOPT"][-1],
        water_stb=curves["FWPT"][-1],
        injected_stb=curves["FWIT"][-1],
        fwct_day365=curves["FWCT"][-1],
        bt_day=bt,
        bt_censored=bt is None,
        gt_bt_day=ref,
        bt_abs_days=abs(bt - ref) if bt is not None and ref is not None else None,
        bt_status_diff=int((bt is None) != (ref is None)),
        oil_abs_stb=abs(curves["FOPT"][-1] - truth["FOPT"][-1]),
        oil_ape_pct=100 * abs(curves["FOPT"][-1] / truth["FOPT"][-1] - 1),
        fwct_mae=float(np.mean(abs(fwct - truth["FWCT"]))),
        pressure_mae_psi=float(np.mean(abs(np.asarray(curves["FPR"]) - truth["FPR"]))),
    )


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fields", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--methods", nargs="+", default=["gt", "ok", "crf", "ddpm_f1"])
    p.add_argument(
        "--flow",
        default=None,
        help="OPM Flow executable (defaults to FLOW_BIN or flow on PATH)",
    )
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--limit", type=int, help="First N case IDs, sorted by filename")
    p.add_argument("--cases", nargs="+", help="Specific IDs, without .npz")
    p.add_argument("--reps", type=int, help="Maximum realizations per method and case")
    p.add_argument("--timeout", type=int, default=1800, help="Seconds per solver run")
    args = p.parse_args(argv)
    flow_bin = resolve_flow(args.flow)
    if not flow_bin:
        p.error(
            "Install OPM Flow on PATH, set FLOW_BIN, or supply --flow /path/to/flow"
        )
    args.flow = flow_bin
    args.version = subprocess.check_output(
        [args.flow, "--version"], stderr=subprocess.STDOUT, text=True, timeout=60
    ).strip()
    print("Flow:", args.version, flush=True)
    methods = list(dict.fromkeys(["gt", *args.methods]))
    cases = args.cases or sorted(f.stem for f in (args.fields / "gt").glob("*.npz"))
    cases = cases[: args.limit]
    if (
        not cases
        or (args.limit is not None and args.limit < 1)
        or (args.reps is not None and args.reps < 1)
        or args.jobs < 1
    ):
        p.error("No cases or invalid count")
    if len(set(cases)) != len(cases):
        p.error("Duplicate case IDs")
    args.out.mkdir(parents=True, exist_ok=True)
    errors = []
    results = {}
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        pending = {}
        for case in cases:
            for method in methods:
                src = args.fields / method / f"{case}.npz"
                with np.load(src, allow_pickle=False) as data:
                    fields, wells = data["field"], data["wells"]
                if fields.ndim != 5 or not fields.shape[0]:
                    raise ValueError(f"Bad shape in {src}")
                if method == "gt":
                    if fields.shape[0] != 1:
                        raise ValueError(f"Expected one GT in {src}")
                    obs = wells
                elif not np.array_equal(obs, wells):
                    raise ValueError(f"Different well controls in {src}")
                for r, field in enumerate(fields[: args.reps]):
                    task = pool.submit(simulate, args, case, method, r, field, wells)
                    pending[task] = (case, method, r)
        for i, task in enumerate(as_completed(pending), 1):
            key = pending[task]
            try:
                results[key] = task.result()
                status = f"{results[key]['runtime_s']} s"
            except Exception as exc:
                errors.append(dict(key=key, error=repr(exc)))
                status = f"FAILED {exc}"
            print(f"[{i}/{len(pending)}]", *key, status, flush=True)
    write_json(args.out / "errors.json", errors)
    if errors:
        raise SystemExit(
            f"{len(errors)} failed runs; see errors.json. No new aggregate."
        )
    rows = []
    for (case, method, rep), result in sorted(results.items()):
        truth = results[case, "gt", 0]["curves"]
        rows.append(
            dict(
                case=case,
                method=method,
                realization=rep,
                **result["clipping"],
                **metrics(result["curves"], truth),
            )
        )
    with (args.out / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for method in methods:
        group = [r for r in rows if r["method"] == method]
        summary[method] = dict(
            n_runs=len(group),
            n_cases=len(cases),
            n_both_breakthrough=sum(r["bt_abs_days"] is not None for r in group),
        )
        for key in (
            "oil_abs_stb",
            "oil_ape_pct",
            "fwct_mae",
            "pressure_mae_psi",
            "bt_status_diff",
            "bt_abs_days",
        ):
            vals = [
                [r[key] for r in group if r["case"] == c and r[key] is not None]
                for c in cases
            ]
            means = [float(np.mean(v)) for v in vals if v]
            summary[method][key] = float(np.mean(means)) if means else None
    write_json(args.out / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
