"""CPU-only tests. Put OPM Flow on PATH or set FLOW_BIN to run two real 365-day runs."""

import csv
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

import numpy as np

from flow_bench import (
    eclipse_arrays,
    make_deck,
    metrics,
    read_curves,
    resolve_flow,
    write_json,
)
from flow_report import merge


def _write_record(fh, payload):
    marker = struct.pack(">I", len(payload))
    fh.write(marker)
    fh.write(payload)
    fh.write(marker)


def _write_eclipse_array(fh, label, values, code, chunk_items=None):
    dtype = np.dtype(
        {
            b"CHAR": "S8",
            b"INTE": ">i4",
            b"REAL": ">f4",
            b"DOUB": ">f8",
            b"LOGI": ">i4",
        }[code]
    )
    arr = np.asarray(values, dtype=dtype)
    hdr = struct.pack(">8si4s", label.ljust(8).encode("ascii"), arr.size, code)
    _write_record(fh, hdr)
    step = chunk_items or max(arr.size, 1)
    for start in range(0, arr.size, step):
        _write_record(fh, arr[start : start + step].tobytes())


class FlowTests(unittest.TestCase):
    def setUp(self):
        self.wells = np.array([[16, 16], [1, 1], [30, 1], [30, 30]])
        self.field = np.empty((2, 32, 32, 32), dtype=np.float32)
        self.field[0] = 0.22
        self.field[1] = np.log1p(10.0)

    def test_grid_and_limits(self):
        self.field[0, 1, 3, 4] = 0
        self.field[1, 0, 0, 0] = -1
        self.field[1, 0, 0, 1] = 12
        deck, audit = make_deck(self.field, self.wells)
        self.assertEqual(
            audit,
            dict(n_cells=32768, poro_low=1, poro_high=0, perm_low=1, perm_high=1),
        )
        self.assertIn("'INJ' 'G1' 17 17 12001 'WATER'", deck)
        self.assertIn("'P2' 31 2 1 32 'OPEN'", deck)

        def values(key):
            return np.fromstring(deck.split(key + "\n")[1].split("/")[0], sep=" ")

        self.assertEqual(
            np.flatnonzero(values("PORO") < 0.1).tolist(), [32 * 32 + 3 * 32 + 4]
        )
        np.testing.assert_allclose(
            values("PERMX")[:3], [0.001, np.expm1(10.0), 10.0], rtol=1e-6
        )
        np.testing.assert_allclose(values("PERMZ"), values("PERMX") * 0.1)
        self.assertRaises(ValueError, make_deck, self.field, self.wells * 0)
        self.field[1, 3, 3, 3] = np.nan
        self.assertRaises(ValueError, make_deck, self.field, self.wells)

    def test_censored_and_uncensored(self):
        obs = dict(
            FWCT=[0.0, 0.01, 0.05], FWIT=[100], FOPT=[100], FWPT=[25], FPR=[6000]
        )
        sim = dict(obs, FWCT=[0.0, 0.0, 0.03], FOPT=[110], FPR=[5980])
        report = metrics(sim, obs)
        self.assertEqual(report["bt_day"], 3)
        self.assertEqual(report["bt_abs_days"], 1)
        self.assertAlmostEqual(report["fwct_mae"], 0.01)
        self.assertEqual(report["pressure_mae_psi"], 20)
        self.assertAlmostEqual(report["oil_ape_pct"], 10)
        report = metrics(dict(sim, FWCT=[0.0, 0.0, 0.0]), obs)
        self.assertIsNone(report["bt_abs_days"])
        self.assertEqual(report["bt_status_diff"], 1)

    def test_eclipse_arrays_and_read_curves(self):
        keywords = [
            b"TIME    ",
            b"FOPT    ",
            b"FWCT    ",
            b"FWPT    ",
            b"FWIT    ",
            b"FPR     ",
            b"WBHP    ",
        ]
        units = [
            b"DAYS    ",
            b"STB     ",
            b"        ",
            b"STB     ",
            b"STB     ",
            b"PSIA    ",
            b"PSIA    ",
        ]
        steps = [
            [1.0, 100.0, 0.0, 0.0, 500.0, 5990.0, 6500.0],
            [183.0, 50000.0, 0.02, 2000.0, 91500.0, 5500.0, 7200.0],
            [365.0, 90000.0, 0.25, 25000.0, 182500.0, 5200.0, 7800.0],
        ]
        with TemporaryDirectory() as folder:
            root = Path(folder)
            with (root / "RUN.SMSPEC").open("wb") as fh:
                _write_eclipse_array(fh, "KEYWORDS", keywords, b"CHAR", chunk_items=3)
                _write_eclipse_array(fh, "UNITS", units, b"CHAR", chunk_items=4)
            with (root / "RUN.UNSMRY").open("wb") as fh:
                for row in steps:
                    _write_eclipse_array(fh, "PARAMS", row, b"REAL", chunk_items=4)
            spec = dict(eclipse_arrays(root / "RUN.SMSPEC"))
            self.assertEqual(
                [k.decode().strip() for k in spec["KEYWORDS"]],
                ["TIME", "FOPT", "FWCT", "FWPT", "FWIT", "FPR", "WBHP"],
            )
            curves = read_curves(root)
            self.assertEqual(curves["TIME"], list(range(1, 366)))
            self.assertAlmostEqual(curves["FOPT"][0], 100.0)
            self.assertAlmostEqual(curves["FOPT"][182], 50000.0)
            self.assertAlmostEqual(curves["FOPT"][-1], 90000.0)
            self.assertAlmostEqual(curves["FWCT"][91], 0.01)

            # Truncated Fortran record must fail loudly.
            bad = root / "BROKEN.UNSMRY"
            bad.write_bytes((root / "RUN.UNSMRY").read_bytes()[:-2])
            with self.assertRaises(ValueError):
                list(eclipse_arrays(bad))

    def test_resolve_flow_env_and_path(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            ext = ".cmd" if os.name == "nt" else ""
            path_bin = root / f"flow{ext}"
            env_bin = root / f"custom_flow{ext}"
            for exe in (path_bin, env_bin):
                exe.write_text("@echo off\n" if os.name == "nt" else "#!/bin/sh\n")
                exe.chmod(0o755)
            with mock.patch.dict(
                os.environ, {"PATH": str(root), "FLOW_BIN": ""}, clear=False
            ):
                self.assertEqual(Path(resolve_flow()), path_bin.absolute())
            with mock.patch.dict(
                os.environ, {"PATH": str(root), "FLOW_BIN": str(env_bin)}, clear=False
            ):
                self.assertEqual(Path(resolve_flow()), env_bin.absolute())
                self.assertEqual(Path(resolve_flow(str(path_bin))), path_bin.absolute())
            with mock.patch.dict(os.environ, {"PATH": "", "FLOW_BIN": ""}, clear=False):
                self.assertIsNone(resolve_flow())

    def test_merge_cached_runs(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            fields = root / "test"
            deck, audit = make_deck(self.field, self.wells)
            digest = hashlib.sha256(deck.encode("ascii")).hexdigest()
            days = list(range(1, 366))
            curves = dict(
                TIME=days,
                FOPT=[100.0 * d for d in days],
                FWCT=[0.0 if d < 100 else 0.02 for d in days],
                FWPT=[0.0 if d < 100 else 10.0 * (d - 99) for d in days],
                FWIT=[500.0 * d for d in days],
                FPR=[5800.0 for _ in days],
                WBHP=[7000.0 for _ in days],
            )
            src = root / "flow_out"
            for method in ("gt", "copy"):
                (fields / method).mkdir(parents=True)
                np.savez(
                    fields / method / "pilot.npz",
                    field=self.field[None],
                    wells=self.wells,
                    zone="ness",
                )
                run_dir = src / "runs" / method / "pilot"
                run_dir.mkdir(parents=True)
                write_json(
                    run_dir / "r0.json",
                    dict(
                        case="pilot",
                        method=method,
                        realization=0,
                        wells_xy=self.wells.tolist(),
                        flow_version="flow 2021.10",
                        deck_sha256=digest,
                        clipping=audit,
                        runtime_s=1.0,
                        curves=curves,
                    ),
                )
            report_dir = root / "report"
            merge(fields, [src], ["copy"], ["pilot"], report_dir, None)
            with (report_dir / "flow_zones.csv").open(encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 4)
            for row in rows:
                self.assertEqual(float(row["oil_abs_stb"]), 0.0)
                self.assertEqual(float(row["fwct_mae"]), 0.0)
                self.assertEqual(float(row["pressure_mae_psi"]), 0.0)
            audit_json = json.loads(
                (report_dir / "flow_audit.json").read_text(encoding="utf-8")
            )
            self.assertEqual(audit_json["flow_version"], "flow 2021.10")
            self.assertEqual(audit_json["case_ids"], ["pilot"])

            # Tampered deck digest must fail verification.
            tampered = src / "runs" / "copy" / "pilot" / "r0.json"
            rec = json.loads(tampered.read_text(encoding="utf-8"))
            rec["deck_sha256"] = "0" * 64
            write_json(tampered, rec)
            with self.assertRaises(ValueError):
                merge(fields, [src], ["copy"], ["pilot"], root / "report_bad", None)

    @unittest.skipUnless(
        resolve_flow(), "Install OPM Flow on PATH or set FLOW_BIN to run OPM Flow"
    )
    def test_real_solver(self):
        flow_bin = resolve_flow()
        with TemporaryDirectory() as folder:
            home = Path(folder)
            for method in ("gt", "copy"):
                (home / method).mkdir()
                np.savez(
                    home / method / "pilot.npz",
                    field=self.field[None],
                    wells=self.wells,
                    zone="ness",
                )
            out = home / "outputs"
            cmd = [
                sys.executable,
                "-B",
                str(Path(__file__).with_name("flow_bench.py")),
                "--flow",
                flow_bin,
                "--fields",
                str(home),
                "--out",
                str(out),
                "--methods",
                "gt",
                "copy",
                "--jobs",
                "2",
            ]
            subprocess.run(cmd, check=True)
            self.assertFalse(
                json.loads((out / "errors.json").read_text(encoding="utf-8"))
            )
            merge(home, [out], ["copy"], ["pilot"], home / "report", None)
            with (home / "report" / "flow_zones.csv").open(encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                self.assertEqual(float(row["oil_abs_stb"]), 0)
                self.assertEqual(float(row["fwct_mae"]), 0)
                self.assertEqual(float(row["pressure_mae_psi"]), 0)


if __name__ == "__main__":
    unittest.main()
