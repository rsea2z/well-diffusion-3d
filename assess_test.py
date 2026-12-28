"""Synthetic CPU checks. Run with python assess_test.py from this directory."""

from contextlib import redirect_stderr
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.stats import wasserstein_distance

import assess


class MetricTests(unittest.TestCase):
    def test_connectivity(self):
        a = np.zeros((4, 4, 4))
        self.assertEqual(assess.connectivity(a, 0.0, 6), 0)
        a[0, 0, 0] = a[1, 1, 1] = 1
        self.assertEqual(assess.connectivity(a, 0.0, 6), 0.5)
        self.assertEqual(assess.connectivity(a, 0.0, 26), 1)

    def test_spectra_and_semivariance(self):
        voxels = np.indices((32, 32, 32))
        wave = np.sin(voxels[0] * 2 * np.pi * 10 / 32) + 5
        psd = assess.radial_psd(wave)
        self.assertAlmostEqual(assess.hf_fraction(psd), 1)
        self.assertAlmostEqual(
            (psd * assess.SHELL_COUNT).sum() / wave.size**2, np.mean(wave**2)
        )
        self.assertEqual(assess.hf_fraction(assess.radial_psd(np.ones_like(wave))), 0)
        # The first lag contains axial neighbor pairs only. With a horizontal
        # unit ramp, half the pairs differ by one, the rest by zero.
        self.assertAlmostEqual(assess.semivariogram(voxels[2, 0])[0], 0.25)

    def test_ensemble(self):
        rng = np.random.default_rng(808)
        a = rng.normal(size=(7, 50))
        gt = rng.normal(size=50)
        report = assess.uncertainty(a, gt)
        diffs = np.abs(a[:, None] - a[None])
        self.assertAlmostEqual(
            report["crps"], np.abs(a - gt).mean() - 0.5 * diffs.mean()
        )
        self.assertAlmostEqual(
            report["crps_fair"],
            np.abs(a - gt).mean() - 0.5 * diffs[~np.eye(len(a), dtype=bool)].mean(),
        )
        self.assertAlmostEqual(
            assess.uncertainty(a[:1], gt)["crps"], np.abs(a[0] - gt).mean()
        )
        self.assertNotIn("coverage90", assess.uncertainty(a[:1], gt))


class RecordingTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.out = self.root / "report"
        self.args = [
            "--fields",
            str(self.root),
            "--out",
            str(self.out),
            "--methods",
            "ok",
            "crf",
            "--max-well-abs",
            "1e-6",
        ]
        self.wells = np.array([[3, 6], [15, 2], [27, 14], [6, 24]])
        for method in ("gt", "ok", "crf"):
            (self.root / method).mkdir()
        self.sample("a", 0, "tarbert")

    def sample(self, ident, z, zone, missing=False):
        rng = np.random.default_rng(10 + z)
        gt = rng.uniform(size=(1, 2, 32, 32, 32)).astype("f")
        np.savez(
            self.root / "gt" / ident,
            field=gt,
            wells=self.wells,
            zone=zone,
            origin=[z, 188, 0],
        )
        np.savez(self.root / "ok" / ident, field=gt, wells=self.wells)
        if missing:
            return
        pred = gt + np.linspace(-0.2, 0.2, 5, dtype="f")[:, None, None, None, None]
        for x, y in self.wells:
            pred[:, :, :, y, x] = gt[:, :, :, y, x]
        np.savez(self.root / "crf" / ident, field=pred, wells=self.wells)

    def test_full_rerun(self):
        self.sample("b", 10, "mixed")
        self.sample("c", 50, "ness")
        assess.main(self.args)
        first = (self.out / "summary.json").read_bytes()
        report = json.loads(first)
        self.assertEqual(report["zones"]["all"]["n_cases"], 3)
        self.assertEqual(report["zones"]["ness"]["n_cases"], 1)
        self.assertAlmostEqual(
            report["zones"]["all"]["methods"]["crf"]["coverage90_off_perm"]["mean"], 1
        )
        with (self.out / "realizations.csv").open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 18)
        row = next(r for r in rows if r["method"] == "crf")
        with (
            np.load(self.root / "gt/a.npz") as truth,
            np.load(self.root / "crf/a.npz") as gen,
        ):
            self.assertAlmostEqual(
                float(row["wasserstein_poro"]),
                wasserstein_distance(
                    truth["field"][0, 0].ravel(), gen["field"][0, 0].ravel()
                ),
            )
        self.assertAlmostEqual(float(row["mae_wells_poro"]), 0)
        self.assertAlmostEqual(float(row["mae_off_poro"]), 0.2)
        with np.load(self.out / "case_curves.npz") as data:
            self.assertEqual(data["psd"].shape[:3], (3, 3, 2))
            self.assertEqual(data["semivariogram"].shape, (3, 3, 2, 15))
            np.testing.assert_array_equal(data["psd"][:, 0], data["psd"][:, 1])
        # A corrupted pre-existing summary cannot influence the next run.
        (self.out / "summary.json").write_text("invalid", encoding="utf-8")
        assess.main(self.args + ["--workers", "2"])
        self.assertEqual(first, (self.out / "summary.json").read_bytes())

    def test_partial_requires_opt_in(self):
        self.sample("b", 10, "mixed", missing=True)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            assess.main(self.args)
        assess.main(self.args + ["--allow-partial"])
        report = json.loads((self.out / "summary.json").read_bytes())
        self.assertTrue(report["protocol"]["exploratory"])
        self.assertEqual(report["protocol"]["excluded_files"]["gt"], ["b.npz"])
        self.assertEqual(report["zones"]["all"]["n_cases"], 1)

    def test_mismatched_wells_and_invalid_values(self):
        field = np.zeros((2, 2, 32, 32, 32), dtype="f")
        np.savez(self.root / "crf/a.npz", field=field, wells=self.wells + 1)
        with self.assertRaisesRegex(ValueError, "conditioning wells"):
            assess.main(self.args)
        np.savez(self.root / "crf/a.npz", field=field, wells=self.wells)
        with self.assertRaisesRegex(ValueError, "well error"):
            assess.main(self.args)
        field[0, 0, 0, 0, 0] = np.nan
        np.savez(self.root / "crf/a.npz", field=field, wells=self.wells)
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            assess.main(self.args)


if __name__ == "__main__":
    unittest.main()
