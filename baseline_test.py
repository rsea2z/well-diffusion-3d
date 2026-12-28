"""Run with python -B baseline_test.py (CPU only)."""

import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "RAYON_NUM_THREADS",
):
    os.environ[name] = "1"

import gstools as gs  # noqa: E402
import numpy as np  # noqa: E402

from baseline_sgs import _predecessors, _weights  # noqa: E402
from baselines import run_case  # noqa: E402
from variogram import fit_variogram_model  # noqa: E402


class BaselinesTest(unittest.TestCase):
    def test_variogram_fit_and_fallback(self):
        rng = np.random.default_rng(11)
        pos = [rng.uniform(0.0, 31.0, size=128) for _ in range(3)]
        srf = gs.SRF(gs.Exponential(dim=3, var=1.0, len_scale=6.0), seed=11)
        vals = srf(pos)
        model = fit_variogram_model(pos, vals)
        self.assertIsInstance(model, gs.Exponential)
        self.assertEqual(model.dim, 3)
        self.assertGreaterEqual(model.len_scale, 1.0)

        with patch("variogram.gs.vario_estimate", side_effect=RuntimeError("boom")):
            fallback = fit_variogram_model(pos, vals)
            max_range = max(p.max() - p.min() for p in pos)
            self.assertIsInstance(fallback, gs.Exponential)
            self.assertAlmostEqual(fallback.len_scale, max_range / 4.0)
            self.assertAlmostEqual(fallback.var, float(np.var(vals)))
            self.assertAlmostEqual(fallback.nugget, float(np.var(vals)) * 0.05)

            zero_span = fit_variogram_model(
                [np.zeros(4), np.zeros(4), np.zeros(4)],
                np.array([1.0, 2.0, 3.0, 4.0]),
            )
            self.assertAlmostEqual(zero_span.len_scale, 2.5)

    def test_sgs_neighborhood_and_kriging(self):
        rng = np.random.default_rng(7)
        pts = rng.uniform(0.0, 31.0, size=(170, 3))
        idx = _predecessors(pts, 128, 170)
        for i, near in enumerate(idx, 128):
            distances = np.linalg.norm(pts[:i] - pts[i], axis=1)
            np.testing.assert_array_equal(
                np.sort(near), np.sort(np.argsort(distances)[:12])
            )
        model = gs.Exponential(dim=3, var=0.9, len_scale=5.0, nugget=0.15)
        weights, std = _weights(pts[idx], pts[128:], model)
        np.testing.assert_allclose(weights.sum(1), 1.0)
        obs = rng.standard_normal(len(pts))
        for j in (0, 16, 41):
            near = idx[j]
            ok = gs.krige.Ordinary(model, list(pts[near].T), obs[near], exact=True)
            mean, var = ok([a[None] for a in pts[128 + j]])
            np.testing.assert_allclose(weights[j] @ obs[near], mean[0], atol=1.0e-10)
            np.testing.assert_allclose(std[j] ** 2, var[0], atol=1.0e-10)

    def test_fixed_wells_restart_seed_and_no_offwell_leakage(self):
        methods = ["ok", "crf", "sgs"]
        wells = np.array([[3, 2], [21, 28], [4, 21], [25, 2]])
        mask = np.zeros((32,) * 3, bool)
        mask[:, wells[:, 1], wells[:, 0]] = True
        rng = np.random.default_rng(991)
        gt = rng.uniform(size=(1, 2, 32, 32, 32)).astype("f")
        gt[:, 0] *= 0.45
        gt[:, 1] *= 8.0
        old = {}
        for repeat in (False, True):
            with tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                for m in ["gt", *methods]:
                    (root / m).mkdir()
                path = root / "gt" / "fixture.npz"
                if repeat:
                    gt[:, :, ~mask] = np.nan
                np.savez(path, field=gt, wells=wells)
                run_case(path, methods, 2, 13)
                for m in methods:
                    with np.load(root / m / path.name) as result:
                        data = result["field"]
                        np.testing.assert_array_equal(result["wells"], wells)
                        meta = json.loads(result["metadata"].item())
                        self.assertLess(np.max(meta["raw_well_max"]), 1.0e-3)
                        self.assertTrue(np.all(data[:, :, mask] == gt[:, :, mask]))
                        self.assertTrue(np.isfinite(data).all())
                        if m != "ok":
                            self.assertGreater(
                                data[:, :, ~mask].std(axis=0).mean(), 0.0
                            )
                        if repeat:
                            np.testing.assert_array_equal(data, old[m])
                        old[m] = data
                stats = run_case(path, methods, 2, 13)
                self.assertTrue(all(stats[m] == "verified" for m in methods))
                with self.assertRaisesRegex(ValueError, "settings or wells changed"):
                    run_case(path, methods, 2, 14)


if __name__ == "__main__":
    gs.config.NUM_THREADS = 1
    unittest.main(verbosity=2)
