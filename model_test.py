"""CPU checks with synthetic fields. No input files or pretrained weights needed."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from model import GaussianDiffusion3D, Unet3D
from protocol import SCALE, coords, interp, stable_seed, wells
from sample import generate, prepare_one, schedule
from train import inputs


class TestConditionalDiffusion(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        cls.origin = (40, 184, 28)
        cls.pts = wells(stable_seed(cls.origin, 1))
        cls.field = (
            np.random.default_rng(7).random((1, 2, 32, 32, 32), dtype=np.float32)
            * SCALE
        )
        # Same four resolutions and objectives as training, with reduced width for CPU tests.
        cls.net = GaussianDiffusion3D(Unet3D(dim=8, channels=2, attn_dim_head=8), 0.05)

    def test_disjoint_slabs(self):
        covered = set()
        for split, n in zip(("train", "val", "test"), (3248, 224, 336)):
            keys = coords(split)
            self.assertEqual(len(keys), n)
            rows = {y + i for _, y, _ in keys for i in range(32)}
            self.assertTrue(covered.isdisjoint(rows))
            covered.update(rows)

    def test_training_and_sampling_guides(self):
        bank = tuple(torch.from_numpy(a[None]) for a in interp(self.pts))
        batch = torch.tensor([0])
        x, c, d = inputs(
            torch.from_numpy(self.field / SCALE * 2 - 1), bank, batch, batch
        )
        self.assertEqual(int((d == 1).sum()), 128)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "case.npz"

            def prepare(field):
                np.savez(path, field=field, origin=self.origin, wells=self.pts)
                return prepare_one(path)

            item = prepare(self.field)
            # Changing every hidden voxel must leave the model inputs unchanged.
            other = prepare(np.where(d.numpy() == 1, self.field, 0))
            for i in range(len(item)):
                np.testing.assert_array_equal(item[i], other[i])
        np.testing.assert_allclose(item[3], c[0].numpy(), atol=2e-6)
        np.testing.assert_array_equal(item[4][0, 0], d[0, 0, 0].numpy())
        loss = self.net.train()(x, c, d)
        loss.backward()
        self.assertTrue(torch.isfinite(loss).item())
        self.assertTrue(
            torch.isfinite(self.net.model.final_conv.weight.grad).all().item()
        )
        draws, count = generate(self.net.eval(), [item], steps=3, reps=2)
        self.assertEqual(count, 3)
        at_wells = draws[0].reshape(2, 2, 32, -1)[:, :, :, item[1]]
        np.testing.assert_array_equal(at_wells, np.stack([item[2]] * 2))
        self.assertFalse(np.array_equal(draws[0, 0], draws[0, 1]))

    def test_spaced_schedule(self):
        steps = list(schedule(self.net.alphas_cumprod.numpy(), 200))
        self.assertEqual(len(steps), 200)
        self.assertEqual([t for t, *_ in steps], list(range(999, 0, -5)))
        self.assertEqual(steps[-1][1], -1)
        np.testing.assert_allclose(steps[-1][2:], (1, 0, 0, 1, 0))
        with self.assertRaises(ValueError):
            list(schedule(self.net.alphas_cumprod.numpy(), 1001))


if __name__ == "__main__":
    unittest.main()
