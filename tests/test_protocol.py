"""CPU-only checks. No training data, checkpoints or upstream checkout required."""

import unittest

import numpy as np
import torch

from coresal.update import SCALES, avg, joint_update, evidence, protect_peaks
from evaluate import THRESHOLDS, structure_measure, threshold_curves
from predict import png8, seed_for_image
from reproduce import records, checkpoint_for


class CorrectionTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.p = torch.rand(2, 1, 64, 64)
        self.r = 2 * torch.rand_like(self.p) - 1
        self.weights = torch.softmax(torch.randn(2, 3, 2, 2), dim=1)
        self.keep = torch.zeros_like(self.p, dtype=torch.bool)

    def gates(self, lo, hi, mass, move):
        return {
            s: tuple(torch.full_like(avg(self.p, s), v) for v in (lo, hi, mass, move))
            for s in SCALES
        }

    def run_update(self, gates):
        return joint_update(self.p, self.r, gates, self.weights, self.keep)

    def test_deactivated_gates(self):
        result, _ = self.run_update(self.gates(0.2, 0.4, 0, 0))
        self.assertTrue(torch.equal(result, self.p))

    def test_redistribution_preserves_mass_in_each_parent(self):
        result, account = self.run_update(self.gates(0.0, 1.0, 1, 1))
        self.assertGreater(float((result - self.p).abs().max()), 0)
        torch.testing.assert_close(
            avg(result - self.p, 32), torch.zeros_like(avg(self.p, 32)), atol=2e-7, rtol=0
        )
        for s, (_, _, _, _, _, change) in account.items():
            self.assertLess(float(avg(change, s).abs().max()), 2e-7)

    def test_mass_bound_and_gradient(self):
        self.p.requires_grad_()
        output, log = self.run_update(self.gates(0.7, 0.9, 1, 0.7))
        self.assertTrue(bool(torch.all((output >= 0) & (output <= 1))))
        for s, (mass, _, _, _, _, change) in log.items():
            torch.testing.assert_close(avg(change, s), mass, atol=2e-6, rtol=0)
        output.mean().backward()
        self.assertTrue(bool(torch.isfinite(self.p.grad).all()))

    def test_zero_capacity_is_finite(self):
        self.r.zero_()
        out, _ = self.run_update(self.gates(1.0, 1.0, 1.0, 1.0))
        self.assertTrue(torch.equal(out, self.p))

    def test_sign_reversal_vetoes_mass(self):
        regions = {4: tuple(torch.full_like(avg(self.p, 4), z) for z in (2.0, 0.4, 0.6))}
        _, ok, _ = evidence(
            torch.full_like(self.p, 0.8),
            self.r,
            regions,
            (torch.full_like(self.p, 0.2), self.r),
            4,
        )
        self.assertFalse(bool(ok.any()))

    def test_protected_peaks_do_not_decrease(self):
        regions = {s: (torch.full_like(avg(self.p, s), 4.0), None, None) for s in SCALES}
        self.keep = protect_peaks(self.p, regions)
        self.assertTrue(bool(self.keep.any()))
        self.r.fill_(-1.0)
        pred, _ = self.run_update(self.gates(0.1, 0.1, 1.0, 1.0))
        self.assertTrue(torch.equal(pred[self.keep], self.p[self.keep]))


class ScoringTests(unittest.TestCase):
    def test_export(self):
        np.testing.assert_array_equal(png8(np.array([0.0, 0.5, 1.0])), [0, 128, 255])
        np.testing.assert_array_equal(png8(np.ones(4)), np.zeros(4, dtype="uint8"))

    def test_threshold_grid_and_perfect_mask(self):
        self.assertEqual(len(THRESHOLDS), 256)
        gt = np.eye(8, dtype=bool)
        sal = gt.astype(float)
        f, e = threshold_curves(sal, gt, int(gt.sum()))
        self.assertAlmostEqual(float(f.max()), 1.0)
        self.assertGreater(float(e.max()), 0.99)
        self.assertLess(float(f[-1]), 1.0)
        self.assertAlmostEqual(float(structure_measure(sal, gt, int(gt.sum()))[0]), 1.0)

    def test_empty_ground_truth(self):
        self.assertEqual(
            structure_measure(np.zeros((4, 4)), np.zeros((4, 4), dtype=bool), 0)[0], 1.0
        )

    def test_seed_protocol(self):
        a = seed_for_image("EORSSD", "0004", 42)
        self.assertNotEqual(a, seed_for_image("EORSSD", "0004", 43))
        self.assertNotEqual(a, seed_for_image("ORSSD", "0004", 42))
        self.assertEqual(a, seed_for_image("EORSSD", "0004", 42))

    def test_mapping(self):
        all_rows = records("index.csv")
        self.assertEqual(len(all_rows), 61)
        self.assertEqual(sum(int(v["images"]) for v in all_rows), 42995)
        for row in all_rows:
            ckpt = checkpoint_for(row)
            self.assertEqual(ckpt["dataset"], row["source"])
            self.assertEqual(ckpt["train_seed"], row["train_seed"])
            self.assertEqual(
                ckpt["variant"], "C" if row["variant"].startswith("I") else row["variant"]
            )


if __name__ == "__main__":
    unittest.main()
