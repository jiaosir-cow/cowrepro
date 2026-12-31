"""Mathematical and functional invariant tests for cowrepro.

Run with either pytest or standard-library unittest:
    pytest -q tests/test_cowrepro.py
    python -m unittest -v tests/test_cowrepro.py
"""
import importlib.util
import unittest
import numpy as np
from cowrepro import STATES, CowRepro, crop_resample, features32, train_transition, transition_features

HAS_TORCH = importlib.util.find_spec("torch") is not None


class TestCowRepro(unittest.TestCase):
    def test_states_and_features32_contract(self):
        self.assertEqual(STATES, ("STANDING", "LYING", "WALKING", "FEEDING"))
        X = np.random.default_rng(0).standard_normal((12, 3, 256)).astype(np.float32)
        F = features32(X)
        self.assertEqual(F.shape, (12, 32))
        self.assertEqual(F.dtype, np.float64)
        self.assertTrue(np.isfinite(F).all())

    def test_transition_features_linear_ramp(self):
        t = np.linspace(-1.0, 1.0, 100, dtype=np.float64)
        X = np.stack([2.5 * t, -1.5 * t, np.ones_like(t)], axis=0)[None, :, :]
        F = transition_features(X)
        self.assertEqual(F.shape, (1, 18))
        self.assertTrue(np.allclose(F[0, -3:], [2.5, -1.5, 0.0], atol=1e-12))

    def test_crop_resample_shapes(self):
        X = np.random.default_rng(1).standard_normal((4, 3, 256))
        for samples, rate, expected_len in ((256, 50, 256), (200, 25, 100), (150, 10, 30), (50, 5, 5)):
            Y = crop_resample(X, samples=samples, rate_hz=rate)
            self.assertEqual(Y.shape, (4, 3, expected_len))
            self.assertTrue(np.isfinite(Y).all())

    def test_cowrepro_rf_and_loco_transition(self):
        rng = np.random.default_rng(42)
        X = rng.standard_normal((40, 3, 256)).astype(np.float32)
        y = np.tile(np.arange(4), 10)
        X[:, 2, :] += y[:, None] * 0.9
        clf = CowRepro("rf", seed=701).fit(X, y)
        probs = clf.predict_proba(X[:8])
        self.assertEqual(probs.shape, (8, 4))
        self.assertTrue(np.allclose(probs.sum(axis=1), 1.0))
        self.assertEqual(clf.predict(X[:8]).shape, (8,))

        yb = np.tile([0, 1], 20).astype(np.int64)
        Xt = rng.standard_normal((40, 3, 100)).astype(np.float32)
        Xt[:, 0, :] += (2 * yb[:, None] - 1) * np.linspace(-1.0, 1.0, 100)
        cows = np.repeat(["A", "B", "C", "D"], 10)
        res = train_transition(Xt, yb, cows, model_kind="logreg", seed=0)
        self.assertEqual(res["cows_evaluated"], 4)
        self.assertGreater(res["macro_f1"], 0.9)

    @unittest.skipUnless(HAS_TORCH, "PyTorch optional extra not installed")
    def test_dct_zerosum_and_hierarchical_ccnn(self):
        import torch
        from cowrepro import (HierarchicalCCNN, Kernel8CCNN, ZeroSumConv1d,
                              dct_basis, load_collar_encoder, masked_losses)

        B = dct_basis(4, 8)
        self.assertEqual(tuple(B.shape), (4, 8))
        self.assertTrue(torch.allclose(B @ B.T, torch.eye(4), atol=1e-6))

        conv = ZeroSumConv1d(in_channels=3)
        self.assertTrue(torch.allclose(conv.weight.sum(dim=(1, 2)), torch.zeros(4), atol=1e-6))

        net = HierarchicalCCNN()
        self.assertEqual(sum(p.numel() for p in net.parameters()), 828)
        x = torch.randn(16, 3, 256)
        out = net(x)
        probs = net.compose_probabilities(out)["state"]
        self.assertEqual(tuple(probs.shape), (16, 4))
        self.assertTrue(torch.all((probs >= 0.0) & (probs <= 1.0)))
        self.assertTrue(torch.allclose(probs.sum(dim=1), torch.ones(16), atol=1e-5))

        walk_only = torch.full((16,), 2, dtype=torch.long)
        losses = masked_losses(out, walk_only)
        self.assertEqual(float(losses["posture"]), 0.0)
        self.assertEqual(float(losses["feeding"]), 0.0)
        self.assertGreater(float(losses["total"]), 0.0)

        collar = Kernel8CCNN(in_channels=3, n_classes=2)
        load_collar_encoder(net, collar.state_dict())
        self.assertTrue(torch.equal(net.ccnn_linear.weight, collar.ccnn_linear.weight))
        self.assertTrue(torch.equal(net.walking_head[2].weight, collar.classifier[2].weight))


if __name__ == "__main__":
    unittest.main()
