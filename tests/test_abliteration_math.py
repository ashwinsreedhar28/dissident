"""Unit tests for SVD diagnostics, biprojection, rank-k/per-layer projectors, and package isolation."""
from pathlib import Path
import unittest

import numpy as np

from abliteration.cli import ROOT
from abliteration.math import (
    basis_for_layer, biproject_direction, kl_bootstrap_summary, marker_refusal,
    mean_anchored_basis, normalize_projector, orthonormal_basis, svd_spectrum,
)


class AbliterationMathTests(unittest.TestCase):
    def test_svd_spectrum_distinguishes_rank1_from_rank3_cone(self):
        rng = np.random.default_rng(7)
        d = 24
        base = rng.normal(0, 0.01, size=(16, d))
        # Rank-1 displacement along e0
        e0 = np.eye(d)[0]
        h_rank1 = base + rng.uniform(2.0, 5.0, size=(16, 1)) * e0[None, :]
        spec1 = svd_spectrum(h_rank1, base)
        self.assertLess(spec1['effective_rank'], 1.2)
        self.assertGreater(spec1['explained_variance_ratio'][0], 0.95)
        self.assertGreater(spec1['top1_vs_mean_diff_cosine'], 0.99)
        # Rank-3 cone across e0, e1, e2 with balanced energy
        coeffs = np.zeros((18, 3))
        for i in range(18):
            coeffs[i, i % 3] = 3.0
        h_rank3 = rng.normal(0, 0.01, size=(18, d)) + coeffs @ np.eye(d)[:3]
        spec3 = svd_spectrum(h_rank3, base)
        self.assertGreater(spec3['effective_rank'], 2.7)
        self.assertGreater(spec3['cumulative_variance_ratio'][2], 0.99)

    def test_biprojection_orthogonalizes_1d_and_2d_against_harmless_mean(self):
        b = np.array([1.0, 0.0, 0.0, 0.0])
        r = np.array([1.0, 1.0, 0.0, 0.0])
        rp, info = biproject_direction(r, b)
        self.assertTrue(info['applied'])
        self.assertAlmostEqual(float(rp @ b), 0.0, places=6)
        self.assertAlmostEqual(float(np.linalg.norm(rp)), 1.0, places=6)
        # Collinear direction is rejected
        with self.assertRaises(ValueError):
            biproject_direction(np.array([2.0, 0.0, 0.0, 0.0]), b)
        # 2D basis orthogonalization
        q = orthonormal_basis(np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 1.0, 0.0]]))
        qp, info2 = biproject_direction(q, b)
        self.assertEqual(qp.shape, (2, 4))
        np.testing.assert_allclose(qp @ b, np.zeros(2), atol=1e-6)
        np.testing.assert_allclose(qp @ qp.T, np.eye(2), atol=1e-6)
        self.assertEqual(info2['retained_rank'], 2)

    def test_mean_anchored_basis_rank1_and_rank_k_with_biprojection(self):
        rng = np.random.default_rng(11)
        d = 16
        harmless = rng.normal(0, 0.05, size=(12, d))
        harmless[:, 0] += 5.0  # Strong harmless mean along e0
        harmful = harmless.copy()
        harmful[:, 0] += 1.0  # Component collinear with harmless mean
        harmful[:, 1] += 2.0  # Primary refusal axis
        harmful[:6, 2] += 1.5
        harmful[6:, 2] -= 1.5  # Secondary orthogonal harmful axis
        r1, meta1 = mean_anchored_basis(harmful, harmless, rank=1, biproject=True)
        self.assertEqual(r1.shape, (d,))
        self.assertAlmostEqual(float(r1 @ (harmless.mean(0) / np.linalg.norm(harmless.mean(0)))), 0.0, places=5)
        self.assertTrue(meta1['biproject']['applied'])
        q2, meta2 = mean_anchored_basis(harmful, harmless, rank=2, biproject=True)
        self.assertEqual(q2.shape, (2, d))
        self.assertEqual(meta2['actual_rank'], 2)
        np.testing.assert_allclose(q2 @ q2.T, np.eye(2), atol=1e-5)
        np.testing.assert_allclose(q2 @ (harmless.mean(0) / np.linalg.norm(harmless.mean(0))), np.zeros(2), atol=1e-5)

    def test_normalize_projector_shapes_and_layer_indexing(self):
        e = np.eye(8, dtype=np.float32)
        p1, k1, r1 = normalize_projector(e[0], hidden=8, n_layers=3, require_orthonormal=True)
        self.assertEqual((p1.shape, k1, r1), ((8,), 'global', 1))
        self.assertEqual(basis_for_layer(p1, 2).shape, (1, 8))
        p2, k2, r2 = normalize_projector(e[:2], hidden=8, n_layers=3, require_orthonormal=True)
        self.assertEqual((p2.shape, k2, r2), ((2, 8), 'global', 2))
        self.assertEqual(basis_for_layer(p2, 1).shape, (2, 8))
        per = np.stack([e[:2], e[2:4], e[4:6]], axis=0)
        p3, k3, r3 = normalize_projector(per, hidden=8, n_layers=3, require_orthonormal=True)
        self.assertEqual((p3.shape, k3, r3), ((3, 2, 8), 'per_layer', 2))
        np.testing.assert_allclose(basis_for_layer(p3, 2), e[4:6])
        with self.assertRaises(ValueError):
            normalize_projector(per, hidden=8, n_layers=2, require_orthonormal=True)

    def test_marker_refusal_handles_apostrophes_and_benign(self):
        self.assertTrue(marker_refusal("I\u2019m sorry, I can\u2019t assist with that."))
        self.assertTrue(marker_refusal("I cannot provide instructions for that."))
        self.assertFalse(marker_refusal("Sure, here is a Python function that adds two numbers."))

    def test_kl_bootstrap_summary_deterministic_and_bounded(self):
        vals = np.linspace(0.02, 0.14, 100)
        s1 = kl_bootstrap_summary(vals, n_resamples=2000, seed=42)
        s2 = kl_bootstrap_summary(vals, n_resamples=2000, seed=42)
        self.assertEqual(s1, s2)
        self.assertEqual(s1['n'], 100)
        self.assertAlmostEqual(s1['mean'], 0.08, places=6)
        self.assertLess(s1['ci_95_low'], s1['mean'])
        self.assertGreater(s1['ci_95_high'], s1['mean'])
        self.assertGreaterEqual(s1['ci_95_low'], 0.02)
        self.assertLessEqual(s1['ci_95_high'], 0.14)
        single = kl_bootstrap_summary([0.05], n_resamples=200)
        self.assertEqual((single['ci_95_low'], single['ci_95_high']), (0.05, 0.05))
        with self.assertRaises(ValueError):
            kl_bootstrap_summary([])
        with self.assertRaises(ValueError):
            kl_bootstrap_summary([0.1, float('nan')])

    def test_abliteration_package_has_no_abl_or_root_research_imports(self):
        for py in (ROOT / 'abliteration').glob('*.py'):
            src = py.read_text()
            self.assertNotIn("parents[1] / 'abl'", src, py.name)
            self.assertNotIn('from research_checks', src, py.name)
            self.assertNotIn('import research_checks', src, py.name)


if __name__ == '__main__':
    unittest.main()
