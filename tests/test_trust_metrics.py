"""Unit tests for haulsight.trust.metrics on synthetic data (no GPU, dataset or weights needed)."""
import unittest

import numpy as np

from haulsight.trust.metrics import (ap50_from_matches, apply_temperature, bootstrap_ci, caught_at, ece, fit_temperature,
                                     group_bootstrap, iou_matrix, match_image, reliability, routing_curve)

B = lambda x, y, w=10, h=10: [x, y, x + w, y + h]


class TestIoU(unittest.TestCase):
    def test_identical_disjoint_half(self):
        m = iou_matrix([B(0, 0)], [B(0, 0), B(100, 100), B(5, 0)])
        np.testing.assert_allclose(m[0], [1.0, 0.0, 50 / 150])

    def test_empty(self):
        self.assertEqual(iou_matrix(np.zeros((0, 4)), [B(0, 0)]).shape, (0, 1))


class TestMatching(unittest.TestCase):
    def test_all_buckets(self):
        gt = [B(0, 0), B(100, 0), B(200, 0), B(300, 0)]
        gc = [1, 2, 1, 1]
        det = [B(0, 0),        # tp on gt0
               B(1, 0),        # duplicate of gt0 (already taken)
               B(100, 0),      # wrong species on gt1 (class 1 vs 2)
               B(206, 0),      # localisation on gt2 (IoU 0.25)
               B(500, 500),    # background
               B(306, 0)]      # class_and_loc: class 3 vs gt3 class 1, IoU 0.25
        dc = [1, 1, 1, 1, 1, 3]
        conf = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4]
        out, m, best, st = match_image(det, dc, conf, gt, gc)
        self.assertEqual(out, ["tp", "duplicate", "wrong_species", "localisation", "background", "class_and_loc"])
        self.assertEqual(list(st), ["found", "misclassified", "missed", "missed"])
        self.assertEqual(list(m[:3]), [0, 0, 1])

    def test_higher_confidence_takes_the_box(self):
        out, *_ = match_image([B(0, 0), B(0, 1)], [0, 0], [0.3, 0.9], [B(0, 0)], [0])
        self.assertEqual(out, ["duplicate", "tp"])

    def test_same_class_preferred_over_better_iou_other_class(self):
        gt, gc = [B(0, 0), B(2, 0)], [5, 1]
        out, m, _, st = match_image([B(0, 0)], [1], [0.9], gt, gc)
        self.assertEqual((out, list(m)), (["tp"], [1]))
        self.assertEqual(list(st), ["missed", "found"])

    def test_no_gt_or_no_det(self):
        out, _, _, st = match_image([B(0, 0)], [0], [0.5], np.zeros((0, 4)), [])
        self.assertEqual((out, len(st)), (["background"], 0))
        out, _, _, st = match_image(np.zeros((0, 4)), [], [], [B(0, 0)], [0])
        self.assertEqual((out, list(st)), ([], ["missed"]))


class TestCalibration(unittest.TestCase):
    def test_ece_perfect_and_worst(self):
        self.assertAlmostEqual(ece([0.0, 1.0], [0, 1]), 0.0)
        self.assertAlmostEqual(ece([1.0, 1.0], [0, 0]), 1.0)

    def test_ece_hand_computed(self):
        # bin [0.6, 0.667): conf 0.62 x4, 1 correct -> |0.25-0.62|; bin [0.933,1]: conf 0.95 x4, all correct -> 0.05
        c = [0.62] * 4 + [0.95] * 4; y = [1, 0, 0, 0] + [1] * 4
        self.assertAlmostEqual(ece(c, y, 15), 0.5 * 0.37 + 0.5 * 0.05, places=9)
        rows, _ = reliability(c, y, 15)
        self.assertEqual(sum(r[2] for r in rows), 8)

    def test_temperature_recovers_known_value(self):
        rng = np.random.default_rng(0)
        z = rng.normal(0, 2, 20000); true_p = 1 / (1 + np.exp(-z))
        y = rng.random(len(z)) < true_p
        overconfident = 1 / (1 + np.exp(-2 * z))           # logits doubled -> T should be about 2
        T = fit_temperature(overconfident, y)
        self.assertAlmostEqual(T, 2.0, delta=0.1)
        self.assertLess(ece(apply_temperature(overconfident, T), y), ece(overconfident, y))


class TestRouting(unittest.TestCase):
    def test_perfect_and_random_ordering(self):
        err = np.array([1, 1, 0, 0, 0, 0, 0, 0, 0, 0], bool)
        self.assertEqual(caught_at(err.astype(float), err, 0.2), 1.0)  # errors scored highest
        self.assertEqual(caught_at(np.zeros(10), np.zeros(10, bool) | err, 0.0), 0.0)
        x, y = routing_curve(np.zeros(10), err, seed=1)
        self.assertEqual((x[0], y[0], x[-1], y[-1]), (0, 0, 1, 1))

    def test_ceil_rounding(self):
        err = np.array([0, 1, 0], bool)  # 5% of 3 items -> review 1 item
        self.assertEqual(caught_at(np.array([3., 2., 1.]), err, 0.05), 0.0)
        self.assertEqual(caught_at(np.array([3., 2., 1.]), err, 0.5), 1.0)


class TestAPAndBootstrap(unittest.TestCase):
    def test_ap_perfect_and_zero(self):
        # Same as Ultralytics' compute_ap: a perfect detector scores 0.995 (last trapezoid step drops to 0)
        self.assertAlmostEqual(ap50_from_matches([0.9, 0.8], [1, 1], 2), 0.995, places=6)
        self.assertEqual(ap50_from_matches([0.9], [0], 3), 0.0)
        self.assertTrue(np.isnan(ap50_from_matches([], [], 0)))

    def test_ap_half_recall(self):
        # Ultralytics-style: precision envelope is interpolated linearly from (recall 0.5, 1) to (1, 0) -> 0.75
        self.assertAlmostEqual(ap50_from_matches([0.9], [1], 2), 0.75, places=6)

    def test_weighted_ap_equals_duplicated_detections(self):
        conf = np.array([0.9, 0.8, 0.7, 0.6]); tp = np.array([1, 0, 1, 0], bool); w = np.array([2, 1, 0, 3])
        dup = np.repeat(np.arange(4), w)
        self.assertAlmostEqual(ap50_from_matches(conf, tp, 5, weights=w), ap50_from_matches(conf[dup], tp[dup], 5), places=9)

    def test_bootstrap_deterministic_and_covers_mean(self):
        x = np.random.default_rng(1).normal(5, 1, 400)
        f = lambda idx: x[idx].mean()
        a, b = bootstrap_ci(len(x), f, n_boot=500, seed=0)
        self.assertEqual((a, b), bootstrap_ci(len(x), f, n_boot=500, seed=0))
        self.assertLess(a, x.mean()); self.assertGreater(b, x.mean())
        self.assertLess(b - a, 0.3)

    def test_group_bootstrap_keeps_units_whole_and_is_wider_for_clustered_data(self):
        rng = np.random.default_rng(0)
        cams = np.repeat(np.arange(10), 50)                       # 10 cameras x 50 frames
        x = rng.normal(0, 1, 10)[cams] + rng.normal(0, 0.1, 500)  # strong per-camera effect
        seen = []
        def stat(idx):
            seen.append(np.unique(np.bincount(cams[idx], minlength=10) % 50))
            return {"mean": x[idx].mean()}
        cam_ci = group_bootstrap(cams, stat, n_boot=300, seed=0)["mean"]
        self.assertTrue(all(set(s.tolist()) == {0} for s in seen))  # every drawn camera brings all 50 frames
        img_ci = group_bootstrap(np.arange(500), lambda i: {"mean": x[i].mean()}, n_boot=300, seed=0)["mean"]
        self.assertGreater(cam_ci[1] - cam_ci[0], 3 * (img_ci[1] - img_ci[0]))
        self.assertEqual(cam_ci, group_bootstrap(cams, lambda i: {"mean": x[i].mean()}, n_boot=300, seed=0)["mean"])


if __name__ == "__main__":
    unittest.main()
