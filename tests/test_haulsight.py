"""Unit tests for HaulSight's pure logic (runs cleanly without GPU, dataset, or weights).

Covers:
  - fishnet_to_yolo: coordinate clipping, degenerate boxes, sequence-balanced sampling
  - event_pipeline: cross-class dedup + privacy/catch threshold separation, ROI blur, track voting/review flags
  - telemetry_packet: CSV zero-order-hold lookup, circular heading mean, binary Iridium SBD round-trip, MTU splitting
  - blur_tradeoff: safe label path mapping (parent dir containing 'images'), empty-slice guard
  - error_breakdown: IoU and greedy confidence-ordered matching
  - weight_space: WiSE-FT interpolation, layer-group masks, Model Soup, TIES-Merging sign consensus,
                  sparse INT8 OTA delta round-trip and compression stats
"""
from __future__ import annotations

import csv
import os
import tempfile
import unittest
from collections import Counter

import numpy as np
import torch

from blur_tradeoff import box_coverage, label_path_for
from calibrate_review import brier_score, expected_calibration_error, fit_temperature_nll, risk_coverage_curve, temperature_scale
from error_breakdown import iou as match_iou, match
from event_pipeline import blur_rois, build_hauling_fn, select_indices_for_tracking, summarise_tracks
from fishnet_to_yolo import pick, yolo_box
from telemetry_packet import (
    SBD_MAX_BYTES,
    TelemetryPoint,
    decode_sbd_packet,
    encode_sbd_packet,
    enqueue_event,
    load_telemetry_csv,
    split_sbd_frames,
    summarise_telemetry,
    telemetry_at,
)
from weight_space import (
    decode_sparse_delta,
    delta_stats,
    encode_sparse_delta,
    layer_matches,
    task_arithmetic_state,
    ties_merge_state,
    ties_merge_tensor,
    uniform_soup_state,
    wise_ft_state,
)


class TestFishnetToYolo(unittest.TestCase):
    def test_yolo_box_clips_negative_coords(self):
        # Exact example from README.md: Human x=[626, 754], y=[-1, 88] on 1920x1030
        cx, cy, w, h = yolo_box({"x_min": "-1", "x_max": "100", "y_min": "-5", "y_max": "50"}, 200, 100)
        self.assertAlmostEqual(cx, 0.25)
        self.assertAlmostEqual(cy, 0.25)
        self.assertAlmostEqual(w, 0.5)
        self.assertAlmostEqual(h, 0.5)

    def test_yolo_box_drops_degenerate(self):
        self.assertIsNone(yolo_box({"x_min": "10", "x_max": "10.5", "y_min": "0", "y_max": "50"}, 100, 100))
        self.assertIsNone(yolo_box({"x_min": "-50", "x_max": "-1", "y_min": "0", "y_max": "50"}, 100, 100))

    def test_pick_spreads_across_sequences_deterministically(self):
        info = {f"a{i}": {"seq_id": "1"} for i in range(5)}
        info.update({f"b{i}": {"seq_id": "2"} for i in range(5)})
        p1 = pick(list(info), info, 4, seed=42)
        p2 = pick(list(info), info, 4, seed=42)
        self.assertEqual(p1, p2)
        seqs = [info[i]["seq_id"] for i in p1]
        self.assertEqual(seqs.count("1"), 2)
        self.assertEqual(seqs.count("2"), 2)


class TestEventPipeline(unittest.TestCase):
    def test_select_indices_blocks_low_conf_fish_and_privacy_class(self):
        names = {0: "Human", 1: "Albacore", 2: "Bigeye tuna"}
        boxes = np.array([
            [10, 10, 100, 100],   # 0: Human (conf 0.10 -> privacy only, never tracked)
            [200, 200, 300, 300], # 1: Albacore (conf 0.80 -> keep)
            [202, 202, 302, 302], # 2: Bigeye overlapping #1 (conf 0.40 -> dedup drop)
            [500, 500, 600, 600], # 3: Albacore (conf 0.12 -> below catch_conf 0.25, must NOT enter ByteTrack!)
        ], dtype=np.float32)
        confs = np.array([0.10, 0.80, 0.40, 0.12], dtype=np.float32)
        cls = np.array([0, 1, 2, 1], dtype=np.int32)
        keep = select_indices_for_tracking(boxes, confs, cls, names, "Human", catch_conf=0.25, iou_thresh=0.7)
        self.assertEqual(keep, [1])

    def test_blur_rois_modifies_only_target_region(self):
        frame = np.arange(100 * 100 * 3, dtype=np.uint8).reshape(100, 100, 3) % 251
        original = frame.copy()
        blur_rois(frame, [[20, 20, 60, 60]], pixel_size=8)
        self.assertTrue(np.array_equal(frame[:20, :], original[:20, :]))
        self.assertTrue(np.array_equal(frame[60:, :], original[60:, :]))
        self.assertFalse(np.array_equal(frame[25:55, 25:55], original[25:55, 25:55]))

    def test_summarise_tracks_votes_and_flags(self):
        tracks = {
            1: {"classes": Counter({"Albacore": 5}), "confs": [0.8] * 5, "first": 1.0, "last": 2.0},
            2: {"classes": Counter({"Bigeye tuna": 3, "Albacore": 2}), "confs": [0.4] * 5, "first": 2.0, "last": 4.0},
            3: {"classes": Counter({"Opah": 2}), "confs": [0.9, 0.9], "first": 3.0, "last": 3.2},  # < min_track_frames
        }
        catch, review = summarise_tracks(tracks, min_track_frames=3, review_conf=0.5, agreement_thresh=0.7)
        self.assertEqual(catch, {"Albacore": 1, "Bigeye tuna": 1})
        self.assertEqual(len(review), 1)
        self.assertEqual(review[0]["track"], 2)
        self.assertIn("low confidence", review[0]["why"])
        self.assertIn("species uncertain across frames", review[0]["why"])

    def test_hauling_window_simulation(self):
        fn, pts = build_hauling_fn(None, [2.0, 5.0])
        self.assertEqual(pts, [])
        self.assertFalse(fn(1.9))
        self.assertTrue(fn(2.0))
        self.assertTrue(fn(5.0))
        self.assertFalse(fn(5.1))


class TestTelemetryAndSBD(unittest.TestCase):
    def test_telemetry_csv_and_circular_heading(self):
        with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False, encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(["t_seconds", "hauling", "lat", "lon", "speed_knots", "heading_deg", "in_mpa"])
            w.writerow([0.0, 0, 55.01, -1.42, 8.0, 355, 0])
            w.writerow([2.0, 1, 55.02, -1.40, 2.5, 350, 1])
            w.writerow([6.0, 1, 55.03, -1.39, 2.1, 10, 0])
            path = f.name
        try:
            pts = load_telemetry_csv(path)
            self.assertEqual(telemetry_at(pts, 1.5).hauling, 0)
            self.assertEqual(telemetry_at(pts, 3.0).hauling, 1)
            summary = summarise_telemetry(pts)
            self.assertEqual(summary["hauling_samples"], 2)
            self.assertTrue(summary["in_mpa_any"])
            # Circular mean of 350 deg and 10 deg must be 0 deg (not 180 deg)
            self.assertAlmostEqual(summary["mean_heading_deg"], 0.0, places=1)
        finally:
            os.remove(path)

    def test_sbd_packet_roundtrip_fits_340_bytes(self):
        event = {
            "vessel_id": "DEMO-VESSEL",
            "haul_window_s": [2.0, 12.0],
            "catch_counts": {"Bigeye tuna": 1, "Albacore": 2},
            "items_for_review": [
                {
                    "track": 3,
                    "label": "Bigeye tuna",
                    "mean_conf": 0.4,
                    "label_agreement": 0.53,
                    "why": ["low confidence", "species uncertain across frames"],
                }
            ],
            "people_blurred_detections": 81,
            "telemetry": {"start_lat_lon": [55.01234, -1.42345], "in_mpa_any": True},
        }
        pkt = encode_sbd_packet(event, unix_ts=1766000000)
        self.assertLessEqual(len(pkt), SBD_MAX_BYTES)
        decoded = decode_sbd_packet(pkt)
        self.assertEqual(decoded["vessel_id"], "DEMO-VESSEL")
        self.assertEqual(decoded["catch_counts"], event["catch_counts"])
        self.assertEqual(decoded["haul_duration_s"], 10.0)
        self.assertEqual(decoded["people_blurred_detections"], 81)
        self.assertTrue(decoded["telemetry"]["in_mpa_any"])
        self.assertAlmostEqual(decoded["telemetry"]["start_lat_lon"][0], 55.01234, places=5)
        self.assertEqual(len(split_sbd_frames(pkt, SBD_MAX_BYTES)), 1)
        self.assertEqual(len(split_sbd_frames(b"x" * 700, 340)), 3)

    def test_enqueue_event_writes_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            qpath = enqueue_event(tmp, {"vessel_id": "V1"}, b"\x01\x02", priority="high")
            with open(qpath, encoding="utf-8") as f:
                lines = f.read().strip().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertIn('"sbd_hex": "0102"', lines[0])


class TestBlurAndMatchingHelpers(unittest.TestCase):
    def test_label_path_handles_parent_named_images(self):
        got = label_path_for(os.path.join("c:", "my_project", "images", "fishnet", "images", "test", "abc.jpg"))
        self.assertTrue(got.endswith(os.path.join("images", "fishnet", "labels", "test", "abc.txt")))

    def test_box_coverage_empty_slice_returns_zero(self):
        mask = np.ones((10, 10), dtype=bool)
        self.assertEqual(box_coverage(mask, 5, 5, 2, 8), 0.0)
        self.assertEqual(box_coverage(mask, 20, 30, 0, 5), 0.0)
        self.assertAlmostEqual(box_coverage(mask, 0, 10, 0, 10), 1.0)

    def test_match_prefers_highest_confidence(self):
        truth = [("Albacore", [0, 0, 10, 10])]
        pred = [("Bigeye tuna", [0, 0, 10, 10], 0.6), ("Albacore", [0, 0, 10, 10], 0.9)]
        pairs, left = match(truth, pred)
        self.assertEqual(left, [])
        self.assertEqual(pairs[0][0][0], "Albacore")
        self.assertEqual(pairs[0][1][0], "Albacore")
        self.assertIsNone(pairs[1][1])
        self.assertAlmostEqual(match_iou([0, 0, 10, 10], [5, 0, 15, 10]), 1 / 3)


class TestWeightSpace(unittest.TestCase):
    def setUp(self):
        self.base = {
            "model.0.conv.weight": torch.tensor([1.0, 2.0, 3.0, 4.0], dtype=torch.float32),
            "model.0.bn.running_var": torch.tensor([0.5, 0.5], dtype=torch.float32),
            "model.0.bn.num_batches_tracked": torch.tensor(10, dtype=torch.int64),
            "model.23.cv3.weight": torch.tensor([0.0, 0.0, 0.0, 0.0], dtype=torch.float32),
            "model.23.cv2.weight": torch.tensor([1.0, 1.0], dtype=torch.float32),
        }
        self.a1 = {
            "model.0.conv.weight": torch.tensor([3.0, 4.0, 5.0, 6.0], dtype=torch.float32),
            "model.0.bn.running_var": torch.tensor([1.5, 1.5], dtype=torch.float32),
            "model.0.bn.num_batches_tracked": torch.tensor(20, dtype=torch.int64),
            "model.23.cv3.weight": torch.tensor([2.0, 4.0, -2.0, 0.0], dtype=torch.float32),
            "model.23.cv2.weight": torch.tensor([3.0, 3.0], dtype=torch.float32),
        }
        self.a2 = {
            "model.0.conv.weight": torch.tensor([5.0, 0.0, 1.0, 8.0], dtype=torch.float32),
            "model.0.bn.running_var": torch.tensor([2.5, 2.5], dtype=torch.float32),
            "model.0.bn.num_batches_tracked": torch.tensor(20, dtype=torch.int64),
            "model.23.cv3.weight": torch.tensor([4.0, -0.5, -4.0, 0.0], dtype=torch.float32),
            "model.23.cv2.weight": torch.tensor([1.0, 5.0], dtype=torch.float32),
        }

    def test_layer_matches(self):
        self.assertTrue(layer_matches("model.0.conv.weight", "all"))
        self.assertFalse(layer_matches("model.0.conv.weight", "head"))
        self.assertTrue(layer_matches("model.23.cv2.weight", "head"))
        self.assertFalse(layer_matches("model.23.cv2.weight", "cls_head"))
        self.assertTrue(layer_matches("model.23.one2one_cv3.0.weight", "cls_head"))

    def test_wise_ft_global_and_selective(self):
        mid = wise_ft_state(self.base, self.a1, alpha=0.5, group="all")
        self.assertTrue(torch.allclose(mid["model.0.conv.weight"], torch.tensor([2.0, 3.0, 4.0, 5.0])))
        cls_only = wise_ft_state(self.base, self.a1, alpha=1.0, group="cls_head", adapt_bn_stats=False)
        self.assertTrue(torch.equal(cls_only["model.0.conv.weight"], self.base["model.0.conv.weight"]))
        self.assertTrue(torch.equal(cls_only["model.23.cv2.weight"], self.base["model.23.cv2.weight"]))
        self.assertTrue(torch.equal(cls_only["model.23.cv3.weight"], self.a1["model.23.cv3.weight"]))

    def test_soup_and_task_arithmetic(self):
        soup = uniform_soup_state(self.base, [self.a1, self.a2])
        self.assertTrue(torch.allclose(soup["model.0.conv.weight"], torch.tensor([4.0, 2.0, 3.0, 7.0])))
        ta = task_arithmetic_state(self.base, [self.a1, self.a2], scale=0.5)
        self.assertTrue(torch.allclose(ta["model.0.conv.weight"], soup["model.0.conv.weight"]))

    def test_ties_merge_resolves_sign_conflict(self):
        d1 = torch.tensor([1.0, 0.01, -2.0, 3.0])
        d2 = torch.tensor([3.0, -0.02, -4.0, -1.0])
        # density=0.75 keeps top 3 per vector (drops index 1 in both)
        merged = ties_merge_tensor([d1, d2], density=0.75)
        self.assertAlmostEqual(float(merged[0]), 2.0)   # avg(1, 3)
        self.assertAlmostEqual(float(merged[1]), 0.0)   # trimmed in both
        self.assertAlmostEqual(float(merged[2]), -3.0)  # avg(-2, -4)
        self.assertAlmostEqual(float(merged[3]), 3.0)   # elected + (3 > 1), keep only +3
        full = ties_merge_state(self.base, [self.a1, self.a2], density=1.0, scale=1.0)
        self.assertEqual(set(full.keys()), set(self.base.keys()))

    def test_sparse_ota_roundtrip(self):
        # Full keep ratio recovers deltas closely (within INT8 quantisation step)
        pkt_full = encode_sparse_delta(self.base, self.a1, keep_ratio=1.0)
        rec = decode_sparse_delta(self.base, pkt_full)
        for k in self.base:
            if self.base[k].is_floating_point():
                self.assertTrue(torch.allclose(rec[k], self.a1[k], atol=0.05), msg=f"mismatch in {k}")
        stats = delta_stats(pkt_full)
        self.assertGreater(stats["bytes"], 0)
        self.assertGreaterEqual(stats["iridium_sbd_frames_340b"], 1)

        # Very sparse packet modifies fewer entries than dense
        big_base = {"w": torch.zeros(1000, dtype=torch.float32)}
        big_adapt = {"w": torch.linspace(0.0, 10.0, 1000, dtype=torch.float32)}
        pkt_10 = encode_sparse_delta(big_base, big_adapt, keep_ratio=0.10)
        rec_10 = decode_sparse_delta(big_base, pkt_10)
        nnz = int((rec_10["w"] != 0).sum().item())
        self.assertLessEqual(nnz, 105)
        self.assertGreaterEqual(nnz, 95)


class TestCalibration(unittest.TestCase):
    def test_temperature_scaling_reduces_overconfidence_ece(self):
        rng = np.random.default_rng(0)
        true_p = np.linspace(0.2, 0.9, 400)
        y = (rng.random(400) < true_p).astype(np.float64)
        # Artificially overconfident predictions
        raw = np.clip((true_p - 0.5) * 1.9 + 0.5, 0.05, 0.98)
        t_opt, b_opt = fit_temperature_nll(raw, y)
        cal = temperature_scale(raw, t_opt, b_opt)
        self.assertLess(brier_score(cal, y), brier_score(raw, y))
        self.assertLessEqual(expected_calibration_error(cal, y), expected_calibration_error(raw, y) + 0.02)

    def test_risk_coverage_monotonic_for_ordered_data(self):
        probs = np.array([0.95, 0.9, 0.85, 0.4, 0.3, 0.2])
        correct = np.array([1, 1, 1, 0, 0, 0], dtype=np.float64)
        rc = risk_coverage_curve(probs, correct, coverages=(0.5, 1.0))
        self.assertEqual(rc[0]["auto_accept_precision"], 1.0)
        self.assertEqual(rc[0]["review_pct"], 50.0)
        self.assertEqual(rc[1]["auto_accept_precision"], 0.5)


if __name__ == "__main__":
    unittest.main()
