"""
test_detector_matching.py (Phase C2 & C3 tests)
Unit tests verifying:
1. AAMI 1-to-1 matching rules on synthetic detections (TP, FP, FN, duplicate dets, tolerance edge, boundary zone).
2. PanTompkinsDetector block-size invariance across block sizes [1, 32, 360, 3600] on real MIT-BIH segment.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.data.mitdb_loader import load_record
from src.streaming.config import DetectorConfig, ExperimentConfig, FilterConfig, WindowConfig
from src.streaming.eval_matching import filter_valid_annotations, match_detections_to_gt
from src.streaming.pan_tompkins import PanTompkinsConfig, PanTompkinsDetector
from src.streaming.pipeline import StreamingPipeline


class TestDetectorMatchingAndPanTompkins(unittest.TestCase):
    def test_matching_1to1_synthetic(self):
        gt = np.array([2000, 2300, 2600, 2900], dtype=np.int64)
        # Expected target with offset=+2: [2002, 2302, 2602, 2902]
        # Detections:
        #  - 2003 (err +1 -> TP for 2000)
        #  - 2005 (duplicate near 2000 -> FP!)
        #  - 2300 (err -2 -> TP for 2300)
        #  - missing 2600 (-> FN!)
        #  - 2956 (err +54 -> exactly at 150ms=54 sample tolerance -> TP for 2900)
        #  - 3300 (far from all GT -> FP!)
        det = np.array([2003, 2005, 2300, 2956, 3300], dtype=np.int64)
        res = match_detections_to_gt(gt, det, tolerance_samples=54, expected_offset=2, sig_len=5000)

        self.assertEqual(res.tp, 3)
        self.assertEqual(res.fp, 2)
        self.assertEqual(res.fn, 1)
        np.testing.assert_array_equal(res.matched_gt_idx, [0, 1, 3])
        np.testing.assert_array_equal(res.errors_samples, [1, -2, 54])
        np.testing.assert_array_equal(res.unmatched_gt_idx, [2])

        # Tighter tolerance 18 samples (50 ms): 2956 (+54) becomes FN + FP!
        res50 = match_detections_to_gt(gt, det, tolerance_samples=18, expected_offset=2, sig_len=5000)
        self.assertEqual(res50.tp, 2)
        self.assertEqual(res50.fp, 3)
        self.assertEqual(res50.fn, 2)

    def test_boundary_exclusion(self):
        ann_s = np.array([100, 1334, 1335, 3000, 4280, 4900], dtype=np.int64)
        ann_sym = ["N", "N", "N", "V", "N", "+"]
        pos, syms, cls = filter_valid_annotations(ann_s, ann_sym, sig_len=5000, start_exclude=1335, end_exclude=720)
        # Valid zone is [1335, 4280) -> keeps 1335 and 3000; excludes 100, 1334, 4280, and '+'
        np.testing.assert_array_equal(pos, [1335, 3000])
        self.assertEqual(syms, ["N", "V"])
        np.testing.assert_array_equal(cls, [0, 2])

    def test_pan_tompkins_block_invariance_real_mitdb(self):
        sig, _, _ = load_record(100)
        seg = sig[:15000]  # ~41.7 seconds

        cfg = ExperimentConfig(
            name="pt_invariance",
            filter=FilterConfig(type="causal_sos", lowcut_hz=0.5, highcut_hz=60.0, fs=360.0, order=4),
            detector=DetectorConfig(type="pan_tompkins"),
            window=WindowConfig(before_r=99, after_r=161, settle_samples=1335, max_lookback=512),
        )

        runs = {}
        for bs in (1, 32, 360, 3600):
            det = PanTompkinsDetector(PanTompkinsConfig())
            pipe = StreamingPipeline(cfg, detector=det, classifier=None)
            runs[bs] = pipe.run_record(seg, block_size=bs)

        ref = runs[3600]
        self.assertGreater(len(ref.r_positions), 30)
        for bs in (1, 32, 360, 3600):
            np.testing.assert_array_equal(runs[bs].r_positions, ref.r_positions)
            np.testing.assert_array_equal(
                [e.detected_at for e in runs[bs].events],
                [e.detected_at for e in ref.events],
            )
            np.testing.assert_allclose(runs[bs].X, ref.X, rtol=0.0, atol=1e-6)


if __name__ == "__main__":
    unittest.main()
