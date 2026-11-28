"""
test_block_invariance.py (Phase A5)
Unit tests (standard library unittest) verifying:
1. CausalSOSFilter is invariant to block size (1, 32, 360, 3600) for both init_mode='step' and 'zero'.
2. Full StreamingPipeline (filter -> AnnotationOracleDetector -> StreamingWindower -> classifier)
   produces identical filtered signal, R-peaks, normalized beat windows, and logits
   across block sizes [1, 32, 360, 3600].
3. Offline filtfilt mode in StreamingPipeline matches src/data/segmentation.py bit-for-bit.
4. YAML config loading works.
"""
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.data.mitdb_loader import load_record
from src.data.preprocessing import bandpass_butterworth
from src.data.segmentation import segment_record
from src.streaming.classifier import TorchBinaryClassifier
from src.streaming.config import (
    DetectorConfig,
    ExperimentConfig,
    FilterConfig,
    WindowConfig,
    load_experiment_config,
)
from src.streaming.detectors import AnnotationOracleDetector
from src.streaming.filters import CausalSOSFilter
from src.streaming.pipeline import StreamingPipeline

BLOCK_SIZES = [1, 32, 360, 3600]
CKPT_SEED42 = ROOT / "checkpoints" / "cnn1d_binary_dsB_kd_best_seed42.pt"


def _make_synthetic_ecg(n_samples: int = 7500, fs: float = 360.0):
    rng = np.random.default_rng(12345)
    t = np.arange(n_samples) / fs
    sig = 0.25 * np.sin(2 * np.pi * 0.2 * t) + 0.05 * rng.standard_normal(n_samples)
    r_peaks = np.arange(180, n_samples - 200, 300)
    for rp in r_peaks:
        idx = np.arange(max(0, rp - 15), min(n_samples, rp + 16))
        sig[idx] += 1.5 * np.exp(-0.5 * ((idx - rp) / 3.0) ** 2)
    symbols = ["N" if i % 4 != 0 else "V" for i in range(len(r_peaks))]
    return sig, r_peaks, symbols


class TestStreamingBlockInvariance(unittest.TestCase):
    def test_causal_sos_filter_block_invariance(self):
        sig, _, _ = _make_synthetic_ecg(n_samples=7500)
        for init_mode in ("step", "zero"):
            with self.subTest(init_mode=init_mode):
                ref_filter = CausalSOSFilter(0.5, 60.0, 360.0, order=4, init_mode=init_mode)
                ref_filter.reset()
                y_ref = ref_filter.process_block(sig)

                for bs in BLOCK_SIZES:
                    f = CausalSOSFilter(0.5, 60.0, 360.0, order=4, init_mode=init_mode)
                    f.reset()
                    chunks = [f.process_block(sig[i : i + bs]) for i in range(0, len(sig), bs)]
                    y_blk = np.concatenate(chunks, axis=0)
                    np.testing.assert_allclose(y_blk, y_ref, rtol=0.0, atol=1e-12)

    def test_pipeline_block_invariance_synthetic_with_classifier(self):
        sig, r_peaks, symbols = _make_synthetic_ecg(n_samples=7500)
        cfg = ExperimentConfig(
            name="test_invariance",
            filter=FilterConfig(type="causal_sos", lowcut_hz=0.5, highcut_hz=60.0, fs=360.0, order=4),
            detector=DetectorConfig(type="annotation", offset_samples=0),
            window=WindowConfig(before_r=99, after_r=161, zscore_eps=1e-8),
        )
        clf = TorchBinaryClassifier(CKPT_SEED42, variant="B", num_classes=2)

        results = {}
        for bs in BLOCK_SIZES:
            det = AnnotationOracleDetector(r_peaks, symbols)
            pipe = StreamingPipeline(cfg, detector=det, classifier=clf)
            results[bs] = pipe.run_record(sig, block_size=bs)

        ref = results[3600]
        self.assertGreater(len(ref.beats), 0)
        for bs in BLOCK_SIZES:
            cur = results[bs]
            np.testing.assert_allclose(cur.filtered_signal, ref.filtered_signal, rtol=0.0, atol=1e-12)
            np.testing.assert_array_equal(cur.r_positions, ref.r_positions)
            np.testing.assert_array_equal(cur.labels_5class, ref.labels_5class)
            np.testing.assert_allclose(cur.X, ref.X, rtol=0.0, atol=1e-6)
            np.testing.assert_allclose(cur.logits, ref.logits, rtol=0.0, atol=1e-5)

    def test_offline_filtfilt_matches_segmentation_exact(self):
        sig, ann_samples, ann_symbols = load_record(100)
        n = 10000
        sig_seg = sig[:n]
        mask = ann_samples < n
        ann_s = ann_samples[mask]
        ann_sym = [s for s, m in zip(ann_symbols, mask) if m]

        filtered_ref = bandpass_butterworth(sig_seg, lowcut=0.5, highcut=60.0, fs=360.0, order=4)
        X_ref, y_ref, meta_ref = segment_record(filtered_ref, ann_s, ann_sym, record_id=100)

        cfg = ExperimentConfig(
            name="test_offline_match",
            filter=FilterConfig(type="filtfilt", lowcut_hz=0.5, highcut_hz=60.0, fs=360.0, order=4),
            detector=DetectorConfig(type="annotation", offset_samples=0),
            window=WindowConfig(before_r=99, after_r=161, zscore_eps=1e-8),
        )
        for bs in BLOCK_SIZES:
            det = AnnotationOracleDetector(ann_s, ann_sym)
            pipe = StreamingPipeline(cfg, detector=det, classifier=None)
            res = pipe.run_record(sig_seg, block_size=bs)
            np.testing.assert_array_equal(res.r_positions, meta_ref["beat_indices"])
            np.testing.assert_array_equal(res.labels_5class, y_ref)
            np.testing.assert_allclose(res.X, X_ref, rtol=0.0, atol=1e-6)

    def test_yaml_config_loading(self):
        cfg = load_experiment_config(ROOT / "configs" / "streaming" / "e0_baseline.yaml")
        self.assertEqual(cfg.filter.type, "filtfilt")
        self.assertEqual(cfg.window.before_r, 99)
        self.assertEqual(cfg.window.after_r, 161)
        self.assertEqual(cfg.block_size, 360)


if __name__ == "__main__":
    unittest.main()
