import unittest

import numpy as np
import yaml

from scripts.streaming.esp32_replay import ReplayClient, compute_aami_metrics
from scripts.streaming.eval_e2_models import SPLIT_CFG, stream_m3_inputs
from scripts.streaming.frozen_m3 import patient_test_records, verify_assets
from src.data.mitdb_loader import load_record
from src.data.splits import check_patient_split


class FrozenM3Tests(unittest.TestCase):
    def test_metrics_on_record_without_non_n(self):
        scores = compute_aami_metrics([0, 0], [0.01, 0.05], [0, 0], [212, 212], 0)
        self.assertIsNone(scores["recall_e2e"])
        self.assertIsNone(scores["recall_matched"])
        self.assertIsNone(scores["precision_non_n"])
        self.assertEqual(scores["specificity_n"], 1)

    def test_frozen_patient_cohort(self):
        cfg = yaml.safe_load(SPLIT_CFG.read_text(encoding="utf-8"))
        with self.assertRaisesRegex(ValueError, "201.*202"):
            check_patient_split([201], [], [202])
        self.assertEqual(patient_test_records(cfg), [r for r in cfg["test_records"] if r != 202])
        self.assertEqual(verify_assets()["threshold"], 0.72)

    def test_first_emitted_beat_has_no_rr_history(self):
        raw, _, _ = load_record(200)
        emitted, rr = stream_m3_inputs(raw[:5400], 1335)
        self.assertEqual(len(rr), 17)
        self.assertEqual(emitted.r_positions[0], 1436)
        np.testing.assert_array_equal(rr[0], [0, 0, 0])

    def test_block_accounting_and_ack(self):
        class Link:
            def __init__(self, lines):
                self.lines = iter(lines)

            def write(self, data):
                pass

            def readline(self, timeout_s):
                return next(self.lines)

        client = ReplayClient(Link(["BLOCK,2,1,2,3", "ACK,1,0",
                                    "BLOCK,1,4,5,6", "ACK,2,0"]))
        self.assertEqual(client.stream_signal(np.zeros(3), block_size=2), [])
        self.assertEqual(client.block_times, [(2, 1, 2, 3, 0), (1, 4, 5, 6, 0)])
        client = ReplayClient(Link(["ACK,1,1"]))
        with self.assertRaisesRegex(ValueError, "Missing beat"):
            client.stream_signal(np.zeros(1))
        with self.assertRaises(ValueError):
            client.stream_signal(np.zeros(513), block_size=513)
