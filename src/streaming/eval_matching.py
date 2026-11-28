"""
eval_matching.py (Phase C2)
Frozen 1-to-1 R-peak matching and evaluation metrics (ANSI/AAMI EC57 style).

Rules (frozen before running on VAL/TEST):
1. Ground truth: only AAMI beat annotations (`sym in AAMI_MAP`) within the valid
   evaluation zone `[start_exclude, sig_len - end_exclude)`.
   Default: `start_exclude = 1335` (3.71 s settling from B5), `end_exclude = 720` (2.0 s).
2. Detections are filtered to the same evaluation zone `[start_exclude, sig_len - end_exclude)`
   (detections outside the zone are ignored for FP counting unless they match an inside GT beat
   within tolerance, avoiding artificial boundary FPs/FNs).
3. Matching is strictly 1-to-1 nearest-neighbor (sorted by absolute distance |det - gt|),
   so each annotation matches at most one detection and each detection matches at most one annotation.
4. Primary tolerance: 150 ms (54 samples at 360 Hz); secondary tolerance: 50 ms (18 samples).
5. Localization error (jitter) is computed as:
   `det_r_pos - (gt_r_pos + expected_offset_samples)`
   where `expected_offset_samples = 2` for causal SOS (from B2).
"""
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.data.segmentation import AAMI_MAP, CLASS_NAMES


@dataclass
class MatchResult:
    matched_gt_idx: np.ndarray      # indices into filtered GT array
    matched_det_idx: np.ndarray     # indices into filtered DET array
    errors_samples: np.ndarray      # det_pos - (gt_pos + expected_offset)
    unmatched_gt_idx: np.ndarray    # FN indices into filtered GT array
    unmatched_det_idx: np.ndarray   # FP indices into filtered DET array
    tp: int
    fp: int
    fn: int
    sensitivity: float
    ppv: float
    f1: float


def filter_valid_annotations(
    ann_samples: Sequence[int],
    ann_symbols: Sequence[str],
    sig_len: int,
    start_exclude: int = 1335,
    end_exclude: int = 720,
) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """Filter annotations to AAMI beat symbols inside [start_exclude, sig_len - end_exclude)."""
    lo = int(start_exclude)
    hi = int(sig_len) - int(end_exclude)
    pos_out, sym_out, cls_out = [], [], []
    for p, s in zip(ann_samples, ann_symbols):
        if s not in AAMI_MAP:
            continue
        pi = int(p)
        if lo <= pi < hi:
            pos_out.append(pi)
            sym_out.append(s)
            cls_out.append(AAMI_MAP[s])
    return (
        np.array(pos_out, dtype=np.int64),
        sym_out,
        np.array(cls_out, dtype=np.int32),
    )


def match_detections_to_gt(
    gt_samples: np.ndarray,
    det_samples: np.ndarray,
    tolerance_samples: int,
    expected_offset: int = 2,
    sig_len: Optional[int] = None,
    start_exclude: int = 1335,
    end_exclude: int = 720,
) -> MatchResult:
    """
    1-to-1 nearest-distance matching between detections and ground-truth R-peaks.
    `det_samples` are expected to be in the causal filtered stream (shifted by `expected_offset`
    relative to raw annotations `gt_samples`).
    """
    gt = np.asarray(gt_samples, dtype=np.int64)
    det_all = np.asarray(det_samples, dtype=np.int64)

    # Keep detections within [start_exclude - tol, sig_len - end_exclude + tol) for matching,
    # and only count unmatched detections strictly inside [start_exclude, sig_len - end_exclude) as FP.
    if sig_len is not None:
        lo_zone = int(start_exclude) + int(expected_offset)
        hi_zone = int(sig_len) - int(end_exclude) + int(expected_offset)
        det_zone_mask = (det_all >= lo_zone) & (det_all < hi_zone)
        det_cand_mask = (det_all >= lo_zone - tolerance_samples) & (det_all < hi_zone + tolerance_samples)
        cand_indices = np.where(det_cand_mask)[0]
        det = det_all[cand_indices]
        det_in_zone = det_zone_mask[cand_indices]
    else:
        cand_indices = np.arange(len(det_all), dtype=np.int64)
        det = det_all
        det_in_zone = np.ones(len(det), dtype=bool)

    gt_target = gt + int(expected_offset)

    # Collect all candidate pairs within tolerance
    pairs: List[Tuple[int, int, int]] = []  # (abs_err, gt_i, det_local_j)
    if len(gt_target) > 0 and len(det) > 0:
        # Both arrays are sorted (or sort defensively via searchsorted)
        det_order = np.argsort(det)
        det_sorted = det[det_order]
        for gi, gpos in enumerate(gt_target):
            left = int(np.searchsorted(det_sorted, gpos - tolerance_samples, side="left"))
            right = int(np.searchsorted(det_sorted, gpos + tolerance_samples, side="right"))
            for k in range(left, right):
                dj = int(det_order[k])
                err = abs(int(det[dj]) - int(gpos))
                pairs.append((err, gi, dj))

    # Sort by smallest absolute error (tie-break by gt_i, det_j for determinism)
    pairs.sort(key=lambda t: (t[0], t[1], t[2]))

    used_gt = set()
    used_det = set()
    m_gt, m_det, errs = [], [], []
    for _, gi, dj in pairs:
        if gi in used_gt or dj in used_det:
            continue
        used_gt.add(gi)
        used_det.add(dj)
        m_gt.append(gi)
        m_det.append(int(cand_indices[dj]))
        errs.append(int(det[dj]) - int(gt_target[gi]))

    # Sort matched arrays by gt index for clean chronological order
    if m_gt:
        order = np.argsort(m_gt)
        matched_gt_idx = np.array(m_gt, dtype=np.int64)[order]
        matched_det_idx = np.array(m_det, dtype=np.int64)[order]
        errors_samples = np.array(errs, dtype=np.int64)[order]
    else:
        matched_gt_idx = np.empty((0,), dtype=np.int64)
        matched_det_idx = np.empty((0,), dtype=np.int64)
        errors_samples = np.empty((0,), dtype=np.int64)

    unmatched_gt_idx = np.array([i for i in range(len(gt)) if i not in used_gt], dtype=np.int64)
    unmatched_det_idx = np.array(
        [int(cand_indices[dj]) for dj in range(len(det)) if (dj not in used_det and det_in_zone[dj])],
        dtype=np.int64,
    )

    tp = int(len(matched_gt_idx))
    fp = int(len(unmatched_det_idx))
    fn = int(len(unmatched_gt_idx))
    sens = tp / max(tp + fn, 1)
    ppv = tp / max(tp + fp, 1)
    f1 = 2.0 * sens * ppv / max(sens + ppv, 1e-12)

    return MatchResult(
        matched_gt_idx=matched_gt_idx,
        matched_det_idx=matched_det_idx,
        errors_samples=errors_samples,
        unmatched_gt_idx=unmatched_gt_idx,
        unmatched_det_idx=unmatched_det_idx,
        tp=tp,
        fp=fp,
        fn=fn,
        sensitivity=float(sens),
        ppv=float(ppv),
        f1=float(f1),
    )


def per_class_sensitivity(gt_classes: np.ndarray, match: MatchResult) -> Dict[str, dict]:
    matched_set = set(match.matched_gt_idx.tolist())
    out = {}
    for c in range(5):
        idxs = np.where(gt_classes == c)[0]
        n = int(len(idxs))
        hit = sum(1 for i in idxs if int(i) in matched_set)
        out[CLASS_NAMES[c]] = {
            "total": n,
            "detected": hit,
            "missed_fn": n - hit,
            "sensitivity": float(hit / n) if n > 0 else None,
        }
    return out
