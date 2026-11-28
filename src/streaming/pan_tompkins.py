"""
pan_tompkins.py (Phase C3 & C4)
Causal, stateful, block-size-invariant Pan-Tompkins (1985) R-peak detector for 360 Hz ECG.

Architecture (2-branch design after causal 0.5-60 Hz SOS filter):
  - Classifier branch keeps the 0.5-60 Hz causal waveform unmodified.
  - Detector branch runs on top of the 0.5-60 Hz stream:
      1. Causal Butterworth bandpass 5-15 Hz (order=2 -> 2 SOS sections, 4-pole)
         to suppress P/T waves and baseline drift.
      2. 5-point Pan-Tompkins derivative: y[n] = (-x[n-4] - 2x[n-3] + 2x[n-1] + x[n]) / 8
         (strictly causal, delay = 2 samples).
      3. Squaring: s[n] = y[n]^2.
      4. Moving-Window Integration (MWI): window N = 54 samples (150 ms at 360 Hz).
      5. Dual-signal adaptive peak decision (Pan & Tompkins 1985):
         - Tracks both MWI thresholds (SPKI, NPKI, THR1_I, THR2_I) and
           bandpass-peak thresholds (SPKF, NPKF, THR1_F, THR2_F).
         - Refractory period: 200 ms (72 samples).
         - T-wave discrimination for RR in [200 ms, 360 ms] via max slope comparison.
         - Search-back when time since last QRS exceeds 1.66 * RR_avg2 (using THR2_I & THR2_F).
      6. Two-stage R-peak refinement (C4):
         - Stage 1: locate peak of |bp_5_15| inside [mwi_idx - mwi_len, mwi_idx]
           (T-wave free anchor; also provides bp_val for dual threshold).
         - Stage 2: compensate 5-15 Hz group delay (~10 samples) and pick argmax(|x_causal|)
           within +-refine_half_win samples around (bp_peak_idx - bp_delay_samples).

Strictly causal and invariant to block_size (1, 32, 360, 3600).
"""
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

from src.streaming.detectors import RPeakDetector, RPeakEvent


@dataclass
class PanTompkinsConfig:
    fs: float = 360.0
    bp_low_hz: float = 5.0
    bp_high_hz: float = 18.0       # frozen on calibration split (C1)
    bp_order: int = 2
    mwi_ms: float = 150.0          # 54 samples at 360 Hz
    refractory_ms: float = 200.0   # 72 samples at 360 Hz
    twave_check_ms: float = 360.0  # 130 samples at 360 Hz
    twave_slope_ratio: float = 0.5
    thr_coeff: float = 0.25        # THR1 = NPK + thr_coeff * (SPK - NPK)
    searchback_rr_mult: float = 1.66
    searchback_thr_mult: float = 0.5
    # Two-stage refinement around 5-18 Hz bandpass peak (frozen on calib):
    bp_delay_samples: int = 15     # group delay of order-2 5-18 Hz Butterworth
    refine_half_win: int = 18      # +-18 samples (+-50 ms) around delay-compensated BP peak
    init_learn_sec: float = 2.0
    history_len: int = 384         # circular history of causal, bp, and derivative signals


class PanTompkinsDetector(RPeakDetector):
    def __init__(self, cfg: Optional[PanTompkinsConfig] = None):
        self.cfg = cfg if cfg is not None else PanTompkinsConfig()
        fs = self.cfg.fs
        nyq = fs / 2.0

        self.sos_bp = butter(
            self.cfg.bp_order,
            [self.cfg.bp_low_hz / nyq, self.cfg.bp_high_hz / nyq],
            btype="band",
            analog=False,
            output="sos",
        )
        self._bp_zi_unit = sosfilt_zi(self.sos_bp)

        self.mwi_len = max(1, int(round(self.cfg.mwi_ms * fs / 1000.0)))
        self.refractory_samp = int(round(self.cfg.refractory_ms * fs / 1000.0))
        self.twave_samp = int(round(self.cfg.twave_check_ms * fs / 1000.0))
        self.init_samples = int(round(self.cfg.init_learn_sec * fs))
        self._peak_confirm_delay = int(round(0.05 * fs))  # 50 ms (18 samples)

        self.reset()

    def reset(self) -> None:
        self._bp_zi: Optional[np.ndarray] = None
        self._sample_idx = 0

        # 5-point derivative delay line: x[n-4], x[n-3], x[n-2], x[n-1]
        self._deriv_buf = [0.0, 0.0, 0.0, 0.0]

        # Moving-window integrator circular buffer + running sum
        self._mwi_buf = np.zeros(self.mwi_len, dtype=np.float64)
        self._mwi_ptr = 0
        self._mwi_sum = 0.0

        # Circular history buffers (indexed by sample_idx % history_len)
        hlen = self.cfg.history_len
        self._causal_hist = np.zeros(hlen, dtype=np.float64)
        self._bp_hist = np.zeros(hlen, dtype=np.float64)
        self._slope_hist = np.zeros(hlen, dtype=np.float64)

        # Online MWI local peak tracker
        self._cand_val = -1.0
        self._cand_idx = -1
        self._prev_mwi = 0.0
        self._prev2_mwi = 0.0

        # Adaptive dual thresholds (MWI + Bandpass)
        self._spki = 0.0
        self._npki = 0.0
        self._thr1_i = 0.0
        self._thr2_i = 0.0

        self._spkf = 0.0
        self._npkf = 0.0
        self._thr1_f = 0.0
        self._thr2_f = 0.0

        self._init_max_mwi = 0.0
        self._init_max_bp = 0.0
        self._initialized = False

        # QRS / RR state
        self._last_qrs_mwi_idx = -100000
        self._last_qrs_r_pos = -100000
        self._last_qrs_slope = 0.0
        self._rr_hist1: Deque[int] = deque(maxlen=8)
        self._rr_hist2: Deque[int] = deque(maxlen=8)
        self._rr_avg1 = int(round(0.8 * self.cfg.fs))
        self._rr_avg2 = int(round(0.8 * self.cfg.fs))

        # Pending candidates for search-back: (mwi_idx, mwi_val, bp_idx, bp_val, max_slope)
        self._sb_candidates: List[Tuple[int, float, int, float, float]] = []

    def _find_bp_peak_and_slope(self, mwi_idx: int) -> Tuple[int, float, float]:
        hlen = self.cfg.history_len
        lo = max(0, mwi_idx - self.mwi_len)
        hi = min(self._sample_idx, mwi_idx + 1)

        best_bp_idx = max(0, mwi_idx - self.mwi_len // 2)
        best_bp_abs = 0.0
        best_slope = 0.0
        for idx in range(lo, hi):
            if self._sample_idx - idx >= hlen:
                continue
            bp_a = abs(self._bp_hist[idx % hlen])
            if bp_a > best_bp_abs:
                best_bp_abs = bp_a
                best_bp_idx = idx
            sl_a = abs(self._slope_hist[idx % hlen])
            if sl_a > best_slope:
                best_slope = sl_a
        return best_bp_idx, best_bp_abs, best_slope

    def _refine_r_peak(self, bp_peak_idx: int) -> int:
        hlen = self.cfg.history_len
        center = max(0, bp_peak_idx - self.cfg.bp_delay_samples)
        lo = max(0, center - self.cfg.refine_half_win)
        hi = min(self._sample_idx, center + self.cfg.refine_half_win + 1)

        best_idx = center
        best_abs = -1.0
        for idx in range(lo, hi):
            if self._sample_idx - idx >= hlen:
                continue
            v = abs(self._causal_hist[idx % hlen])
            if v > best_abs:
                best_abs = v
                best_idx = idx
        return best_idx

    def _update_thresholds(self) -> None:
        c = self.cfg.thr_coeff
        sb = self.cfg.searchback_thr_mult
        self._thr1_i = self._npki + c * (self._spki - self._npki)
        self._thr2_i = sb * self._thr1_i
        self._thr1_f = self._npkf + c * (self._spkf - self._npkf)
        self._thr2_f = sb * self._thr1_f

    def _update_rr(self, rr: int) -> None:
        if rr <= 0:
            return
        self._rr_hist1.append(rr)
        self._rr_avg1 = int(round(sum(self._rr_hist1) / len(self._rr_hist1)))

        rr_low = int(0.92 * self._rr_avg2)
        rr_high = int(1.16 * self._rr_avg2)
        if rr_low <= rr <= rr_high or len(self._rr_hist2) < 2:
            self._rr_hist2.append(rr)
            self._rr_avg2 = int(round(sum(self._rr_hist2) / len(self._rr_hist2)))

    def _accept_qrs(
        self,
        mwi_idx: int,
        mwi_val: float,
        bp_idx: int,
        bp_val: float,
        slope: float,
        from_searchback: bool,
        detected_at: int,
    ) -> Optional[RPeakEvent]:
        r_pos = self._refine_r_peak(bp_idx)
        if r_pos - self._last_qrs_r_pos < self.refractory_samp:
            return None

        if self._last_qrs_mwi_idx >= 0:
            self._update_rr(mwi_idx - self._last_qrs_mwi_idx)

        w = 0.25 if from_searchback else 0.125
        self._spki = w * mwi_val + (1.0 - w) * self._spki
        self._spkf = w * bp_val + (1.0 - w) * self._spkf
        self._update_thresholds()

        self._last_qrs_mwi_idx = mwi_idx
        self._last_qrs_r_pos = r_pos
        self._last_qrs_slope = slope
        self._sb_candidates = [c for c in self._sb_candidates if c[0] > mwi_idx + self.refractory_samp]

        return RPeakEvent(r_pos=r_pos, detected_at=detected_at)

    def _handle_mwi_peak(self, p_idx: int, p_val: float, now_idx: int) -> Optional[RPeakEvent]:
        if not self._initialized:
            return None

        dt = p_idx - self._last_qrs_mwi_idx
        if dt < self.refractory_samp:
            return None

        bp_idx, bp_val, slope = self._find_bp_peak_and_slope(p_idx)

        if p_val >= self._thr1_i and bp_val >= self._thr1_f:
            is_twave = False
            if self._last_qrs_mwi_idx >= 0 and dt < self.twave_samp:
                if slope < self.cfg.twave_slope_ratio * self._last_qrs_slope:
                    is_twave = True

            if not is_twave:
                return self._accept_qrs(p_idx, p_val, bp_idx, bp_val, slope, from_searchback=False, detected_at=now_idx)
            else:
                self._npki = 0.125 * p_val + 0.875 * self._npki
                self._npkf = 0.125 * bp_val + 0.875 * self._npkf
                self._update_thresholds()
                return None
        else:
            self._npki = 0.125 * p_val + 0.875 * self._npki
            self._npkf = 0.125 * bp_val + 0.875 * self._npkf
            self._update_thresholds()
            if p_val >= self._thr2_i and bp_val >= self._thr2_f:
                self._sb_candidates.append((p_idx, p_val, bp_idx, bp_val, slope))
                if len(self._sb_candidates) > 16:
                    self._sb_candidates.pop(0)
            return None

    def process_block(self, filtered_block: np.ndarray, start_sample: int) -> List[RPeakEvent]:
        x = np.asarray(filtered_block, dtype=np.float64)
        if x.size == 0:
            return []
        if start_sample != self._sample_idx:
            raise ValueError(f"Expected start_sample={self._sample_idx}, got {start_sample}")

        if self._bp_zi is None:
            self._bp_zi = self._bp_zi_unit * float(x[0])
        bp_block, self._bp_zi = sosfilt(self.sos_bp, x, zi=self._bp_zi)

        events: List[RPeakEvent] = []
        hlen = self.cfg.history_len
        mwi_len = self.mwi_len
        inv_mwi = 1.0 / float(mwi_len)
        sb_limit_mult = self.cfg.searchback_rr_mult

        for i in range(len(x)):
            idx = self._sample_idx
            x_causal = float(x[i])
            bp_val = float(bp_block[i])

            slot = idx % hlen
            self._causal_hist[slot] = x_causal
            self._bp_hist[slot] = bp_val

            d_val = (
                -self._deriv_buf[0]
                - 2.0 * self._deriv_buf[1]
                + 2.0 * self._deriv_buf[3]
                + bp_val
            ) * 0.125
            self._deriv_buf[0] = self._deriv_buf[1]
            self._deriv_buf[1] = self._deriv_buf[2]
            self._deriv_buf[2] = self._deriv_buf[3]
            self._deriv_buf[3] = bp_val

            self._slope_hist[slot] = d_val

            sq = d_val * d_val
            old_sq = float(self._mwi_buf[self._mwi_ptr])
            self._mwi_buf[self._mwi_ptr] = sq
            self._mwi_ptr += 1
            if self._mwi_ptr >= mwi_len:
                self._mwi_ptr = 0
            self._mwi_sum += sq - old_sq
            if self._mwi_sum < 0.0:
                self._mwi_sum = 0.0
            mwi = self._mwi_sum * inv_mwi

            if not self._initialized:
                if idx >= mwi_len:
                    if mwi > self._init_max_mwi:
                        self._init_max_mwi = mwi
                    if abs(bp_val) > self._init_max_bp:
                        self._init_max_bp = abs(bp_val)
                if idx >= self.init_samples:
                    self._spki = 0.5 * self._init_max_mwi
                    self._npki = 0.1 * self._init_max_mwi
                    self._spkf = 0.5 * self._init_max_bp
                    self._npkf = 0.1 * self._init_max_bp
                    self._update_thresholds()
                    self._initialized = True

            if idx >= 2 and self._prev_mwi > self._prev2_mwi and self._prev_mwi >= mwi:
                pk_idx = idx - 1
                pk_val = self._prev_mwi
                if self._cand_idx < 0 or pk_val > self._cand_val:
                    self._cand_idx = pk_idx
                    self._cand_val = pk_val

            if self._cand_idx >= 0 and (idx - self._cand_idx) >= self._peak_confirm_delay:
                ev = self._handle_mwi_peak(self._cand_idx, self._cand_val, now_idx=idx)
                if ev is not None:
                    events.append(ev)
                self._cand_idx = -1
                self._cand_val = -1.0

            if self._initialized and self._last_qrs_mwi_idx >= 0:
                rr_miss_limit = max(int(sb_limit_mult * self._rr_avg2), self.refractory_samp * 2)
                if (idx - self._last_qrs_mwi_idx) > rr_miss_limit and self._sb_candidates:
                    valid_cands = [
                        c for c in self._sb_candidates
                        if (c[0] - self._last_qrs_mwi_idx) >= self.refractory_samp
                        and c[1] >= self._thr2_i
                        and c[3] >= self._thr2_f
                    ]
                    if valid_cands:
                        best_c = max(valid_cands, key=lambda c: c[1])
                        if idx - best_c[2] < hlen - self.cfg.bp_delay_samples - self.cfg.refine_half_win - 2:
                            ev = self._accept_qrs(
                                best_c[0], best_c[1], best_c[2], best_c[3], best_c[4],
                                from_searchback=True, detected_at=idx
                            )
                            if ev is not None:
                                events.append(ev)
                        else:
                            self._sb_candidates.clear()

            self._prev2_mwi = self._prev_mwi
            self._prev_mwi = mwi
            self._sample_idx += 1

        return events
