#include "rpeak_detector.h"
#include "rpeak_bp_coeffs.h"
#include <math.h>
#include <string.h>

static inline double pt_abs(double v) {
    return v < 0.0 ? -v : v;
}

static void pt_update_thresholds(pt_detector_t *d) {
    d->thr1_i = d->npki + 0.25 * (d->spki - d->npki);
    d->thr2_i = 0.5 * d->thr1_i;
    d->thr1_f = d->npkf + 0.25 * (d->spkf - d->npkf);
    d->thr2_f = 0.5 * d->thr1_f;
}

static void pt_update_rr(pt_detector_t *d, int rr) {
    if (rr <= 0) return;

    d->rr_hist1[d->rr_hist1_ptr] = rr;
    d->rr_hist1_ptr = (d->rr_hist1_ptr + 1) % 8;
    if (d->rr_hist1_len < 8) d->rr_hist1_len++;
    int sum1 = 0;
    for (int i = 0; i < d->rr_hist1_len; ++i) sum1 += d->rr_hist1[i];
    d->rr_avg1 = (int)llround((double)sum1 / (double)d->rr_hist1_len);

    int rr_low = (int)(0.92 * d->rr_avg2);
    int rr_high = (int)(1.16 * d->rr_avg2);
    if ((rr >= rr_low && rr <= rr_high) || d->rr_hist2_len < 2) {
        d->rr_hist2[d->rr_hist2_ptr] = rr;
        d->rr_hist2_ptr = (d->rr_hist2_ptr + 1) % 8;
        if (d->rr_hist2_len < 8) d->rr_hist2_len++;
        int sum2 = 0;
        for (int i = 0; i < d->rr_hist2_len; ++i) sum2 += d->rr_hist2[i];
        d->rr_avg2 = (int)llround((double)sum2 / (double)d->rr_hist2_len);
    }
}

static void pt_find_bp_peak_and_slope(
    const pt_detector_t *d, int64_t mwi_idx, int64_t *out_bp_idx, double *out_bp_abs, double *out_slope
) {
    int64_t lo = mwi_idx - PT_MWI_LEN;
    if (lo < 0) lo = 0;
    int64_t hi = mwi_idx + 1;
    if (hi > d->sample_idx) hi = d->sample_idx;

    int64_t best_bp_idx = mwi_idx - (PT_MWI_LEN / 2);
    if (best_bp_idx < 0) best_bp_idx = 0;
    double best_bp_abs = 0.0;
    double best_slope = 0.0;

    for (int64_t idx = lo; idx < hi; ++idx) {
        if (d->sample_idx - idx >= PT_HIST_LEN) continue;
        size_t slot = (size_t)(idx % PT_HIST_LEN);
        double bp_a = pt_abs(d->bp_hist[slot]);
        if (bp_a > best_bp_abs) {
            best_bp_abs = bp_a;
            best_bp_idx = idx;
        }
        double sl_a = pt_abs(d->slope_hist[slot]);
        if (sl_a > best_slope) {
            best_slope = sl_a;
        }
    }
    *out_bp_idx = best_bp_idx;
    *out_bp_abs = best_bp_abs;
    *out_slope = best_slope;
}

static int64_t pt_refine_r_peak(const pt_detector_t *d, int64_t bp_peak_idx) {
    int64_t center = bp_peak_idx - PT_BP_DELAY_SAMP;
    if (center < 0) center = 0;
    int64_t lo = center - PT_REFINE_HALF_WIN;
    if (lo < 0) lo = 0;
    int64_t hi = center + PT_REFINE_HALF_WIN + 1;
    if (hi > d->sample_idx) hi = d->sample_idx;

    int64_t best_idx = center;
    double best_abs = -1.0;
    for (int64_t idx = lo; idx < hi; ++idx) {
        if (d->sample_idx - idx >= PT_HIST_LEN) continue;
        double v = pt_abs(d->causal_hist[(size_t)(idx % PT_HIST_LEN)]);
        if (v > best_abs) {
            best_abs = v;
            best_idx = idx;
        }
    }
    return best_idx;
}

static bool pt_accept_qrs(
    pt_detector_t *d,
    int64_t mwi_idx,
    double mwi_val,
    int64_t bp_idx,
    double bp_val,
    double slope,
    bool from_sb,
    int64_t detected_at,
    pt_rpeak_event_t *ev_out
) {
    int64_t r_pos = pt_refine_r_peak(d, bp_idx);
    if (r_pos - d->last_qrs_r_pos < PT_REFRACTORY_SAMP) {
        return false;
    }

    if (d->last_qrs_mwi_idx >= 0) {
        pt_update_rr(d, (int)(mwi_idx - d->last_qrs_mwi_idx));
    }

    double w = from_sb ? 0.25 : 0.125;
    d->spki = w * mwi_val + (1.0 - w) * d->spki;
    d->spkf = w * bp_val + (1.0 - w) * d->spkf;
    pt_update_thresholds(d);

    d->last_qrs_mwi_idx = mwi_idx;
    d->last_qrs_r_pos = r_pos;
    d->last_qrs_slope = slope;

    // Filter search-back queue
    int keep = 0;
    for (int i = 0; i < d->sb_count; ++i) {
        if (d->sb_cands[i].mwi_idx > mwi_idx + PT_REFRACTORY_SAMP) {
            d->sb_cands[keep++] = d->sb_cands[i];
        }
    }
    d->sb_count = keep;

    ev_out->r_pos = r_pos;
    ev_out->detected_at = detected_at;
    return true;
}

static bool pt_handle_mwi_peak(
    pt_detector_t *d, int64_t p_idx, double p_val, int64_t now_idx, pt_rpeak_event_t *ev_out
) {
    if (!d->initialized) return false;

    int64_t dt = p_idx - d->last_qrs_mwi_idx;
    if (dt < PT_REFRACTORY_SAMP) return false;

    int64_t bp_idx = 0;
    double bp_val = 0.0, slope = 0.0;
    pt_find_bp_peak_and_slope(d, p_idx, &bp_idx, &bp_val, &slope);

    if (p_val >= d->thr1_i && bp_val >= d->thr1_f) {
        bool is_twave = false;
        if (d->last_qrs_mwi_idx >= 0 && dt < PT_TWAVE_SAMP) {
            if (slope < 0.5 * d->last_qrs_slope) {
                is_twave = true;
            }
        }
        if (!is_twave) {
            return pt_accept_qrs(d, p_idx, p_val, bp_idx, bp_val, slope, false, now_idx, ev_out);
        } else {
            d->npki = 0.125 * p_val + 0.875 * d->npki;
            d->npkf = 0.125 * bp_val + 0.875 * d->npkf;
            pt_update_thresholds(d);
            return false;
        }
    } else {
        d->npki = 0.125 * p_val + 0.875 * d->npki;
        d->npkf = 0.125 * bp_val + 0.875 * d->npkf;
        pt_update_thresholds(d);
        if (p_val >= d->thr2_i && bp_val >= d->thr2_f) {
            if (d->sb_count >= PT_MAX_SB_CANDS) {
                memmove(&d->sb_cands[0], &d->sb_cands[1], (PT_MAX_SB_CANDS - 1) * sizeof(pt_sb_cand_t));
                d->sb_count = PT_MAX_SB_CANDS - 1;
            }
            d->sb_cands[d->sb_count].mwi_idx = p_idx;
            d->sb_cands[d->sb_count].mwi_val = p_val;
            d->sb_cands[d->sb_count].bp_idx = bp_idx;
            d->sb_cands[d->sb_count].bp_val = bp_val;
            d->sb_cands[d->sb_count].slope = slope;
            d->sb_count++;
        }
        return false;
    }
}

void pt_detector_init(pt_detector_t *d) {
    memset(d, 0, sizeof(*d));
    d->cand_val = -1.0;
    d->cand_idx = -1;
    d->last_qrs_mwi_idx = -100000;
    d->last_qrs_r_pos = -100000;
    d->rr_avg1 = 288;
    d->rr_avg2 = 288;
}

size_t pt_detector_process_block(
    pt_detector_t *d,
    const float *in,
    size_t n,
    pt_rpeak_event_t *out_events,
    size_t max_events
) {
    size_t emitted = 0;
    const double inv_mwi = 1.0 / (double)PT_MWI_LEN;

    for (size_t i = 0; i < n; ++i) {
        int64_t idx = d->sample_idx;
        double x_causal = (double)in[i];

        if (!d->bp_initialized) {
            for (int s = 0; s < PT_BP_NUM_SECTIONS; ++s) {
                d->bp_z[s][0] = PT_BP_ZI_UNIT_F64[s][0] * x_causal;
                d->bp_z[s][1] = PT_BP_ZI_UNIT_F64[s][1] * x_causal;
            }
            d->bp_initialized = true;
        }

        // 5-18 Hz SOS bandpass (Direct Form II Transposed)
        double val = x_causal;
        for (int s = 0; s < PT_BP_NUM_SECTIONS; ++s) {
            double b0 = PT_BP_SOS_F64[s][0];
            double b1 = PT_BP_SOS_F64[s][1];
            double b2 = PT_BP_SOS_F64[s][2];
            double a1 = PT_BP_SOS_F64[s][3];
            double a2 = PT_BP_SOS_F64[s][4];
            double y = b0 * val + d->bp_z[s][0];
            d->bp_z[s][0] = b1 * val - a1 * y + d->bp_z[s][1];
            d->bp_z[s][1] = b2 * val - a2 * y;
            val = y;
        }
        double bp_val = val;

        size_t slot = (size_t)(idx % PT_HIST_LEN);
        d->causal_hist[slot] = x_causal;
        d->bp_hist[slot] = bp_val;

        double d_val = (-d->deriv_buf[0] - 2.0 * d->deriv_buf[1] + 2.0 * d->deriv_buf[3] + bp_val) * 0.125;
        d->deriv_buf[0] = d->deriv_buf[1];
        d->deriv_buf[1] = d->deriv_buf[2];
        d->deriv_buf[2] = d->deriv_buf[3];
        d->deriv_buf[3] = bp_val;

        d->slope_hist[slot] = d_val;

        double sq = d_val * d_val;
        double old_sq = d->mwi_buf[d->mwi_ptr];
        d->mwi_buf[d->mwi_ptr] = sq;
        d->mwi_ptr++;
        if (d->mwi_ptr >= PT_MWI_LEN) d->mwi_ptr = 0;
        d->mwi_sum += sq - old_sq;
        if (d->mwi_sum < 0.0) d->mwi_sum = 0.0;
        double mwi = d->mwi_sum * inv_mwi;

        if (!d->initialized) {
            if (idx >= PT_MWI_LEN) {
                if (mwi > d->init_max_mwi) d->init_max_mwi = mwi;
                double abp = pt_abs(bp_val);
                if (abp > d->init_max_bp) d->init_max_bp = abp;
            }
            if (idx >= PT_INIT_SAMP) {
                d->spki = 0.5 * d->init_max_mwi;
                d->npki = 0.1 * d->init_max_mwi;
                d->spkf = 0.5 * d->init_max_bp;
                d->npkf = 0.1 * d->init_max_bp;
                pt_update_thresholds(d);
                d->initialized = true;
            }
        }

        if (idx >= 2 && d->prev_mwi > d->prev2_mwi && d->prev_mwi >= mwi) {
            int64_t pk_idx = idx - 1;
            double pk_val = d->prev_mwi;
            if (d->cand_idx < 0 || pk_val > d->cand_val) {
                d->cand_idx = pk_idx;
                d->cand_val = pk_val;
            }
        }

        if (d->cand_idx >= 0 && (idx - d->cand_idx) >= PT_PEAK_CONFIRM_DELAY) {
            pt_rpeak_event_t ev;
            if (pt_handle_mwi_peak(d, d->cand_idx, d->cand_val, idx, &ev)) {
                if (emitted < max_events) out_events[emitted++] = ev;
            }
            d->cand_idx = -1;
            d->cand_val = -1.0;
        }

        if (d->initialized && d->last_qrs_mwi_idx >= 0) {
            int rr_miss_limit = (int)(1.66 * d->rr_avg2);
            if (rr_miss_limit < PT_REFRACTORY_SAMP * 2) rr_miss_limit = PT_REFRACTORY_SAMP * 2;
            if ((idx - d->last_qrs_mwi_idx) > rr_miss_limit && d->sb_count > 0) {
                int best_i = -1;
                double best_v = -1.0;
                for (int k = 0; k < d->sb_count; ++k) {
                    if ((d->sb_cands[k].mwi_idx - d->last_qrs_mwi_idx) >= PT_REFRACTORY_SAMP &&
                        d->sb_cands[k].mwi_val >= d->thr2_i &&
                        d->sb_cands[k].bp_val >= d->thr2_f) {
                        if (d->sb_cands[k].mwi_val > best_v) {
                            best_v = d->sb_cands[k].mwi_val;
                            best_i = k;
                        }
                    }
                }
                if (best_i >= 0) {
                    pt_sb_cand_t c = d->sb_cands[best_i];
                    if (idx - c.bp_idx < PT_HIST_LEN - PT_BP_DELAY_SAMP - PT_REFINE_HALF_WIN - 2) {
                        pt_rpeak_event_t ev;
                        if (pt_accept_qrs(d, c.mwi_idx, c.mwi_val, c.bp_idx, c.bp_val, c.slope, true, idx, &ev)) {
                            if (emitted < max_events) out_events[emitted++] = ev;
                        }
                    } else {
                        d->sb_count = 0;
                    }
                }
            }
        }

        d->prev2_mwi = d->prev_mwi;
        d->prev_mwi = mwi;
        d->sample_idx++;
    }
    return emitted;
}
