#include "rr_tracker.h"
#include <string.h>

static inline double rr_clip(double v, double lo, double hi) {
    if (v < lo) return lo;
    if (v > hi) return hi;
    return v;
}

void ecg_rr_tracker_init(ecg_rr_tracker_t *t) {
    memset(t, 0, sizeof(*t));
}

void ecg_rr_tracker_update(ecg_rr_tracker_t *t, int64_t r_pos, float out_rr[3]) {
    if (!t->has_last_r) {
        t->last_r_pos = r_pos;
        t->has_last_r = true;
        out_rr[0] = 0.0f;
        out_rr[1] = 0.0f;
        out_rr[2] = 0.0f;
        return;
    }

    double cur_rr = (double)(r_pos - t->last_r_pos) / ECG_RR_FS_HZ;
    double cur_c = rr_clip(cur_rr, 0.20, 2.50);

    double f0 = (cur_c - 0.80) / 0.25;
    double f1 = 0.0;
    double f2 = 0.0;

    if (t->past_count > 0) {
        double sum = 0.0;
        for (int i = 0; i < t->past_count; ++i) {
            sum += t->past_rrs[i];
        }
        double mean_past = sum / (double)t->past_count;
        if (mean_past > 1e-6) {
            f1 = rr_clip(cur_c / mean_past, 0.25, 2.50) - 1.0;
        }
    }

    if (t->has_prev_rr && t->prev_rr > 1e-6) {
        f2 = rr_clip(cur_c / t->prev_rr, 0.25, 2.50) - 1.0;
    }

    out_rr[0] = (float)f0;
    out_rr[1] = (float)f1;
    out_rr[2] = (float)f2;

    t->past_rrs[t->past_ptr] = cur_c;
    t->past_ptr = (t->past_ptr + 1) % ECG_RR_HISTORY_K;
    if (t->past_count < ECG_RR_HISTORY_K) {
        t->past_count++;
    }
    t->prev_rr = cur_c;
    t->has_prev_rr = true;
    t->last_r_pos = r_pos;
}
