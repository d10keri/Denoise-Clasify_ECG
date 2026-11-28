#ifndef ECG_RR_TRACKER_H
#define ECG_RR_TRACKER_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define ECG_RR_HISTORY_K  8
#define ECG_RR_FS_HZ      360.0

typedef struct {
    int64_t last_r_pos;
    bool has_last_r;
    double prev_rr;
    bool has_prev_rr;
    double past_rrs[ECG_RR_HISTORY_K];
    int past_count;
    int past_ptr;
} ecg_rr_tracker_t;

void ecg_rr_tracker_init(ecg_rr_tracker_t *t);

/**
 * Update tracker with a new chronological R-peak sample index and output 3 causal RR features:
 *   out_rr[0] = (clip(rr_prev, 0.2, 2.5) - 0.80) / 0.25
 *   out_rr[1] = clip(rr_prev / mean(past up to 8 RR), 0.25, 2.5) - 1.0
 *   out_rr[2] = clip(rr_prev / rr_prev2, 0.25, 2.5) - 1.0
 * Matches src/streaming/rr_features.py StreamingRRTracker bit-for-bit.
 */
void ecg_rr_tracker_update(ecg_rr_tracker_t *t, int64_t r_pos, float out_rr[3]);

#ifdef __cplusplus
}
#endif

#endif // ECG_RR_TRACKER_H
