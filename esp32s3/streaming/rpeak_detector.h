#ifndef ECG_RPEAK_DETECTOR_H
#define ECG_RPEAK_DETECTOR_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Frozen Pan-Tompkins (1985) parameters for fs = 360 Hz (calibrated on C1 calib split)
#define PT_FS_HZ                360.0f
#define PT_BP_NUM_SECTIONS      2
#define PT_MWI_LEN              54    // 150 ms
#define PT_REFRACTORY_SAMP      72    // 200 ms
#define PT_TWAVE_SAMP           130   // 360 ms
#define PT_INIT_SAMP            720   // 2.0 s
#define PT_PEAK_CONFIRM_DELAY   18    // 50 ms
#define PT_BP_DELAY_SAMP        15
#define PT_REFINE_HALF_WIN      18
#define PT_HIST_LEN             384
#define PT_MAX_SB_CANDS         16

typedef struct {
    int64_t r_pos;
    int64_t detected_at;
} pt_rpeak_event_t;

typedef struct {
    int64_t mwi_idx;
    double mwi_val;
    int64_t bp_idx;
    double bp_val;
    double slope;
} pt_sb_cand_t;

typedef struct {
    // 5-18 Hz order-2 Butterworth SOS state (double precision to match Python parity)
    double bp_z[PT_BP_NUM_SECTIONS][2];
    bool bp_initialized;

    int64_t sample_idx;

    // 5-point derivative delay line
    double deriv_buf[4];

    // MWI circular buffer
    double mwi_buf[PT_MWI_LEN];
    int mwi_ptr;
    double mwi_sum;

    // Circular histories
    double causal_hist[PT_HIST_LEN];
    double bp_hist[PT_HIST_LEN];
    double slope_hist[PT_HIST_LEN];

    // Online local peak tracker
    double cand_val;
    int64_t cand_idx;
    double prev_mwi;
    double prev2_mwi;

    // Adaptive dual thresholds
    double spki, npki, thr1_i, thr2_i;
    double spkf, npkf, thr1_f, thr2_f;
    double init_max_mwi, init_max_bp;
    bool initialized;

    // QRS / RR tracking
    int64_t last_qrs_mwi_idx;
    int64_t last_qrs_r_pos;
    double last_qrs_slope;
    int rr_hist1[8];
    int rr_hist1_len;
    int rr_hist1_ptr;
    int rr_hist2[8];
    int rr_hist2_len;
    int rr_hist2_ptr;
    int rr_avg1;
    int rr_avg2;

    // Search-back candidate queue
    pt_sb_cand_t sb_cands[PT_MAX_SB_CANDS];
    int sb_count;
} pt_detector_t;

void pt_detector_init(pt_detector_t *d);

/**
 * Process a block of causal 0.5-60 Hz filtered samples.
 * @param d          Detector state
 * @param in         Input samples (float32)
 * @param n          Number of samples in block
 * @param out_events Output buffer for detected R-peaks
 * @param max_events Capacity of out_events
 * @return           Number of R-peaks emitted in this block
 */
size_t pt_detector_process_block(
    pt_detector_t *d,
    const float *in,
    size_t n,
    pt_rpeak_event_t *out_events,
    size_t max_events
);

#ifdef __cplusplus
}
#endif

#endif // ECG_RPEAK_DETECTOR_H
