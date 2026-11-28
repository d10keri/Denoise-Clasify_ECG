#ifndef ECG_STREAMING_WINDOWER_H
#define ECG_STREAMING_WINDOWER_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "rpeak_detector.h"

#ifdef __cplusplus
extern "C" {
#endif

#define ECG_WIN_BEFORE_R      99
#define ECG_WIN_AFTER_R       161
#define ECG_WIN_LEN           (ECG_WIN_BEFORE_R + ECG_WIN_AFTER_R)  // 260
#define ECG_RING_BUF_LEN      1024  // >= 691 samples (99 + 368 max search-back + 161 + 10%); power-of-2
#define ECG_RING_BUF_MASK     (ECG_RING_BUF_LEN - 1)
#define ECG_PENDING_QUEUE_LEN 16    // handles multiple overlapping beats even at >250 BPM
#define ECG_ZSCORE_EPS        1e-8f

typedef struct {
    int64_t r_pos;
    int64_t detected_at;
    int64_t emitted_at;
    float window[ECG_WIN_LEN];
} ecg_beat_window_t;

typedef struct {
    float ring[ECG_RING_BUF_LEN];
    int64_t total_samples;
    int64_t settle_samples;

    pt_rpeak_event_t pending[ECG_PENDING_QUEUE_LEN];
    int pend_head;
    int pend_count;

    uint32_t dropped_underflow;
    uint32_t dropped_queue_full;
} ecg_windower_t;

void ecg_windower_init(ecg_windower_t *w, int64_t settle_samples);

/**
 * Push a filtered block [start_sample, start_sample + n) and newly detected R-peak events.
 * Emits all beats whose `r_pos + ECG_WIN_AFTER_R <= total_samples` with per-beat Z-score.
 * @return Number of completed beat windows written to `out_beats`.
 */
size_t ecg_windower_push_block(
    ecg_windower_t *w,
    const float *filtered_block,
    size_t n,
    const pt_rpeak_event_t *new_events,
    size_t n_events,
    ecg_beat_window_t *out_beats,
    size_t max_beats
);

#ifdef __cplusplus
}
#endif

#endif // ECG_STREAMING_WINDOWER_H
