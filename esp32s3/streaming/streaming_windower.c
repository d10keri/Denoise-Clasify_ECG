#include "streaming_windower.h"
#include <math.h>
#include <string.h>

void ecg_windower_init(ecg_windower_t *w, int64_t settle_samples) {
    memset(w, 0, sizeof(*w));
    w->settle_samples = settle_samples;
}

static void ecg_zscore_window(const float *ring, int64_t win_start, float out[ECG_WIN_LEN]) {
    double sum = 0.0;
    for (int i = 0; i < ECG_WIN_LEN; ++i) {
        double v = (double)ring[(size_t)((win_start + i) & ECG_RING_BUF_MASK)];
        sum += v;
    }
    double mean = sum / (double)ECG_WIN_LEN;

    double var_sum = 0.0;
    for (int i = 0; i < ECG_WIN_LEN; ++i) {
        double d = (double)ring[(size_t)((win_start + i) & ECG_RING_BUF_MASK)] - mean;
        var_sum += d * d;
    }
    double denom = sqrt(var_sum / (double)ECG_WIN_LEN) + (double)ECG_ZSCORE_EPS;
    double inv_denom = 1.0 / denom;

    for (int i = 0; i < ECG_WIN_LEN; ++i) {
        double v = (double)ring[(size_t)((win_start + i) & ECG_RING_BUF_MASK)];
        out[i] = (float)((v - mean) * inv_denom);
    }
}

size_t ecg_windower_push_block(
    ecg_windower_t *w,
    const float *filtered_block,
    size_t n,
    const pt_rpeak_event_t *new_events,
    size_t n_events,
    ecg_beat_window_t *out_beats,
    size_t max_beats
) {
    // 1. Append filtered samples into circular ring buffer
    for (size_t i = 0; i < n; ++i) {
        w->ring[(size_t)(w->total_samples & ECG_RING_BUF_MASK)] = filtered_block[i];
        w->total_samples++;
    }

    // 2. Enqueue new R-peak events (dropping beats before boundary or settling zone)
    for (size_t k = 0; k < n_events; ++k) {
        pt_rpeak_event_t ev = new_events[k];
        if (ev.r_pos - ECG_WIN_BEFORE_R < 0 || ev.r_pos < w->settle_samples) {
            continue;
        }
        if (w->pend_count >= ECG_PENDING_QUEUE_LEN) {
            w->dropped_queue_full++;
            continue;
        }
        int tail = (w->pend_head + w->pend_count) % ECG_PENDING_QUEUE_LEN;
        w->pending[tail] = ev;
        w->pend_count++;
    }

    // 3. Drain all ready beats in chronological order
    size_t emitted = 0;
    int64_t oldest_in_ring = w->total_samples - ECG_RING_BUF_LEN;
    if (oldest_in_ring < 0) oldest_in_ring = 0;

    int remaining = w->pend_count;
    int new_head = w->pend_head;
    int keep_count = 0;
    pt_rpeak_event_t kept[ECG_PENDING_QUEUE_LEN];

    for (int i = 0; i < remaining; ++i) {
        pt_rpeak_event_t ev = w->pending[(new_head + i) % ECG_PENDING_QUEUE_LEN];
        int64_t win_start = ev.r_pos - ECG_WIN_BEFORE_R;
        int64_t win_end = ev.r_pos + ECG_WIN_AFTER_R;

        if (win_start < oldest_in_ring) {
            w->dropped_underflow++;
            continue;
        }
        if (win_end <= w->total_samples) {
            if (emitted < max_beats) {
                out_beats[emitted].r_pos = ev.r_pos;
                out_beats[emitted].detected_at = ev.detected_at;
                out_beats[emitted].emitted_at = win_end;
                ecg_zscore_window(w->ring, win_start, out_beats[emitted].window);
                emitted++;
            }
        } else {
            kept[keep_count++] = ev;
        }
    }

    w->pend_head = 0;
    w->pend_count = keep_count;
    for (int i = 0; i < keep_count; ++i) {
        w->pending[i] = kept[i];
    }

    return emitted;
}
