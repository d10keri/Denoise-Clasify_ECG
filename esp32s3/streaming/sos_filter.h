#ifndef ECG_SOS_FILTER_H
#define ECG_SOS_FILTER_H

#include <stdbool.h>
#include <stddef.h>
#include "sos_filter_coeffs.h"

#ifdef __cplusplus
extern "C" {
#endif

// Define ECG_SOS_DOUBLE_STATE=1 to keep biquad delay states in float64 (double)
// while keeping sample I/O in float32, if float32 state shows drift at low cutoff (0.5 Hz / 360 Hz).
#ifndef ECG_SOS_DOUBLE_STATE
#define ECG_SOS_DOUBLE_STATE 0
#endif

#if ECG_SOS_DOUBLE_STATE
typedef double ecg_sos_state_t;
#else
typedef float ecg_sos_state_t;
#endif

typedef struct {
    ecg_sos_state_t z[ECG_SOS_NUM_SECTIONS][2];
    bool initialized;
    bool step_init;
} ecg_sos_filter_t;

/**
 * Initialize filter struct.
 * @param f          Filter instance
 * @param step_init  true -> initialize state with sosfilt_zi * x[0] on first sample;
 *                   false -> initialize state with zeros.
 */
void ecg_sos_init(ecg_sos_filter_t *f, bool step_init);

/**
 * Reset filter state using an explicit initial sample (optional).
 */
void ecg_sos_reset_with_sample(ecg_sos_filter_t *f, float x0);

/**
 * Process a single sample using Direct Form II Transposed biquad cascade.
 */
float ecg_sos_process_sample(ecg_sos_filter_t *f, float x);

/**
 * Process a block of samples in-place or out-of-place (in and out may alias).
 * State is preserved across consecutive blocks.
 */
void ecg_sos_process_block(ecg_sos_filter_t *f, const float *in, float *out, size_t n);

#ifdef __cplusplus
}
#endif

#endif // ECG_SOS_FILTER_H
