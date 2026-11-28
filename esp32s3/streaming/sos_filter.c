#include "sos_filter.h"

#if ECG_SOS_DOUBLE_STATE
#define ECG_SOS_COEFFS  ECG_SOS_COEFFS_F64
#define ECG_SOS_ZI_UNIT ECG_SOS_ZI_UNIT_F64
#else
#define ECG_SOS_COEFFS  ECG_SOS_COEFFS_F32
#define ECG_SOS_ZI_UNIT ECG_SOS_ZI_UNIT_F32
#endif

void ecg_sos_init(ecg_sos_filter_t *f, bool step_init) {
    for (int s = 0; s < ECG_SOS_NUM_SECTIONS; ++s) {
        f->z[s][0] = (ecg_sos_state_t)0.0;
        f->z[s][1] = (ecg_sos_state_t)0.0;
    }
    f->step_init = step_init;
    f->initialized = !step_init;
}

void ecg_sos_reset_with_sample(ecg_sos_filter_t *f, float x0) {
    if (f->step_init) {
        ecg_sos_state_t x0s = (ecg_sos_state_t)x0;
        for (int s = 0; s < ECG_SOS_NUM_SECTIONS; ++s) {
            f->z[s][0] = (ecg_sos_state_t)ECG_SOS_ZI_UNIT[s][0] * x0s;
            f->z[s][1] = (ecg_sos_state_t)ECG_SOS_ZI_UNIT[s][1] * x0s;
        }
    } else {
        for (int s = 0; s < ECG_SOS_NUM_SECTIONS; ++s) {
            f->z[s][0] = (ecg_sos_state_t)0.0;
            f->z[s][1] = (ecg_sos_state_t)0.0;
        }
    }
    f->initialized = true;
}

float ecg_sos_process_sample(ecg_sos_filter_t *f, float x) {
    if (!f->initialized) {
        ecg_sos_reset_with_sample(f, x);
    }

    ecg_sos_state_t val = (ecg_sos_state_t)x;
    for (int s = 0; s < ECG_SOS_NUM_SECTIONS; ++s) {
        const ecg_sos_state_t b0 = (ecg_sos_state_t)ECG_SOS_COEFFS[s][0];
        const ecg_sos_state_t b1 = (ecg_sos_state_t)ECG_SOS_COEFFS[s][1];
        const ecg_sos_state_t b2 = (ecg_sos_state_t)ECG_SOS_COEFFS[s][2];
        const ecg_sos_state_t a1 = (ecg_sos_state_t)ECG_SOS_COEFFS[s][3];
        const ecg_sos_state_t a2 = (ecg_sos_state_t)ECG_SOS_COEFFS[s][4];

        // Direct Form II Transposed (matches scipy.signal.sosfilt)
        const ecg_sos_state_t y = b0 * val + f->z[s][0];
        f->z[s][0] = b1 * val - a1 * y + f->z[s][1];
        f->z[s][1] = b2 * val - a2 * y;
        val = y;
    }
    return (float)val;
}

void ecg_sos_process_block(ecg_sos_filter_t *f, const float *in, float *out, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        out[i] = ecg_sos_process_sample(f, in[i]);
    }
}
