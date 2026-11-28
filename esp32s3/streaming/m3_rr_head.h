#ifndef ECG_M3_RR_HEAD_H
#define ECG_M3_RR_HEAD_H

// M3 (CNN1DBinaryDSRR, Seed 44 selected by best VAL AUROC=0.8917)
// Algebraic RR head: logits[c] = wave_logits[c] + sum_{j=0..2} M3_W_RR[c][j] * rr[j]
#define M3_MODEL_SEED 44
#define M3_TH_PROB_VAL_YJ 0.720000f
#define M3_TH_LOGIT_DIFF_VAL_YJ 0.94446161f
#define M3_TH_PROB_VAL_SPEC85 0.980000f
#define M3_TH_LOGIT_DIFF_VAL_SPEC85 3.89182030f

static const float M3_W_RR[2][3] = {
    {5.6892031431e-01f, 9.3064182997e-01f, 8.3456254005e-01f},
    {-6.1248475313e-01f, -8.9991080761e-01f, -7.2688752413e-01f},
};

static inline void m3_apply_rr_head(const float wave_logits[2], const float rr[3], float out_logits[2]) {
    out_logits[0] = wave_logits[0] + M3_W_RR[0][0] * rr[0] + M3_W_RR[0][1] * rr[1] + M3_W_RR[0][2] * rr[2];
    out_logits[1] = wave_logits[1] + M3_W_RR[1][0] * rr[0] + M3_W_RR[1][1] * rr[1] + M3_W_RR[1][2] * rr[2];
}

static inline int m3_decide_binary(const float logits[2], float logit_diff_th) {
    return ((logits[1] - logits[0]) >= logit_diff_th) ? 1 : 0;
}

#endif // ECG_M3_RR_HEAD_H
