#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#include "ecg_protocol.h"
#include "rpeak_detector.h"
#include "rr_tracker.h"
#include "sos_filter.h"
#include "streaming_windower.h"

// Host dry-run simulator speaking the EXACT same binary-in / CSV-out protocol as esp32s3/ecg_streaming/main/main.cpp
// (outputs placeholder wave_logits=0 + RR head so esp32_replay.py --dry-run tests 100% of framing, CRC, ACK, CSV & 200 BPM).
#include "m3_rr_head.h"

static inline long long now_us(void) {
    return (long long)((double)clock() * 1000000.0 / (double)CLOCKS_PER_SEC);
}

int main(void) {
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    ecg_sos_filter_t sos;
    pt_detector_t det;
    ecg_windower_t win;
    ecg_rr_tracker_t rrt;
    ecg_proto_parser_t parser;
    ecg_proto_frame_t frame;

    ecg_sos_init(&sos, true);
    pt_detector_init(&det);
    ecg_windower_init(&win, 0);
    ecg_rr_tracker_init(&rrt);
    ecg_proto_parser_init(&parser);

    float filt_buf[ECG_PROTO_MAX_SAMPLES];
    pt_rpeak_event_t evs[32];
    ecg_beat_window_t beats[32];
    uint64_t total_samples = 0;
    uint32_t total_beats = 0;

    printf("READY_FOR_UART_REPLAY\n");
    fflush(stdout);

    int ch;
    while ((ch = getchar()) != EOF) {
        if (!ecg_proto_feed_byte(&parser, (uint8_t)ch, &frame)) continue;
        if (frame.cmd == ECG_CMD_PING) {
            printf("PONG,%u\n", (unsigned int)frame.seq);
            fflush(stdout);
        } else if (frame.cmd == ECG_CMD_RESET) {
            int64_t settle = (frame.n_samples >= 1) ? (int64_t)frame.samples[0] : 0;
            ecg_sos_init(&sos, true);
            pt_detector_init(&det);
            ecg_windower_init(&win, settle);
            ecg_rr_tracker_init(&rrt);
            total_samples = 0;
            total_beats = 0;
            printf("ACK,%u,0\n", (unsigned int)frame.seq);
            fflush(stdout);
        } else if (frame.cmd == ECG_CMD_BLOCK) {
            long long t0 = now_us();
            ecg_sos_process_block(&sos, frame.samples, filt_buf, frame.n_samples);
            long long t1 = now_us();
            size_t nev = pt_detector_process_block(&det, filt_buf, frame.n_samples, evs, 32);
            long long t2 = now_us();
            size_t nb = ecg_windower_push_block(&win, filt_buf, frame.n_samples, evs, nev, beats, 32);
            long long t3 = now_us();
            total_samples += frame.n_samples;
            for (size_t k = 0; k < nb; ++k) {
                float rr[3], wave_l[2] = {0.0f, 0.0f}, logits[2];
                ecg_rr_tracker_update(&rrt, beats[k].r_pos, rr);
                m3_apply_rr_head(wave_l, rr, logits);
                int pred = m3_decide_binary(logits, M3_TH_LOGIT_DIFF_VAL_YJ);
                printf("BEAT,%u,%lld,%lld,%lld,%.5f,%.5f,%.5f,%.5f,%.5f,%d,%lld,%lld,%lld,%lld,%u,%u\n",
                       (unsigned int)total_beats++,
                       (long long)beats[k].r_pos,
                       (long long)beats[k].detected_at,
                       (long long)beats[k].emitted_at,
                       rr[0], rr[1], rr[2],
                       logits[0], logits[1], pred,
                       t1 - t0, t2 - t1, t3 - t2, 100LL,
                       250000U, 240000U);
            }
            printf("BLOCK,%u,%lld,%lld,%lld\n", (unsigned)frame.n_samples, t1-t0, t2-t1, t3-t2);
            printf("ACK,%u,%u\n", (unsigned int)frame.seq, (unsigned int)nb);
            fflush(stdout);
        } else if (frame.cmd == ECG_CMD_STATS) {
            printf("STATS,beats=%u,samples=%llu,frames_ok=%u,crc_err=%u,drop_uf=%u,drop_qf=%u,heap_boot=300000,heap_free=250000,heap_min=240000,peak_sram=60000,model_ram=52000\n",
                   (unsigned int)total_beats, (unsigned long long)total_samples,
                   parser.frames_ok, parser.frames_crc_err,
                   win.dropped_underflow, win.dropped_queue_full);
            fflush(stdout);
        }
    }
    return 0;
}
