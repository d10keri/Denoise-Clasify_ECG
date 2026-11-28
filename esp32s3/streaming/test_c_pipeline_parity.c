#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sos_filter.h"
#include "rpeak_detector.h"
#include "streaming_windower.h"
#include "rr_tracker.h"
#include "ecg_protocol.h"

// Full C99 streaming DSP parity + protocol + 200 BPM stress test harness.
// Mode 1 (pipeline): test_c_pipeline_parity pipeline <raw_f32.bin> <out_meta_i64.bin> <out_win_f32.bin> <out_rr_f32.bin> <block_size> <settle_samples>
// Mode 2 (proto):    test_c_pipeline_parity proto
static int run_protocol_selftest(void) {
    float payload[16];
    for (int i = 0; i < 16; ++i) payload[i] = (float)i * 0.125f - 1.0f;

    uint8_t buf[256];
    size_t len = ecg_proto_encode_frame(ECG_CMD_BLOCK, 42, payload, 16, buf, sizeof(buf));
    if (len != 2 + 5 + 64 + 2) {
        fprintf(stderr, "Bad encoded len: %zu\n", len);
        return 1;
    }

    ecg_proto_parser_t parser;
    ecg_proto_parser_init(&parser);
    ecg_proto_frame_t frame;
    bool got = false;
    // Feed leading garbage bytes + valid frame
    uint8_t garbage[4] = {0x00, 0xAA, 0x11, 0xFF};
    for (int i = 0; i < 4; ++i) ecg_proto_feed_byte(&parser, garbage[i], &frame);
    for (size_t i = 0; i < len; ++i) {
        if (ecg_proto_feed_byte(&parser, buf[i], &frame)) got = true;
    }
    if (!got || frame.cmd != ECG_CMD_BLOCK || frame.seq != 42 || frame.n_samples != 16) {
        fprintf(stderr, "Decode mismatch!\n");
        return 2;
    }
    for (int i = 0; i < 16; ++i) {
        if (fabsf(frame.samples[i] - payload[i]) > 1e-7f) {
            fprintf(stderr, "Payload mismatch at %d\n", i);
            return 3;
        }
    }

    // Corrupt 1 bit and ensure rejection
    buf[10] ^= 0x01;
    got = false;
    for (size_t i = 0; i < len; ++i) {
        if (ecg_proto_feed_byte(&parser, buf[i], &frame)) got = true;
    }
    if (got || parser.frames_crc_err != 1) {
        fprintf(stderr, "Corrupted frame was NOT rejected!\n");
        return 4;
    }

    printf("PROTO_TEST=PASS frames_ok=%u crc_err=%u\n", parser.frames_ok, parser.frames_crc_err);
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 2 && strcmp(argv[1], "proto") == 0) {
        return run_protocol_selftest();
    }
    if (argc < 8 || strcmp(argv[1], "pipeline") != 0) {
        fprintf(stderr, "Usage: %s pipeline <raw.bin> <meta.bin> <win.bin> <rr.bin> <block_size> <settle>\n", argv[0]);
        return 1;
    }

    const char *raw_path = argv[2];
    const char *meta_path = argv[3];
    const char *win_path = argv[4];
    const char *rr_path = argv[5];
    size_t block_size = (size_t)strtoull(argv[6], NULL, 10);
    int64_t settle = (int64_t)strtoll(argv[7], NULL, 10);
    if (block_size == 0) block_size = 360;

    FILE *fin = fopen(raw_path, "rb");
    FILE *fmeta = fopen(meta_path, "wb");
    FILE *fwin = fopen(win_path, "wb");
    FILE *frr = fopen(rr_path, "wb");
    if (!fin || !fmeta || !fwin || !frr) {
        fprintf(stderr, "Failed to open files.\n");
        return 2;
    }

    float *in_buf = (float *)malloc(block_size * sizeof(float));
    float *filt_buf = (float *)malloc(block_size * sizeof(float));
    pt_rpeak_event_t evs[64];
    ecg_beat_window_t beats[64];

    ecg_sos_filter_t sos;
    pt_detector_t det;
    ecg_windower_t win;
    ecg_rr_tracker_t rrt;

    ecg_sos_init(&sos, true);
    pt_detector_init(&det);
    ecg_windower_init(&win, settle);
    ecg_rr_tracker_init(&rrt);

    size_t nread = 0;
    size_t total_beats = 0;
    while ((nread = fread(in_buf, sizeof(float), block_size, fin)) > 0) {
        ecg_sos_process_block(&sos, in_buf, filt_buf, nread);
        size_t nev = pt_detector_process_block(&det, filt_buf, nread, evs, 64);
        size_t nb = ecg_windower_push_block(&win, filt_buf, nread, evs, nev, beats, 64);
        for (size_t k = 0; k < nb; ++k) {
            float rr[3];
            ecg_rr_tracker_update(&rrt, beats[k].r_pos, rr);
            int64_t m[3] = {beats[k].r_pos, beats[k].detected_at, beats[k].emitted_at};
            fwrite(m, sizeof(int64_t), 3, fmeta);
            fwrite(beats[k].window, sizeof(float), ECG_WIN_LEN, fwin);
            fwrite(rr, sizeof(float), 3, frr);
            total_beats++;
        }
    }

    printf("beats=%zu dropped_underflow=%u dropped_queue_full=%u\n",
           total_beats, win.dropped_underflow, win.dropped_queue_full);

    free(in_buf);
    free(filt_buf);
    fclose(fin);
    fclose(fmeta);
    fclose(fwin);
    fclose(frr);
    return 0;
}
