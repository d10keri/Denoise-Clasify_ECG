#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "driver/uart.h"
#include "esp_heap_caps.h"
#include "esp_private/startup_internal.h"
#include "esp_timer.h"
#include "freertos/FreeRTOS.h"
#include "freertos/task.h"

#ifdef CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG
#include "driver/usb_serial_jtag.h"
#endif

#include "dl_define.hpp"
#include "dl_model_base.hpp"
#include "dl_tool.hpp"

#include "ecg_protocol.h"
#include "m3_rr_head.h"
#include "rpeak_detector.h"
#include "rr_tracker.h"
#include "selftest_data.h"
#include "sos_filter.h"
#include "streaming_windower.h"

/* Enable FPU (CP0) and PIE (CP3) before global C++ constructors (esp-dl AttentionFloatExpLut) */
ESP_SYSTEM_INIT_FN(enable_coprocessors_before_ctors, CORE, BIT(0), 100)
{
    uint32_t cpen = 0x09;
    asm volatile("wsr %0, cpenable; rsync" : : "r"(cpen));
    return ESP_OK;
}

extern const uint8_t m3_espdl_start[] asm("_binary_m3_c_w8a16_espdl_start");
extern const uint8_t m3_espdl_end[]   asm("_binary_m3_c_w8a16_espdl_end");

struct StreamingEngine {
    ecg_sos_filter_t sos;
    pt_detector_t det;
    ecg_windower_t win;
    ecg_rr_tracker_t rrt;

    dl::Model *model = nullptr;
    uint8_t *model_buf = nullptr;
    dl::TensorBase *in_t = nullptr;
    dl::TensorBase *out_t = nullptr;
    float in_rescale = 1.0f;
    float out_scale = 1.0f;

    size_t heap_boot = 0;
    size_t heap_after_model = 0;
    size_t model_ram_bytes = 0;

    uint64_t total_samples = 0;
    uint32_t total_beats = 0;
};

static StreamingEngine g_eng;
static float g_filt_buf[ECG_PROTO_MAX_SAMPLES];
static pt_rpeak_event_t g_events[32];
static ecg_beat_window_t g_beats[32];

static void quantize_window_to_tensor(const float *src, dl::TensorBase *in_t, float rescale)
{
    if (in_t->get_dtype() == dl::DATA_TYPE_INT16) {
        int16_t *dst = (int16_t *)in_t->data;
        for (int j = 0; j < ECG_WIN_LEN; ++j) {
            int q = dl::tool::round(src[j] * rescale);
            dst[j] = (int16_t)DL_CLIP(q, DL_QUANT16_MIN, DL_QUANT16_MAX);
        }
    } else {
        int8_t *dst = (int8_t *)in_t->data;
        for (int j = 0; j < ECG_WIN_LEN; ++j) {
            int q = dl::tool::round(src[j] * rescale);
            dst[j] = (int8_t)DL_CLIP(q, DL_QUANT8_MIN, DL_QUANT8_MAX);
        }
    }
}

static void dequantize_output_logits(dl::TensorBase *out_t, float out_scale, float wave_logits[2])
{
    if (out_t->get_dtype() == dl::DATA_TYPE_INT16) {
        const int16_t *p = (const int16_t *)out_t->data;
        wave_logits[0] = (float)p[0] * out_scale;
        wave_logits[1] = (float)p[1] * out_scale;
    } else {
        const int8_t *p = (const int8_t *)out_t->data;
        wave_logits[0] = (float)p[0] * out_scale;
        wave_logits[1] = (float)p[1] * out_scale;
    }
}

static void engine_reset_state(StreamingEngine *e, int64_t settle_samples)
{
    ecg_sos_init(&e->sos, true);
    pt_detector_init(&e->det);
    ecg_windower_init(&e->win, settle_samples);
    ecg_rr_tracker_init(&e->rrt);
    e->total_samples = 0;
    e->total_beats = 0;
}

static bool engine_load_model(StreamingEngine *e)
{
    e->heap_boot = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    const size_t model_size = (size_t)(m3_espdl_end - m3_espdl_start);

    // 16-byte aligned copy for PIE SIMD zero-copy tensor access
    e->model_buf = (uint8_t *)heap_caps_aligned_alloc(16, model_size, MALLOC_CAP_8BIT);
    if (!e->model_buf) {
        printf("ERROR=model_alloc_failed size=%u\n", (unsigned int)model_size);
        return false;
    }
    memcpy(e->model_buf, m3_espdl_start, model_size);

    e->model = new dl::Model((const char *)e->model_buf, fbs::MODEL_LOCATION_IN_FLASH_RODATA);
    if (!e->model || !e->model->is_built()) {
        printf("ERROR=model_build_failed\n");
        return false;
    }

    e->in_t = e->model->get_input();
    e->out_t = e->model->get_output();
    e->in_rescale = DL_RESCALE((int)e->in_t->exponent);
    e->out_scale = DL_SCALE((int)e->out_t->exponent);

    e->heap_after_model = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
    e->model_ram_bytes = (e->heap_boot > e->heap_after_model) ? (e->heap_boot - e->heap_after_model) : 0;

    printf("MODEL_LOADED=m3_c_w8a16 seed=%d espdl_bytes=%u exp_in=%d exp_out=%d model_ram=%u heap_free=%u\n",
           M3_MODEL_SEED,
           (unsigned int)model_size,
           (int)e->in_t->exponent,
           (int)e->out_t->exponent,
           (unsigned int)e->model_ram_bytes,
           (unsigned int)e->heap_after_model);
    return true;
}

static size_t engine_process_block(
    StreamingEngine *e,
    const float *raw_block,
    size_t n,
    bool print_beats,
    int *out_rpos_arr,
    int *out_pred_arr,
    float (*out_logits_arr)[2],
    size_t max_capture,
    size_t *capture_count
)
{
    int64_t t0 = esp_timer_get_time();
    ecg_sos_process_block(&e->sos, raw_block, g_filt_buf, n);
    int64_t t1 = esp_timer_get_time();
    size_t nev = pt_detector_process_block(&e->det, g_filt_buf, n, g_events, 32);
    int64_t t2 = esp_timer_get_time();
    size_t nb = ecg_windower_push_block(&e->win, g_filt_buf, n, g_events, nev, g_beats, 32);
    int64_t t3 = esp_timer_get_time();

    const int64_t t_filt_us = t1 - t0;
    const int64_t t_det_us  = t2 - t1;
    const int64_t t_win_us  = t3 - t2;

    e->total_samples += n;

    for (size_t k = 0; k < nb; ++k) {
        float rr[3];
        float wave_logits[2] = {0.0f, 0.0f};
        float logits[2] = {0.0f, 0.0f};

        int64_t ti0 = esp_timer_get_time();
        ecg_rr_tracker_update(&e->rrt, g_beats[k].r_pos, rr);
        quantize_window_to_tensor(g_beats[k].window, e->in_t, e->in_rescale);
        e->model->run(dl::RUNTIME_MODE_SINGLE_CORE);
        dequantize_output_logits(e->out_t, e->out_scale, wave_logits);
        m3_apply_rr_head(wave_logits, rr, logits);
        int pred = m3_decide_binary(logits, M3_TH_LOGIT_DIFF_VAL_YJ);
        int64_t t_inf_us = esp_timer_get_time() - ti0;

        size_t heap_free = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
        size_t heap_min  = heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL);

        if (print_beats) {
            printf("BEAT,%u,%lld,%lld,%lld,%.5f,%.5f,%.5f,%.5f,%.5f,%d,%lld,%lld,%lld,%lld,%u,%u\n",
                   (unsigned int)e->total_beats,
                   (long long)g_beats[k].r_pos,
                   (long long)g_beats[k].detected_at,
                   (long long)g_beats[k].emitted_at,
                   rr[0], rr[1], rr[2],
                   logits[0], logits[1],
                   pred,
                   (long long)t_filt_us,
                   (long long)t_det_us,
                   (long long)t_win_us,
                   (long long)t_inf_us,
                   (unsigned int)heap_free,
                   (unsigned int)heap_min);
        }

        if (capture_count && *capture_count < max_capture) {
            size_t idx = *capture_count;
            if (out_rpos_arr) out_rpos_arr[idx] = (int)g_beats[k].r_pos;
            if (out_pred_arr) out_pred_arr[idx] = pred;
            if (out_logits_arr) {
                out_logits_arr[idx][0] = logits[0];
                out_logits_arr[idx][1] = logits[1];
            }
            (*capture_count)++;
        }

        e->total_beats++;
    }
    if (print_beats) {
        printf("BLOCK,%u,%lld,%lld,%lld\n", (unsigned)n, (long long)t_filt_us,
               (long long)t_det_us, (long long)t_win_us);
    }
    return nb;
}

static bool run_builtin_selftest(StreamingEngine *e)
{
    printf("\n--- RUNNING BUILT-IN M3 STREAMING SELFTEST (MIT-BIH Rec %d, %d samples) ---\n",
           SELFTEST_REC_ID, SELFTEST_NUM_SAMPLES);
    engine_reset_state(e, SELFTEST_SETTLE_SAMPLES);

    int got_rpos[64];
    int got_pred[64];
    float got_logits[64][2];
    size_t cap_cnt = 0;

    int64_t t_start = esp_timer_get_time();
    const size_t bs = 360;
    for (size_t s = 0; s < SELFTEST_NUM_SAMPLES; s += bs) {
        size_t chunk = (s + bs <= SELFTEST_NUM_SAMPLES) ? bs : (SELFTEST_NUM_SAMPLES - s);
        engine_process_block(e, &SELFTEST_RAW[s], chunk, true, got_rpos, got_pred, got_logits, 64, &cap_cnt);
    }
    int64_t total_us = esp_timer_get_time() - t_start;

    int r_match = 0;
    int pred_match = 0;
    float max_logit_diff = 0.0f;
    size_t n_cmp = (cap_cnt < SELFTEST_EXPECTED_BEATS) ? cap_cnt : SELFTEST_EXPECTED_BEATS;
    for (size_t i = 0; i < n_cmp; ++i) {
        if (abs(got_rpos[i] - SELFTEST_REF_RPOS[i]) <= 1) r_match++;
        if (got_pred[i] == SELFTEST_REF_PRED[i]) pred_match++;
        float d0 = fabsf(got_logits[i][0] - SELFTEST_REF_LOGITS[i][0]);
        float d1 = fabsf(got_logits[i][1] - SELFTEST_REF_LOGITS[i][1]);
        if (d0 > max_logit_diff) max_logit_diff = d0;
        if (d1 > max_logit_diff) max_logit_diff = d1;
    }

    bool pass = (cap_cnt == SELFTEST_EXPECTED_BEATS) &&
                (r_match == SELFTEST_EXPECTED_BEATS) &&
                (pred_match == SELFTEST_EXPECTED_BEATS) &&
                (max_logit_diff < 0.05f) &&
                (e->win.dropped_underflow == 0) &&
                (e->win.dropped_queue_full == 0);

    size_t heap_min = heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL);
    printf("SELFTEST_SUMMARY beats=%u/%d r_match=%d/%d pred_match=%d/%d max_logit_diff=%.5f total_us=%lld heap_min=%u drop=%u/%u\n",
           (unsigned int)cap_cnt, SELFTEST_EXPECTED_BEATS,
           r_match, SELFTEST_EXPECTED_BEATS,
           pred_match, SELFTEST_EXPECTED_BEATS,
           max_logit_diff, (long long)total_us, (unsigned int)heap_min,
           (unsigned int)e->win.dropped_underflow, (unsigned int)e->win.dropped_queue_full);
    printf("SELFTEST_RESULT=%s\n", pass ? "PASS" : "FAIL");
    fflush(stdout);
    return pass;
}

static void init_serial_rx(void)
{
#ifdef CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG
    usb_serial_jtag_driver_config_t cfg = USB_SERIAL_JTAG_DRIVER_CONFIG_DEFAULT();
    cfg.rx_buffer_size = 8192;
    cfg.tx_buffer_size = 4096;
    usb_serial_jtag_driver_install(&cfg);
#else
    fflush(stdout);
    uart_wait_tx_idle_polling(UART_NUM_0);
    uart_config_t ucfg = {};
#ifdef CONFIG_ESP_CONSOLE_UART_BAUDRATE
    ucfg.baud_rate = CONFIG_ESP_CONSOLE_UART_BAUDRATE;
#else
    ucfg.baud_rate = 115200;
#endif
    ucfg.data_bits = UART_DATA_8_BITS;
    ucfg.parity    = UART_PARITY_DISABLE;
    ucfg.stop_bits = UART_STOP_BITS_1;
    ucfg.flow_ctrl = UART_HW_FLOWCTRL_DISABLE;
    ucfg.source_clk = UART_SCLK_DEFAULT;
    uart_driver_install(UART_NUM_0, 8192, 0, 0, NULL, 0);
    uart_param_config(UART_NUM_0, &ucfg);
#endif
}

static int read_serial_bytes(uint8_t *buf, size_t max_len, TickType_t timeout_ticks)
{
#ifdef CONFIG_ESP_CONSOLE_USB_SERIAL_JTAG
    return usb_serial_jtag_read_bytes(buf, max_len, timeout_ticks);
#else
    return uart_read_bytes(UART_NUM_0, buf, max_len, timeout_ticks);
#endif
}

extern "C" void app_main(void)
{
    uint32_t cpen = 0x09;
    asm volatile("wsr %0, cpenable; rsync" : : "r"(cpen));

#ifndef DL_QEMU_AVOID_ST_QACC
#define DL_QEMU_AVOID_ST_QACC 0
#endif
#ifndef DL_QEMU_GEMM_SCALAR_FALLBACK
#define DL_QEMU_GEMM_SCALAR_FALLBACK 0
#endif
#ifndef ECG_BOOT_SELFTEST_EXIT
#define ECG_BOOT_SELFTEST_EXIT 0
#endif

    printf("\n====================================================================\n");
    printf("ECG M3 STREAMING FIRMWARE (ESP32-S3 | SOS + Pan-Tompkins + M3_RR)\n");
    printf("Build flags: QEMU_AVOID_ST_QACC=%d, QEMU_GEMM_FALLBACK=%d, SOS_F64=%d\n",
           DL_QEMU_AVOID_ST_QACC, DL_QEMU_GEMM_SCALAR_FALLBACK, ECG_SOS_DOUBLE_STATE);
    printf("====================================================================\n");

    if (!engine_load_model(&g_eng)) {
        printf("FATAL=model_load_failed\n");
        return;
    }

    if (!run_builtin_selftest(&g_eng)) {
        printf("FATAL=selftest_failed\n");
        fflush(stdout);
        return;
    }

#if ECG_BOOT_SELFTEST_EXIT
    printf("ECG_STREAMING_QEMU_PREFLIGHT_DONE\n");
    fflush(stdout);
    return;
#endif

    // Reset state cleanly before entering interactive PC UART replay loop
    engine_reset_state(&g_eng, SELFTEST_SETTLE_SAMPLES);
    init_serial_rx();

    ecg_proto_parser_t parser;
    ecg_proto_parser_init(&parser);
    static ecg_proto_frame_t frame;
    static uint8_t rx_buf[512];

    printf("READY_FOR_UART_REPLAY\n");
    fflush(stdout);

    while (true) {
        int nread = read_serial_bytes(rx_buf, sizeof(rx_buf), pdMS_TO_TICKS(50));
        if (nread <= 0) {
            continue;
        }
        for (int i = 0; i < nread; ++i) {
            if (!ecg_proto_feed_byte(&parser, rx_buf[i], &frame)) {
                continue;
            }
            switch (frame.cmd) {
                case ECG_CMD_PING:
                    printf("PONG,%u\n", (unsigned int)frame.seq);
                    fflush(stdout);
                    break;

                case ECG_CMD_RESET: {
                    int64_t settle = (frame.n_samples >= 1) ? (int64_t)frame.samples[0] : 0;
                    engine_reset_state(&g_eng, settle);
                    printf("ACK,%u,0\n", (unsigned int)frame.seq);
                    fflush(stdout);
                    break;
                }

                case ECG_CMD_BLOCK: {
                    size_t nb = engine_process_block(
                        &g_eng, frame.samples, frame.n_samples, true,
                        nullptr, nullptr, nullptr, 0, nullptr
                    );
                    printf("ACK,%u,%u\n", (unsigned int)frame.seq, (unsigned int)nb);
                    fflush(stdout);
                    break;
                }

                case ECG_CMD_STATS: {
                    size_t hf = heap_caps_get_free_size(MALLOC_CAP_INTERNAL);
                    size_t hm = heap_caps_get_minimum_free_size(MALLOC_CAP_INTERNAL);
                    size_t peak_used = (g_eng.heap_boot > hm) ? (g_eng.heap_boot - hm) : 0;
                    printf("STATS,beats=%u,samples=%llu,frames_ok=%u,crc_err=%u,drop_uf=%u,drop_qf=%u,heap_boot=%u,heap_free=%u,heap_min=%u,peak_sram=%u,model_ram=%u\n",
                           (unsigned int)g_eng.total_beats,
                           (unsigned long long)g_eng.total_samples,
                           (unsigned int)parser.frames_ok,
                           (unsigned int)parser.frames_crc_err,
                           (unsigned int)g_eng.win.dropped_underflow,
                           (unsigned int)g_eng.win.dropped_queue_full,
                           (unsigned int)g_eng.heap_boot,
                           (unsigned int)hf,
                           (unsigned int)hm,
                           (unsigned int)peak_used,
                           (unsigned int)g_eng.model_ram_bytes);
                    fflush(stdout);
                    break;
                }

                case ECG_CMD_SELFTEST:
                    run_builtin_selftest(&g_eng);
                    printf("ACK,%u,0\n", (unsigned int)frame.seq);
                    fflush(stdout);
                    break;

                default:
                    printf("ERR_CMD,%u,%u\n", (unsigned int)frame.seq, (unsigned int)frame.cmd);
                    fflush(stdout);
                    break;
            }
        }
    }
}
