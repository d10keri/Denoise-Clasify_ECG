#ifndef ECG_PROTOCOL_H
#define ECG_PROTOCOL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Framed binary UART protocol: PC -> ESP32-S3
// Layout (little-endian):
//   [0xAA][0x55][cmd:u8][seq:u16][n_samples:u16][payload: float32 * n_samples][crc16:u16]
// CRC16-CCITT (poly=0x1021, init=0xFFFF) covers bytes [cmd .. end of payload].
#define ECG_PROTO_SYNC0       0xAA
#define ECG_PROTO_SYNC1       0x55
#define ECG_PROTO_HEADER_LEN  7
#define ECG_PROTO_MAX_SAMPLES 512

typedef enum {
    ECG_CMD_RESET    = 0x01,  // Reset filter, detector, windower, RR tracker, stats
    ECG_CMD_BLOCK    = 0x02,  // Feed n_samples float32 raw ECG (mV, 360 Hz)
    ECG_CMD_STATS    = 0x03,  // Print summary stats (heap_min, dropped counts, total beats)
    ECG_CMD_SELFTEST = 0x04,  // Run built-in embedded ECG self-test
    ECG_CMD_PING     = 0x05   // Respond with PONG
} ecg_proto_cmd_t;

typedef struct {
    uint8_t cmd;
    uint16_t seq;
    uint16_t n_samples;
    float samples[ECG_PROTO_MAX_SAMPLES];
} ecg_proto_frame_t;

typedef enum {
    PROTO_ST_SYNC0 = 0,
    PROTO_ST_SYNC1,
    PROTO_ST_HEADER,
    PROTO_ST_PAYLOAD,
    PROTO_ST_CRC0,
    PROTO_ST_CRC1
} ecg_proto_state_t;

typedef struct {
    ecg_proto_state_t state;
    uint8_t hdr_buf[5];   // cmd, seq_lo, seq_hi, n_lo, n_hi
    size_t hdr_pos;
    uint16_t payload_bytes;
    size_t payload_pos;
    uint8_t payload_raw[ECG_PROTO_MAX_SAMPLES * sizeof(float)];
    uint16_t crc_rx;
    uint32_t frames_ok;
    uint32_t frames_crc_err;
    uint32_t frames_len_err;
} ecg_proto_parser_t;

uint16_t ecg_crc16_ccitt(const uint8_t *data, size_t len);
void ecg_proto_parser_init(ecg_proto_parser_t *p);

/**
 * Feed one byte into the frame parser.
 * @return true when a complete, CRC-verified frame is ready in `out_frame`.
 */
bool ecg_proto_feed_byte(ecg_proto_parser_t *p, uint8_t byte, ecg_proto_frame_t *out_frame);

/**
 * Encode a frame into `out_buf` (must hold at least 9 + 4 * n_samples bytes).
 * @return Total encoded byte length, or 0 on error.
 */
size_t ecg_proto_encode_frame(
    uint8_t cmd,
    uint16_t seq,
    const float *samples,
    uint16_t n_samples,
    uint8_t *out_buf,
    size_t out_cap
);

#ifdef __cplusplus
}
#endif

#endif // ECG_PROTOCOL_H
