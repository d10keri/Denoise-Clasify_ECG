#include "ecg_protocol.h"
#include <string.h>

uint16_t ecg_crc16_ccitt(const uint8_t *data, size_t len) {
    uint16_t crc = 0xFFFF;
    for (size_t i = 0; i < len; ++i) {
        crc ^= (uint16_t)data[i] << 8;
        for (int b = 0; b < 8; ++b) {
            if (crc & 0x8000) {
                crc = (uint16_t)((crc << 1) ^ 0x1021);
            } else {
                crc = (uint16_t)(crc << 1);
            }
        }
    }
    return crc;
}

void ecg_proto_parser_init(ecg_proto_parser_t *p) {
    memset(p, 0, sizeof(*p));
    p->state = PROTO_ST_SYNC0;
}

bool ecg_proto_feed_byte(ecg_proto_parser_t *p, uint8_t byte, ecg_proto_frame_t *out_frame) {
    switch (p->state) {
        case PROTO_ST_SYNC0:
            if (byte == ECG_PROTO_SYNC0) {
                p->state = PROTO_ST_SYNC1;
            }
            return false;

        case PROTO_ST_SYNC1:
            if (byte == ECG_PROTO_SYNC1) {
                p->hdr_pos = 0;
                p->state = PROTO_ST_HEADER;
            } else if (byte != ECG_PROTO_SYNC0) {
                p->state = PROTO_ST_SYNC0;
            }
            return false;

        case PROTO_ST_HEADER:
            p->hdr_buf[p->hdr_pos++] = byte;
            if (p->hdr_pos == 5) {
                uint16_t n_samp = (uint16_t)p->hdr_buf[3] | ((uint16_t)p->hdr_buf[4] << 8);
                if (n_samp > ECG_PROTO_MAX_SAMPLES) {
                    p->frames_len_err++;
                    p->state = PROTO_ST_SYNC0;
                    return false;
                }
                p->payload_bytes = (uint16_t)(n_samp * sizeof(float));
                p->payload_pos = 0;
                p->state = (p->payload_bytes > 0) ? PROTO_ST_PAYLOAD : PROTO_ST_CRC0;
            }
            return false;

        case PROTO_ST_PAYLOAD:
            p->payload_raw[p->payload_pos++] = byte;
            if (p->payload_pos >= p->payload_bytes) {
                p->state = PROTO_ST_CRC0;
            }
            return false;

        case PROTO_ST_CRC0:
            p->crc_rx = (uint16_t)byte;
            p->state = PROTO_ST_CRC1;
            return false;

        case PROTO_ST_CRC1: {
            p->crc_rx |= ((uint16_t)byte << 8);
            p->state = PROTO_ST_SYNC0;

            // Compute CRC over hdr_buf[0..4] + payload_raw[0..payload_bytes-1]
            uint16_t crc = 0xFFFF;
            for (size_t i = 0; i < 5; ++i) {
                crc ^= (uint16_t)p->hdr_buf[i] << 8;
                for (int b = 0; b < 8; ++b) {
                    crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
                }
            }
            for (size_t i = 0; i < p->payload_bytes; ++i) {
                crc ^= (uint16_t)p->payload_raw[i] << 8;
                for (int b = 0; b < 8; ++b) {
                    crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
                }
            }

            if (crc != p->crc_rx) {
                p->frames_crc_err++;
                return false;
            }

            out_frame->cmd = p->hdr_buf[0];
            out_frame->seq = (uint16_t)p->hdr_buf[1] | ((uint16_t)p->hdr_buf[2] << 8);
            out_frame->n_samples = (uint16_t)(p->payload_bytes / sizeof(float));
            if (p->payload_bytes > 0) {
                memcpy(out_frame->samples, p->payload_raw, p->payload_bytes);
            }
            p->frames_ok++;
            return true;
        }
    }
    p->state = PROTO_ST_SYNC0;
    return false;
}

size_t ecg_proto_encode_frame(
    uint8_t cmd,
    uint16_t seq,
    const float *samples,
    uint16_t n_samples,
    uint8_t *out_buf,
    size_t out_cap
) {
    if (n_samples > ECG_PROTO_MAX_SAMPLES) return 0;
    size_t payload_bytes = (size_t)n_samples * sizeof(float);
    size_t total = 2 + 5 + payload_bytes + 2;
    if (out_cap < total) return 0;

    out_buf[0] = ECG_PROTO_SYNC0;
    out_buf[1] = ECG_PROTO_SYNC1;
    out_buf[2] = cmd;
    out_buf[3] = (uint8_t)(seq & 0xFF);
    out_buf[4] = (uint8_t)((seq >> 8) & 0xFF);
    out_buf[5] = (uint8_t)(n_samples & 0xFF);
    out_buf[6] = (uint8_t)((n_samples >> 8) & 0xFF);
    if (payload_bytes > 0 && samples != NULL) {
        memcpy(out_buf + 7, samples, payload_bytes);
    }
    uint16_t crc = ecg_crc16_ccitt(out_buf + 2, 5 + payload_bytes);
    out_buf[7 + payload_bytes] = (uint8_t)(crc & 0xFF);
    out_buf[8 + payload_bytes] = (uint8_t)((crc >> 8) & 0xFF);
    return total;
}
