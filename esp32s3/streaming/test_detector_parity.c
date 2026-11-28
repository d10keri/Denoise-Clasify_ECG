#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "sos_filter.h"
#include "rpeak_detector.h"

// End-to-end C parity runner: reads raw float32 ECG, runs causal 0.5-60 Hz SOS + Pan-Tompkins
// block-by-block, writes binary int64 pairs (r_pos, detected_at) to out_path, and prints elapsed us.
int main(int argc, char **argv) {
    if (argc < 4) {
        fprintf(stderr, "Usage: %s <raw_f32.bin> <events_i64.bin> <block_size>\n", argv[0]);
        return 1;
    }
    const char *in_path = argv[1];
    const char *out_path = argv[2];
    size_t block_size = (size_t)strtoull(argv[3], NULL, 10);
    if (block_size == 0) block_size = 360;

    FILE *fin = fopen(in_path, "rb");
    FILE *fout = fopen(out_path, "wb");
    if (!fin || !fout) {
        fprintf(stderr, "File open failed.\n");
        return 2;
    }

    float *in_buf = (float *)malloc(block_size * sizeof(float));
    float *filt_buf = (float *)malloc(block_size * sizeof(float));
    size_t max_ev = (block_size / 32) + 32;
    pt_rpeak_event_t *evs = (pt_rpeak_event_t *)malloc(max_ev * sizeof(pt_rpeak_event_t));

    ecg_sos_filter_t sos;
    ecg_sos_init(&sos, true);
    pt_detector_t det;
    pt_detector_init(&det);

    clock_t t0 = clock();
    size_t total_samples = 0;
    size_t total_events = 0;
    size_t nread = 0;
    while ((nread = fread(in_buf, sizeof(float), block_size, fin)) > 0) {
        ecg_sos_process_block(&sos, in_buf, filt_buf, nread);
        size_t nev = pt_detector_process_block(&det, filt_buf, nread, evs, max_ev);
        for (size_t k = 0; k < nev; ++k) {
            int64_t pair[2] = {evs[k].r_pos, evs[k].detected_at};
            fwrite(pair, sizeof(int64_t), 2, fout);
        }
        total_samples += nread;
        total_events += nev;
    }
    clock_t t1 = clock();
    double ms = 1000.0 * (double)(t1 - t0) / (double)CLOCKS_PER_SEC;
    printf("samples=%zu events=%zu elapsed_ms=%.3f us_per_sample=%.4f\n",
           total_samples, total_events, ms, (ms * 1000.0) / (double)(total_samples ? total_samples : 1));

    free(in_buf);
    free(filt_buf);
    free(evs);
    fclose(fin);
    fclose(fout);
    return 0;
}
