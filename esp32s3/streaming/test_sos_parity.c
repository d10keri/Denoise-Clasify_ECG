#include <stdio.h>
#include <stdlib.h>
#include "sos_filter.h"

// Standalone host parity runner:
// Usage: test_sos_parity <input_f32.bin> <output_f32.bin> <block_size> <step_init:0|1>
int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <in.bin> <out.bin> <block_size> <step_init:0|1>\n", argv[0]);
        return 1;
    }
    const char *in_path = argv[1];
    const char *out_path = argv[2];
    size_t block_size = (size_t)strtoull(argv[3], NULL, 10);
    bool step_init = (atoi(argv[4]) != 0);
    if (block_size == 0) block_size = 360;

    FILE *fin = fopen(in_path, "rb");
    FILE *fout = fopen(out_path, "wb");
    if (!fin || !fout) {
        fprintf(stderr, "Failed to open input/output files.\n");
        return 2;
    }

    float *in_buf = (float *)malloc(block_size * sizeof(float));
    float *out_buf = (float *)malloc(block_size * sizeof(float));
    if (!in_buf || !out_buf) {
        fprintf(stderr, "Out of memory.\n");
        return 3;
    }

    ecg_sos_filter_t filt;
    ecg_sos_init(&filt, step_init);

    size_t nread = 0;
    while ((nread = fread(in_buf, sizeof(float), block_size, fin)) > 0) {
        ecg_sos_process_block(&filt, in_buf, out_buf, nread);
        fwrite(out_buf, sizeof(float), nread, fout);
    }

    free(in_buf);
    free(out_buf);
    fclose(fin);
    fclose(fout);
    return 0;
}
