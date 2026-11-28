cmake_minimum_required(VERSION 3.16)

# Real ESP32-S3 silicon uses OFF (100% native PIE SIMD).
# Set -DECG_QEMU_WORKAROUNDS=ON ONLY for QEMU 9.2.2 preflight smoke test (S5).
option(ECG_QEMU_WORKAROUNDS "Enable QEMU 9.2.2 PIE workarounds (OFF for real ESP32-S3 silicon)" OFF)
if(ECG_QEMU_WORKAROUNDS)
    add_compile_definitions(DL_QEMU_AVOID_ST_QACC=1 DL_QEMU_GEMM_SCALAR_FALLBACK=1 ECG_BOOT_SELFTEST_EXIT=1)
else()
    add_compile_definitions(DL_QEMU_AVOID_ST_QACC=0 DL_QEMU_GEMM_SCALAR_FALLBACK=0 ECG_BOOT_SELFTEST_EXIT=0)
endif()

# Enable double-precision SOS filter state & coefficients (160 B Flash + 64 B RAM -> ~1e-6 parity)
add_compile_definitions(ECG_SOS_DOUBLE_STATE=1)

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(ecg_streaming)
