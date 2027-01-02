// Software FP8 decoding shared by the attention kernels.

#pragma once

#include <cstdint>
#include <cmath>

// FP8 conversion helpers (software emulated)
// E4M3 (1 sign bit, 4 exponent bits, 3 mantissa bits, bias = 7)
// E5M2 (1 sign bit, 5 exponent bits, 2 mantissa bits, bias = 15)

__device__ inline float fp8_e4m3_to_float(uint8_t val) {
    uint32_t sign = (val >> 7) & 0x01;
    uint32_t exp = (val >> 3) & 0x0F;
    uint32_t mant = val & 0x07;

    if (exp == 0) {
        if (mant == 0) {
            return sign ? -0.0f : 0.0f;
        }
        float f = (float)mant * 0.0078125f; // mant / 128
        return sign ? -f : f;
    } else if (exp == 15 && mant == 7) {
        return nanf(""); // NaN
    }

    int shift = (int)exp - 7;
    float f = 1.0f + (float)mant * 0.125f;
    if (shift >= 0) {
        f *= (float)(1 << shift);
    } else {
        f /= (float)(1 << (-shift));
    }
    return sign ? -f : f;
}

__device__ inline float fp8_e5m2_to_float(uint8_t val) {
    uint32_t sign = (val >> 7) & 0x01;
    uint32_t exp = (val >> 2) & 0x1F;
    uint32_t mant = val & 0x03;

    if (exp == 0) {
        if (mant == 0) {
            return sign ? -0.0f : 0.0f;
        }
        float f = (float)mant * 0.000015258789f; // mant * 2^(-16)
        return sign ? -f : f;
    } else if (exp == 31) {
        return nanf("");
    }

    int shift = (int)exp - 15;
    float f = 1.0f + (float)mant * 0.25f;
    if (shift >= 0) {
        f *= (float)(1 << shift);
    } else {
        f /= (float)(1 << (-shift));
    }
    return sign ? -f : f;
}

__device__ inline float fp8_to_float(uint8_t val, bool is_e5m2) {
    if (is_e5m2) {
        return fp8_e5m2_to_float(val);
    } else {
        return fp8_e4m3_to_float(val);
    }
}
