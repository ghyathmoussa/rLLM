//! Software FP8 conversion oracle shared by CUDA parity tests.
//!
//! The CUDA cache and attention kernels intentionally use the same truncating
//! conversion (rather than hardware FP8 intrinsics) so that the CPU oracle can
//! compare the exact stored values for both E4M3 and E5M2.

/// Encode an `f32` using the conversion implemented by `cache_ops.cu`.
pub fn float_to_fp8_reference(value: f32, is_e5m2: bool) -> u8 {
    if value.is_nan() {
        return 0x7f;
    }

    let bits = value.to_bits();
    let sign = ((bits >> 31) & 1) as u8;
    let exponent = ((bits >> 23) & 0xff) as i32;
    let mantissa = bits & 0x7f_ffff;
    let (bias, exponent_bits, mantissa_bits, max_value) =
        if is_e5m2 { (15, 5, 2, 0x7b) } else { (7, 4, 3, 0x7e) };

    if exponent == 0 {
        return sign << 7;
    }
    if exponent == 255 {
        return (sign << 7) | max_value;
    }

    let new_exponent = exponent - 127 + bias;
    if new_exponent <= 0 {
        return sign << 7;
    }
    if new_exponent >= (1 << exponent_bits) {
        return (sign << 7) | max_value;
    }

    let magnitude =
        ((new_exponent as u8) << mantissa_bits) | (mantissa >> (23 - mantissa_bits)) as u8;
    // E4M3 has no infinities: the pattern above its maximum is NaN.
    (sign << 7) | magnitude.min(max_value)
}

/// Decode an FP8 byte using the conversion implemented by the CUDA kernels.
pub fn fp8_to_float_reference(value: u8, is_e5m2: bool) -> f32 {
    let sign = (value >> 7) & 1;
    let (exponent, mantissa, bias, mantissa_bits, subnormal_scale) = if is_e5m2 {
        (((value >> 2) & 0x1f) as i32, value & 0x03, 15, 2, 0.000015258789_f32)
    } else {
        (((value >> 3) & 0x0f) as i32, value & 0x07, 7, 3, 0.0078125_f32)
    };
    let magnitude = if exponent == 0 {
        if mantissa == 0 { 0.0 } else { mantissa as f32 * subnormal_scale }
    } else if (is_e5m2 && exponent == 31) || (!is_e5m2 && exponent == 15 && mantissa == 7) {
        return f32::NAN;
    } else {
        let significand = 1.0 + (mantissa as f32 / (1_u32 << mantissa_bits) as f32);
        significand * 2.0_f32.powi(exponent - bias)
    };
    if sign != 0 { -magnitude } else { magnitude }
}

#[cfg(test)]
mod tests {
    use super::{float_to_fp8_reference, fp8_to_float_reference};

    #[test]
    fn e4m3_known_values_and_clipping_match_cuda_contract() {
        assert_eq!(float_to_fp8_reference(0.0, false), 0x00);
        assert_eq!(float_to_fp8_reference(-0.0, false), 0x80);
        assert_eq!(float_to_fp8_reference(1.0, false), 0x38);
        assert_eq!(float_to_fp8_reference(-1.0, false), 0xb8);
        assert_eq!(float_to_fp8_reference(1.5, false), 0x3c);
        assert_eq!(float_to_fp8_reference(1.0e10, false), 0x7e);
        assert_eq!(float_to_fp8_reference(-1.0e10, false), 0xfe);
        // The largest finite value ends where the NaN encoding would begin.
        assert_eq!(float_to_fp8_reference(479.0, false), 0x7e);
        assert_eq!(float_to_fp8_reference(500.0, false), 0x7e);
        assert_eq!(float_to_fp8_reference(-500.0, false), 0xfe);
        assert!((fp8_to_float_reference(0x7e, false) - 448.0).abs() < 1e-6);
        assert!(fp8_to_float_reference(0x7f, false).is_nan());
    }

    #[test]
    fn e5m2_known_values_and_clipping_match_cuda_contract() {
        assert_eq!(float_to_fp8_reference(0.0, true), 0x00);
        assert_eq!(float_to_fp8_reference(-0.0, true), 0x80);
        assert_eq!(float_to_fp8_reference(1.0, true), 0x3c);
        assert_eq!(float_to_fp8_reference(-1.0, true), 0xbc);
        assert_eq!(float_to_fp8_reference(1.5, true), 0x3e);
        assert_eq!(float_to_fp8_reference(1.0e10, true), 0x7b);
        assert_eq!(float_to_fp8_reference(-1.0e10, true), 0xfb);
        assert!((fp8_to_float_reference(0x7b, true) - 57344.0).abs() < 1e-3);
        assert!(fp8_to_float_reference(0x7c, true).is_nan());
    }

    #[test]
    fn subnormals_and_nan_follow_cuda_contract() {
        for &is_e5m2 in &[false, true] {
            assert_eq!(float_to_fp8_reference(f32::NAN, is_e5m2), 0x7f);
            assert_eq!(float_to_fp8_reference(f32::MIN_POSITIVE * 0.5, is_e5m2), 0);
            assert_eq!(float_to_fp8_reference(-f32::MIN_POSITIVE * 0.5, is_e5m2), 0x80);
        }
    }
}
