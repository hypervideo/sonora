//! WebAssembly SIMD128 implementation of matched filter core.
//!
//! Mirrors the NEON implementation (`MatchedFilterCore_NEON` and
//! `MatchedFilterCoreWithAccumulatedError_NEON` in `matched_filter.cc`)
//! operation by operation. SIMD128 has no fused multiply-add without relaxed
//! SIMD, so each `vmlaq_f32` is a multiply and an add, which rounds as
//! `vmlaq_f32` does.

use std::arch::wasm32::*;

/// SIMD128 horizontal sum of a 128-bit register (4 floats → scalar), in the
/// order of the NEON `sum_all_elements`: `(v0 + v1) + (v2 + v3)`.
///
/// SIMD128 has no pairwise add: swapping neighbouring lanes and adding gives
/// both pair sums, and the two are added as scalars.
#[inline(always)]
fn sum_all_elements(elements: v128) -> f32 {
    let sums = f32x4_add(elements, i32x4_shuffle::<1, 0, 3, 2>(elements, elements));
    f32x4_extract_lane::<0>(sums) + f32x4_extract_lane::<2>(sums)
}

/// Multiply-accumulate `acc + a * b`, unfused, as `vmlaq_f32`.
#[inline(always)]
fn mla(acc: v128, a: v128, b: v128) -> v128 {
    f32x4_add(acc, f32x4_mul(a, b))
}

/// SIMD128 matched filter core without accumulated error.
///
/// # Safety
/// `h.len()` must be divisible by 4 and at most `x.len()`, and `x_start_index`
/// must be below `x.len()`.
#[allow(
    clippy::too_many_arguments,
    reason = "SIMD kernel — struct indirection would hurt performance"
)]
pub(super) unsafe fn matched_filter_core(
    mut x_start_index: usize,
    x2_sum_threshold: f32,
    smoothing: f32,
    x: &[f32],
    y: &[f32],
    h: &mut [f32],
    filters_updated: &mut bool,
    error_sum: &mut f32,
) {
    unsafe {
        let h_size = h.len() as i32;
        let x_size = x.len() as i32;
        debug_assert_eq!(0, h_size % 4);
        debug_assert!(h.len() <= x.len());

        for &y_i in y {
            debug_assert!((x_start_index as i32) < x_size);
            let mut x_p = x.as_ptr().add(x_start_index);
            let mut h_p = h.as_ptr();

            let mut s_128 = f32x4_splat(0.0);
            let mut x2_sum_128 = f32x4_splat(0.0);
            let mut x2_sum = 0.0f32;
            let mut s = 0.0f32;

            let chunk1 = h_size.min(x_size - x_start_index as i32);
            let chunk2 = h_size - chunk1;

            for limit in [chunk1, chunk2] {
                let limit_by_4 = limit >> 2;
                for _ in 0..limit_by_4 {
                    let x_k = v128_load(x_p.cast());
                    let h_k = v128_load(h_p.cast());
                    x2_sum_128 = mla(x2_sum_128, x_k, x_k);
                    s_128 = mla(s_128, h_k, x_k);
                    h_p = h_p.add(4);
                    x_p = x_p.add(4);
                }
                for _ in 0..(limit - limit_by_4 * 4) {
                    let x_k = *x_p;
                    x2_sum += x_k * x_k;
                    s += *h_p * x_k;
                    h_p = h_p.add(1);
                    x_p = x_p.add(1);
                }
                x_p = x.as_ptr();
            }

            s += sum_all_elements(s_128);
            x2_sum += sum_all_elements(x2_sum_128);

            let e = y_i - s;
            let saturation = y_i >= 32000.0 || y_i <= -32000.0;
            *error_sum += e * e;

            if x2_sum > x2_sum_threshold && !saturation {
                debug_assert!(x2_sum > 0.0);
                let alpha = smoothing * e / x2_sum;
                let alpha_128 = f32x4_splat(alpha);

                let mut h_p2 = h.as_mut_ptr();
                x_p = x.as_ptr().add(x_start_index);

                for limit in [chunk1, chunk2] {
                    let limit_by_4 = limit >> 2;
                    for _ in 0..limit_by_4 {
                        let h_k = v128_load(h_p2.cast());
                        let x_k = v128_load(x_p.cast());
                        v128_store(h_p2.cast(), mla(h_k, alpha_128, x_k));
                        h_p2 = h_p2.add(4);
                        x_p = x_p.add(4);
                    }
                    for _ in 0..(limit - limit_by_4 * 4) {
                        *h_p2 += alpha * *x_p;
                        h_p2 = h_p2.add(1);
                        x_p = x_p.add(1);
                    }
                    x_p = x.as_ptr();
                }

                *filters_updated = true;
            }

            x_start_index = if x_start_index > 0 {
                x_start_index - 1
            } else {
                x_size as usize - 1
            };
        }
    }
}

/// SIMD128 matched filter core with accumulated error computation.
///
/// # Safety
/// `h.len()` must be divisible by 4 and at most `x.len()`, `x_start_index`
/// must be below `x.len()`, and `accumulated_error.len()` must be at least
/// `h.len() / 4`. `scratch_memory.len()` must be >= `h.len()`.
#[allow(
    clippy::too_many_arguments,
    reason = "SIMD kernel — struct indirection would hurt performance"
)]
pub(super) unsafe fn matched_filter_core_accumulated_error(
    mut x_start_index: usize,
    x2_sum_threshold: f32,
    smoothing: f32,
    x: &[f32],
    y: &[f32],
    h: &mut [f32],
    filters_updated: &mut bool,
    error_sum: &mut f32,
    accumulated_error: &mut [f32],
    scratch_memory: &mut [f32],
) {
    unsafe {
        let h_size = h.len() as i32;
        let x_size = x.len() as i32;
        debug_assert_eq!(0, h_size % 4);
        debug_assert!(h.len() <= x.len());
        debug_assert!(accumulated_error.len() >= h.len() / 4);

        accumulated_error.iter_mut().for_each(|v| *v = 0.0);

        for &y_i in y {
            debug_assert!((x_start_index as i32) < x_size);

            let chunk1 = h_size.min(x_size - x_start_index as i32);
            if chunk1 != h_size {
                let chunk2 = (h_size - chunk1) as usize;
                let chunk1_usize = chunk1 as usize;
                scratch_memory[..chunk1_usize]
                    .copy_from_slice(&x[x_start_index..x_start_index + chunk1_usize]);
                scratch_memory[chunk1_usize..chunk1_usize + chunk2].copy_from_slice(&x[..chunk2]);
            }

            let x_p_base = if chunk1 != h_size {
                scratch_memory.as_ptr()
            } else {
                x.as_ptr().add(x_start_index)
            };
            let mut x_p = x_p_base;
            let mut h_cp = h.as_ptr();
            let mut a_p = accumulated_error.as_mut_ptr();

            let mut x2_sum_128 = f32x4_splat(0.0);
            let mut x2_sum = 0.0f32;
            let mut s = 0.0f32;

            let limit_by_4 = h_size >> 2;
            for _ in 0..limit_by_4 {
                let x_k = v128_load(x_p.cast());
                let h_k = v128_load(h_cp.cast());
                x2_sum_128 = mla(x2_sum_128, x_k, x_k);

                let hk_xk = f32x4_mul(h_k, x_k);
                s += sum_all_elements(hk_xk);
                let e = s - y_i;
                *a_p += e * e;

                h_cp = h_cp.add(4);
                x_p = x_p.add(4);
                a_p = a_p.add(1);
            }

            x2_sum += sum_all_elements(x2_sum_128);

            let e = y_i - s;
            let saturation = y_i >= 32000.0 || y_i <= -32000.0;
            *error_sum += e * e;

            if x2_sum > x2_sum_threshold && !saturation {
                debug_assert!(x2_sum > 0.0);
                let alpha = smoothing * e / x2_sum;
                let alpha_128 = f32x4_splat(alpha);

                let mut h_p = h.as_mut_ptr();
                let mut x_p2 = x_p_base;

                for _ in 0..limit_by_4 {
                    let h_k = v128_load(h_p.cast());
                    let x_k = v128_load(x_p2.cast());
                    v128_store(h_p.cast(), mla(h_k, alpha_128, x_k));
                    h_p = h_p.add(4);
                    x_p2 = x_p2.add(4);
                }

                *filters_updated = true;
            }

            x_start_index = if x_start_index > 0 {
                x_start_index - 1
            } else {
                x_size as usize - 1
            };
        }
    }
}
