//! WebAssembly SIMD128 implementations of SIMD operations (wasm32).
//!
//! This module compiles only with the `simd128` target feature, because
//! WebAssembly has no runtime feature detection: an engine without SIMD128
//! rejects the whole module. Each function computes what its NEON counterpart
//! in `neon.rs` computes, in the same order, so the two backends round alike.
//! SIMD128 has no fused multiply-add (only relaxed SIMD has one), so a
//! multiply-accumulate is a multiply and an add, as `vmlaq_f32` is too.
//!
//! Unlike the NEON and SSE2 kernels, these are safe functions. The SIMD128
//! intrinsics are safe to call where the target feature is enabled, and each
//! load and store covers one `[f32; 4]` chunk of a slice, so no safety
//! precondition is left to the caller. The rule of the [`SimdBackend`]
//! methods that their slices have the same length still applies.
//!
//! [`SimdBackend`]: crate::SimdBackend

use std::arch::wasm32::*;

/// Loads a chunk of 4 floats.
#[inline(always)]
fn load(chunk: &[f32; 4]) -> v128 {
    // SAFETY: `chunk` is 16 readable bytes, and `v128_load` takes unaligned
    // addresses.
    unsafe { v128_load(chunk.as_ptr().cast()) }
}

/// Stores 4 floats into a chunk.
#[inline(always)]
fn store(chunk: &mut [f32; 4], v: v128) {
    // SAFETY: `chunk` is 16 writable bytes, and `v128_store` takes unaligned
    // addresses.
    unsafe { v128_store(chunk.as_mut_ptr().cast(), v) }
}

/// Multiply-accumulate `acc + a * b`, unfused, as `vmlaq_f32`.
#[inline(always)]
fn mla(acc: v128, a: v128, b: v128) -> v128 {
    f32x4_add(acc, f32x4_mul(a, b))
}

/// Multiply-subtract `acc - a * b`, unfused, as `vmlsq_f32`.
#[inline(always)]
fn mls(acc: v128, a: v128, b: v128) -> v128 {
    f32x4_sub(acc, f32x4_mul(a, b))
}

/// SIMD128 dot product: processes 4 floats at a time.
#[inline]
pub(crate) fn dot_product(a: &[f32], b: &[f32]) -> f32 {
    let (a_chunks, a_tail) = a.as_chunks::<4>();
    let (b_chunks, b_tail) = b.as_chunks::<4>();

    let mut acc = f32x4_splat(0.0);
    for (va, vb) in a_chunks.iter().zip(b_chunks) {
        acc = mla(acc, load(va), load(vb));
    }

    let mut result = horizontal_sum(acc);
    for (x, y) in a_tail.iter().zip(b_tail) {
        result += x * y;
    }
    result
}

/// SIMD128 dual dot product for sinc resampler convolution.
#[inline]
pub(crate) fn dual_dot_product(input: &[f32], k1: &[f32], k2: &[f32]) -> (f32, f32) {
    let (input_chunks, input_tail) = input.as_chunks::<4>();
    let (k1_chunks, k1_tail) = k1.as_chunks::<4>();
    let (k2_chunks, k2_tail) = k2.as_chunks::<4>();

    let mut acc1 = f32x4_splat(0.0);
    let mut acc2 = f32x4_splat(0.0);
    for ((vi, vk1), vk2) in input_chunks.iter().zip(k1_chunks).zip(k2_chunks) {
        let vi = load(vi);
        acc1 = mla(acc1, vi, load(vk1));
        acc2 = mla(acc2, vi, load(vk2));
    }

    let mut sum1 = horizontal_sum(acc1);
    let mut sum2 = horizontal_sum(acc2);
    for ((x, y1), y2) in input_tail.iter().zip(k1_tail).zip(k2_tail) {
        sum1 += x * y1;
        sum2 += x * y2;
    }
    (sum1, sum2)
}

/// SIMD128 sinc resampler convolution: dual dot product with vector
/// interpolation.
///
/// Matches C++ `Convolve_NEON`, like the NEON backend: interpolation happens
/// on the 4-lane sums *before* horizontal reduction.
#[inline]
pub(crate) fn convolve_sinc(
    input: &[f32],
    k1: &[f32],
    k2: &[f32],
    kernel_interpolation_factor: f64,
) -> f32 {
    let (input_chunks, input_tail) = input.as_chunks::<4>();
    let (k1_chunks, k1_tail) = k1.as_chunks::<4>();
    let (k2_chunks, k2_tail) = k2.as_chunks::<4>();

    let mut acc1 = f32x4_splat(0.0);
    let mut acc2 = f32x4_splat(0.0);
    for ((vi, vk1), vk2) in input_chunks.iter().zip(k1_chunks).zip(k2_chunks) {
        let vi = load(vi);
        acc1 = mla(acc1, vi, load(vk1));
        acc2 = mla(acc2, vi, load(vk2));
    }

    let factor = kernel_interpolation_factor as f32;
    acc1 = mla(
        f32x4_mul(acc1, f32x4_splat(1.0 - factor)),
        acc2,
        f32x4_splat(factor),
    );

    let mut result = horizontal_sum(acc1);

    // Scalar tail (KERNEL_SIZE=32 is divisible by 4, so never reached).
    for ((x, y1), y2) in input_tail.iter().zip(k1_tail).zip(k2_tail) {
        result += (1.0 - factor) * x * y1 + factor * x * y2;
    }
    result
}

/// SIMD128 multiply-accumulate: `acc[i] += a[i] * b[i]`
#[inline]
pub(crate) fn multiply_accumulate(acc: &mut [f32], a: &[f32], b: &[f32]) {
    let (acc_chunks, acc_tail) = acc.as_chunks_mut::<4>();
    let (a_chunks, a_tail) = a.as_chunks::<4>();
    let (b_chunks, b_tail) = b.as_chunks::<4>();

    for ((vacc, va), vb) in acc_chunks.iter_mut().zip(a_chunks).zip(b_chunks) {
        store(vacc, mla(load(vacc), load(va), load(vb)));
    }
    for ((acc, x), y) in acc_tail.iter_mut().zip(a_tail).zip(b_tail) {
        *acc += x * y;
    }
}

/// SIMD128 sum of all elements.
#[inline]
pub(crate) fn sum(x: &[f32]) -> f32 {
    let (chunks, tail) = x.as_chunks::<4>();

    let mut acc = f32x4_splat(0.0);
    for v in chunks {
        acc = f32x4_add(acc, load(v));
    }

    let mut result = horizontal_sum(acc);
    for v in tail {
        result += v;
    }
    result
}

/// SIMD128 elementwise square root: `x[i] = sqrt(x[i])`
#[inline]
pub(crate) fn elementwise_sqrt(x: &mut [f32]) {
    let (chunks, tail) = x.as_chunks_mut::<4>();
    for v in chunks {
        store(v, f32x4_sqrt(load(v)));
    }
    for v in tail {
        *v = v.sqrt();
    }
}

/// SIMD128 elementwise multiply: `z[i] = x[i] * y[i]`
#[inline]
pub(crate) fn elementwise_multiply(x: &[f32], y: &[f32], z: &mut [f32]) {
    let (z_chunks, z_tail) = z.as_chunks_mut::<4>();
    let (x_chunks, x_tail) = x.as_chunks::<4>();
    let (y_chunks, y_tail) = y.as_chunks::<4>();

    for ((vz, vx), vy) in z_chunks.iter_mut().zip(x_chunks).zip(y_chunks) {
        store(vz, f32x4_mul(load(vx), load(vy)));
    }
    for ((z, x), y) in z_tail.iter_mut().zip(x_tail).zip(y_tail) {
        *z = x * y;
    }
}

/// SIMD128 elementwise accumulate: `z[i] += x[i]`
#[inline]
pub(crate) fn elementwise_accumulate(x: &[f32], z: &mut [f32]) {
    let (z_chunks, z_tail) = z.as_chunks_mut::<4>();
    let (x_chunks, x_tail) = x.as_chunks::<4>();

    for (vz, vx) in z_chunks.iter_mut().zip(x_chunks) {
        store(vz, f32x4_add(load(vz), load(vx)));
    }
    for (z, x) in z_tail.iter_mut().zip(x_tail) {
        *z += x;
    }
}

/// SIMD128 power spectrum: `out[i] = re[i]^2 + im[i]^2`
#[inline]
pub(crate) fn power_spectrum(re: &[f32], im: &[f32], out: &mut [f32]) {
    let (out_chunks, out_tail) = out.as_chunks_mut::<4>();
    let (re_chunks, re_tail) = re.as_chunks::<4>();
    let (im_chunks, im_tail) = im.as_chunks::<4>();

    for ((vout, vr), vi) in out_chunks.iter_mut().zip(re_chunks).zip(im_chunks) {
        let vr = load(vr);
        let vi = load(vi);
        store(vout, mla(f32x4_mul(vr, vr), vi, vi));
    }
    for ((out, re), im) in out_tail.iter_mut().zip(re_tail).zip(im_tail) {
        *out = re * re + im * im;
    }
}

/// SIMD128 elementwise min: `out[i] = min(a[i], b[i])`
///
/// `f32x4_min` propagates NaN and orders -0 below +0, as NEON's `vminq_f32`
/// does.
#[inline]
pub(crate) fn elementwise_min(a: &[f32], b: &[f32], out: &mut [f32]) {
    let (out_chunks, out_tail) = out.as_chunks_mut::<4>();
    let (a_chunks, a_tail) = a.as_chunks::<4>();
    let (b_chunks, b_tail) = b.as_chunks::<4>();

    for ((vout, va), vb) in out_chunks.iter_mut().zip(a_chunks).zip(b_chunks) {
        store(vout, f32x4_min(load(va), load(vb)));
    }
    for ((out, a), b) in out_tail.iter_mut().zip(a_tail).zip(b_tail) {
        *out = a.min(*b);
    }
}

/// SIMD128 elementwise max: `out[i] = max(a[i], b[i])`
///
/// `f32x4_max` propagates NaN and orders +0 above -0, as NEON's `vmaxq_f32`
/// does.
#[inline]
pub(crate) fn elementwise_max(a: &[f32], b: &[f32], out: &mut [f32]) {
    let (out_chunks, out_tail) = out.as_chunks_mut::<4>();
    let (a_chunks, a_tail) = a.as_chunks::<4>();
    let (b_chunks, b_tail) = b.as_chunks::<4>();

    for ((vout, va), vb) in out_chunks.iter_mut().zip(a_chunks).zip(b_chunks) {
        store(vout, f32x4_max(load(va), load(vb)));
    }
    for ((out, a), b) in out_tail.iter_mut().zip(a_tail).zip(b_tail) {
        *out = a.max(*b);
    }
}

/// SIMD128 complex multiply-accumulate (AEC3 conjugate convention):
///   `acc_re[i] += x_re[i]*h_re[i] + x_im[i]*h_im[i]`
///   `acc_im[i] += x_re[i]*h_im[i] - x_im[i]*h_re[i]`
///
/// # Panics
/// If an input slice is shorter than `acc_re`, or `acc_im` is.
#[inline]
pub(crate) fn complex_multiply_accumulate(
    x_re: &[f32],
    x_im: &[f32],
    h_re: &[f32],
    h_im: &[f32],
    acc_re: &mut [f32],
    acc_im: &mut [f32],
) {
    let len = acc_re.len();
    let (ar_chunks, _) = acc_re.as_chunks_mut::<4>();
    let chunks = ar_chunks.len();
    let ai_chunks = &mut acc_im.as_chunks_mut::<4>().0[..chunks];
    let xr_chunks = &x_re.as_chunks::<4>().0[..chunks];
    let xi_chunks = &x_im.as_chunks::<4>().0[..chunks];
    let hr_chunks = &h_re.as_chunks::<4>().0[..chunks];
    let hi_chunks = &h_im.as_chunks::<4>().0[..chunks];

    for i in 0..chunks {
        let vxr = load(&xr_chunks[i]);
        let vxi = load(&xi_chunks[i]);
        let vhr = load(&hr_chunks[i]);
        let vhi = load(&hi_chunks[i]);

        // acc_re += x_re*h_re + x_im*h_im
        let var = mla(mla(load(&ar_chunks[i]), vxr, vhr), vxi, vhi);
        store(&mut ar_chunks[i], var);

        // acc_im += x_re*h_im - x_im*h_re
        let vai = mls(mla(load(&ai_chunks[i]), vxr, vhi), vxi, vhr);
        store(&mut ai_chunks[i], vai);
    }

    for idx in chunks * 4..len {
        acc_re[idx] += x_re[idx] * h_re[idx] + x_im[idx] * h_im[idx];
        acc_im[idx] += x_re[idx] * h_im[idx] - x_im[idx] * h_re[idx];
    }
}

/// SIMD128 standard complex multiply-accumulate:
///   `acc_re[i] += x_re[i]*h_re[i] - x_im[i]*h_im[i]`
///   `acc_im[i] += x_re[i]*h_im[i] + x_im[i]*h_re[i]`
///
/// # Panics
/// If an input slice is shorter than `acc_re`, or `acc_im` is.
#[inline]
pub(crate) fn complex_multiply_accumulate_standard(
    x_re: &[f32],
    x_im: &[f32],
    h_re: &[f32],
    h_im: &[f32],
    acc_re: &mut [f32],
    acc_im: &mut [f32],
) {
    let len = acc_re.len();
    let (ar_chunks, _) = acc_re.as_chunks_mut::<4>();
    let chunks = ar_chunks.len();
    let ai_chunks = &mut acc_im.as_chunks_mut::<4>().0[..chunks];
    let xr_chunks = &x_re.as_chunks::<4>().0[..chunks];
    let xi_chunks = &x_im.as_chunks::<4>().0[..chunks];
    let hr_chunks = &h_re.as_chunks::<4>().0[..chunks];
    let hi_chunks = &h_im.as_chunks::<4>().0[..chunks];

    for i in 0..chunks {
        let vxr = load(&xr_chunks[i]);
        let vxi = load(&xi_chunks[i]);
        let vhr = load(&hr_chunks[i]);
        let vhi = load(&hi_chunks[i]);

        // acc_re += x_re*h_re - x_im*h_im
        let var = mls(mla(load(&ar_chunks[i]), vxr, vhr), vxi, vhi);
        store(&mut ar_chunks[i], var);

        // acc_im += x_re*h_im + x_im*h_re
        let vai = mla(mla(load(&ai_chunks[i]), vxr, vhi), vxi, vhr);
        store(&mut ai_chunks[i], vai);
    }

    for idx in chunks * 4..len {
        acc_re[idx] += x_re[idx] * h_re[idx] - x_im[idx] * h_im[idx];
        acc_im[idx] += x_re[idx] * h_im[idx] + x_im[idx] * h_re[idx];
    }
}

/// Reduces 4 lanes to their sum in NEON's `horizontal_sum` order,
/// `(v2 + v0) + (v3 + v1)`.
///
/// SIMD128 has no pairwise add, so the high pair is shuffled onto the low one
/// and the two remaining lanes are added as scalars.
#[inline(always)]
fn horizontal_sum(v: v128) -> f32 {
    let sum_pair = f32x4_add(i32x4_shuffle::<2, 3, 2, 3>(v, v), v);
    f32x4_extract_lane::<0>(sum_pair) + f32x4_extract_lane::<1>(sum_pair)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simd128_dot_product() {
        let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let b = [8.0f32, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        assert!((dot_product(&a, &b) - 120.0).abs() < 1e-5);
    }

    #[test]
    fn test_simd128_dot_product_non_aligned() {
        let a = [1.0f32, 2.0, 3.0, 4.0, 5.0];
        let b = [2.0f32, 3.0, 4.0, 5.0, 6.0];
        assert!((dot_product(&a, &b) - 70.0).abs() < 1e-5);
    }

    #[test]
    fn test_simd128_horizontal_sum() {
        let v = f32x4(1.0, 2.0, 3.0, 4.0);
        assert!((horizontal_sum(v) - 10.0).abs() < 1e-6);
    }

    /// The lanes are summed in NEON's order, `(v2 + v0) + (v3 + v1)`, which
    /// rounds differently from a left-to-right sum when lanes cancel.
    #[test]
    fn test_simd128_horizontal_sum_order() {
        let v = f32x4(1e8, 1.0, -1e8, 1.0);
        assert_eq!(horizontal_sum(v), 2.0);
        assert_eq!(((1e8f32 + 1.0) + -1e8) + 1.0, 1.0);
    }
}
