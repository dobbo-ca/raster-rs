//! AVX2 kernels, 32 box outputs, 16 luma pixels or 16 Y'CbCr samples per step.
//!
//! The kernels are safe `target_feature` fns with no `unsafe` in them. `unsafe` is only in the
//! dispatch fns (`box_gray`, `luma`, `ycc`, `ycc420`), which call a kernel once `detect` has checked AVX2, and in
//! the load/store helpers, whose array-reference parameters prove the length.

use super::Kernels;
use crate::ycbcr::Coef;
use std::arch::x86_64::*;

pub(super) fn detect() -> Option<Kernels> {
    is_x86_feature_detected!("avx2").then_some(Kernels {
        name: "avx2",
        box_gray,
        luma,
        box_rgb: None,
        tile: None,
        vert: None,
        ycc: Some(ycc),
        ycc420: Some(ycc420),
    })
}

fn ld128(s: &[u8; 16]) -> __m128i {
    // SAFETY: the array type proves `s` is 16 bytes; the load is unaligned. SSE2 is baseline on
    // x86_64, so calling the intrinsic without `target_feature` is sound.
    unsafe { _mm_loadu_si128(s.as_ptr().cast()) }
}

#[target_feature(enable = "avx2")]
fn ld256(s: &[u8; 32]) -> __m256i {
    // SAFETY: the array type proves `s` is 32 bytes; the load is unaligned.
    unsafe { _mm256_loadu_si256(s.as_ptr().cast()) }
}

fn st128(d: &mut [u8; 16], v: __m128i) {
    // SAFETY: the array type proves `d` is 16 bytes; the store is unaligned. SSE2 is baseline on
    // x86_64.
    unsafe { _mm_storeu_si128(d.as_mut_ptr().cast(), v) }
}

#[target_feature(enable = "avx2")]
fn st256(d: &mut [u8; 32], v: __m256i) {
    // SAFETY: the array type proves `d` is 32 bytes; the store is unaligned.
    unsafe { _mm256_storeu_si256(d.as_mut_ptr().cast(), v) }
}

/// 16 bytes at the constant offset `O` of a 52-byte luma window; the check folds away.
fn sub<const O: usize>(b: &[u8; 52]) -> Option<&[u8; 16]> {
    b.get(O..)?.first_chunk()
}

/// Also the AVX-512 tier's grey box (`avx512::detect` checks AVX2 too).
pub(super) fn box_gray(dst: &mut [u8], r0: &[u8], r1: &[u8]) -> usize {
    let n = dst.len() & !31;
    // SAFETY: AVX2 is present if this is called through the `box_gray` field of a `Kernels` that
    // `detect` here or `avx512::detect` built, which both checked AVX2 before building it. The fn is
    // `pub(super)` and safe, so the compiler does not enforce that: the only references to it are
    // those two fields (the unit tests and `scale` call it through `Kernels`), and a new caller
    // must keep to that.
    unsafe { box_kernel(&mut dst[..n], &r0[..2 * n], &r1[..2 * n]) };
    n
}

/// (a+b+c+d+2)>>2: VPMADDUBSW with ones sums byte pairs, VPAVGB would round up so the rounding
/// is explicit.
#[target_feature(enable = "avx2")]
fn box_kernel(dst: &mut [u8], r0: &[u8], r1: &[u8]) {
    let ones = _mm256_set1_epi8(1);
    let two = _mm256_set1_epi16(2);
    let rows = r0
        .as_chunks::<32>()
        .0
        .as_chunks::<2>()
        .0
        .iter()
        .zip(r1.as_chunks::<32>().0.as_chunks::<2>().0);
    for (d, ([p0, p1], [q0, q1])) in dst.as_chunks_mut::<32>().0.iter_mut().zip(rows) {
        let a0 = _mm256_maddubs_epi16(ld256(p0), ones);
        let a1 = _mm256_maddubs_epi16(ld256(p1), ones);
        let b0 = _mm256_maddubs_epi16(ld256(q0), ones);
        let b1 = _mm256_maddubs_epi16(ld256(q1), ones);
        let s0 = _mm256_srli_epi16::<2>(_mm256_add_epi16(_mm256_add_epi16(a0, b0), two));
        let s1 = _mm256_srli_epi16::<2>(_mm256_add_epi16(_mm256_add_epi16(a1, b1), two));
        st256(
            d,
            _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi16(s0, s1)),
        );
    }
}

fn luma(dst: &mut [u8], src: &[u8]) -> usize {
    let n = dst.len().saturating_sub(2) / 16 * 16; // the last load reads 4 bytes past 3n
    if n == 0 {
        return 0;
    }
    // SAFETY: only reachable through `detect`, which checked AVX2 before this fn pointer could be
    // handed out.
    unsafe { luma_kernel(&mut dst[..n], &src[..3 * n + 4]) };
    n
}

/// Y = (38R+75G+15B+64)>>7, 16 pixels per step: VPSHUFB gathers R,G of 4 pixels and B,0 of the
/// same into each 128-bit lane, VPMADDUBSW weighs them. The loads at o, o+12, o+24 and o+36 need
/// 52 bytes from o = 48 * i.
#[target_feature(enable = "avx2")]
fn luma_kernel(dst: &mut [u8], src: &[u8]) {
    let shuf = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        0, 1, 3, 4, 6, 7, 9, 10, 2, -128, 5, -128, 8, -128, 11, -128,
    ));
    let wts = _mm256_broadcastsi128_si256(_mm_setr_epi8(
        38, 75, 38, 75, 38, 75, 38, 75, 15, 0, 15, 0, 15, 0, 15, 0,
    ));
    let rnd = _mm256_set1_epi16(64);
    for (i, d) in dst.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let o = 48 * i;
        // One bounds check per step: the 52-byte window, then constant offsets inside it.
        let Some(blk) = src.get(o..).and_then(<[u8]>::first_chunk::<52>) else {
            break;
        };
        let (Some(s0), Some(s1), Some(s2), Some(s3)) = (
            sub::<0>(blk),
            sub::<12>(blk),
            sub::<24>(blk),
            sub::<36>(blk),
        ) else {
            break;
        };
        let y0 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(ld128(s0)), ld128(s2));
        let y1 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(ld128(s1)), ld128(s3));
        let y0 = _mm256_maddubs_epi16(_mm256_shuffle_epi8(y0, shuf), wts);
        let y1 = _mm256_maddubs_epi16(_mm256_shuffle_epi8(y1, shuf), wts);
        let y0 = _mm256_add_epi16(y0, _mm256_srli_si256::<8>(y0));
        let y1 = _mm256_add_epi16(y1, _mm256_srli_si256::<8>(y1));
        let y = _mm256_srli_epi16::<7>(_mm256_add_epi16(_mm256_unpacklo_epi64(y0, y1), rnd));
        let y = _mm256_permute4x64_epi64::<0x08>(_mm256_packus_epi16(y, y));
        st128(d, _mm256_castsi256_si128(y));
    }
}

// ---- RGB(A) to Y'CbCr -------------------------------------------------------------------------

#[target_feature(enable = "avx2")]
fn st256w(d: &mut [u16; 16], v: __m256i) {
    // SAFETY: the array type proves `d` is 32 bytes; the store is unaligned.
    unsafe { _mm256_storeu_si256(d.as_mut_ptr().cast(), v) }
}

/// Bytes a 16-pixel step reads past its `16 * ch`: its last 16-byte load starts at pixel 12.
fn spill(ch: usize) -> usize {
    16 - 4 * ch
}

/// One plane, 16 pixels per step: `dst.len()` samples from `src` (RGB or RGBA bytes).
/// Also the AVX-512 tier's.
pub(super) fn ycc(dst: &mut [u16], src: &[u8], ch: usize, c: &Coef) -> usize {
    if ch != 3 && ch != 4 {
        return 0;
    }
    let have = (ch * dst.len()).min(src.len()).saturating_sub(spill(ch));
    let n = have / (16 * ch);
    if n == 0 {
        return 0;
    }
    // SAFETY: AVX2 is present if this is called through the `ycc` field of a `Kernels` that
    // `detect` here or `avx512::detect` built, which both checked AVX2 before building it. The fn
    // is `pub(super)` and safe, so the compiler does not enforce that: the only references to it
    // are those two fields, and a new caller must keep to that.
    unsafe {
        if ch == 3 {
            ycc_kernel::<3>(&mut dst[..16 * n], &src[..48 * n + spill(3)], c);
        } else {
            ycc_kernel::<4>(&mut dst[..16 * n], &src[..64 * n], c);
        }
    }
    16 * n
}

/// 4:2:0 chroma, 16 outputs (32 pixels of two rows) per step. Also the AVX-512 tier's.
pub(super) fn ycc420(dst: &mut [u16], r0: &[u8], r1: &[u8], ch: usize, c: &Coef) -> usize {
    if ch != 3 && ch != 4 {
        return 0;
    }
    let have = r0.len().min(r1.len()).saturating_sub(spill(ch));
    let n = (have / (32 * ch)).min(dst.len() / 16);
    if n == 0 {
        return 0;
    }
    let bytes = 32 * ch * n + spill(ch);
    // SAFETY: as `ycc`: reachable only through the `ycc420` field of a `Kernels` that checked AVX2.
    unsafe {
        if ch == 3 {
            ycc420_kernel::<3>(&mut dst[..16 * n], &r0[..bytes], &r1[..bytes], c);
        } else {
            ycc420_kernel::<4>(&mut dst[..16 * n], &r0[..bytes], &r1[..bytes], c);
        }
    }
    16 * n
}

/// The constants of one plane: a shuffle that zero-extends each channel of 4 pixels per lane to
/// i32, the weights, and the final shift, offset and clamp.
struct Setup {
    shuf: [__m256i; 4],
    k: [__m256i; 4],
    /// Channels with a weight: 3, or 4 only for the alpha plane (RGBA Y, Cb, Cr skip alpha).
    used: usize,
    half: __m256i,
    sh: __m128i,
    off: __m256i,
    max: __m256i,
}

/// VPSHUFB mask: the byte `C + CH * j` of each lane's 16 bytes into i32 lane `j` (4 pixels per
/// 128-bit lane), the other bytes zeroed.
#[target_feature(enable = "avx2")]
fn gather<const CH: usize, const C: usize>() -> __m256i {
    let z = -128i8;
    let b = |j: usize| (C + CH * j) as i8;
    _mm256_setr_epi8(
        b(0),
        z,
        z,
        z,
        b(1),
        z,
        z,
        z,
        b(2),
        z,
        z,
        z,
        b(3),
        z,
        z,
        z,
        b(0),
        z,
        z,
        z,
        b(1),
        z,
        z,
        z,
        b(2),
        z,
        z,
        z,
        b(3),
        z,
        z,
        z,
    )
}

#[target_feature(enable = "avx2")]
fn setup<const CH: usize>(c: &Coef) -> Setup {
    let none = _mm256_setzero_si256();
    Setup {
        shuf: [
            gather::<CH, 0>(),
            gather::<CH, 1>(),
            gather::<CH, 2>(),
            if CH == 4 { gather::<CH, 3>() } else { none },
        ],
        k: [
            _mm256_set1_epi32(c.k[0]),
            _mm256_set1_epi32(c.k[1]),
            _mm256_set1_epi32(c.k[2]),
            _mm256_set1_epi32(c.k[3]),
        ],
        used: if CH == 4 && c.k[3] != 0 { 4 } else { 3 },
        half: _mm256_set1_epi32(1 << (c.sh - 1)),
        sh: _mm_cvtsi32_si128(c.sh as i32),
        off: _mm256_set1_epi32(c.off),
        max: _mm256_set1_epi32(c.max),
    }
}

/// 8 pixels from byte `o` of a row: pixels 0-3 in the low lane, 4-7 in the high lane.
#[target_feature(enable = "avx2")]
fn ld8<const CH: usize>(row: &[u8], o: usize) -> Option<__m256i> {
    let lo = ld128(row.get(o..)?.first_chunk()?);
    let hi = ld128(row.get(o + 4 * CH..)?.first_chunk()?);
    Some(_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo), hi))
}

/// `t = sum k[c] * x[c]` for 8 pixels, exact in i32.
#[target_feature(enable = "avx2")]
fn dot(v: __m256i, s: &Setup) -> __m256i {
    let mut t = _mm256_mullo_epi32(_mm256_shuffle_epi8(v, s.shuf[0]), s.k[0]);
    for (m, k) in s.shuf.iter().zip(&s.k).take(s.used).skip(1) {
        let x = _mm256_shuffle_epi8(v, *m);
        t = _mm256_add_epi32(t, _mm256_mullo_epi32(x, *k));
    }
    t
}

/// `clamp(((t + half) >> sh) + off, 0, max)`.
#[target_feature(enable = "avx2")]
fn finish(t: __m256i, s: &Setup) -> __m256i {
    let r = _mm256_sra_epi32(_mm256_add_epi32(t, s.half), s.sh);
    let r = _mm256_add_epi32(r, s.off);
    _mm256_min_epi32(_mm256_max_epi32(r, _mm256_setzero_si256()), s.max)
}

/// Two vectors of 8 i32 (already in order) to 16 u16 in order.
#[target_feature(enable = "avx2")]
fn pack(a: __m256i, b: __m256i) -> __m256i {
    _mm256_permute4x64_epi64::<0xD8>(_mm256_packus_epi32(a, b))
}

/// Y = clamp(((sum k x + half) >> sh) + off), 16 pixels per step: pixels 0-7 and 8-15 are
/// two vectors of 2 x 4 pixels (two 16-byte loads each). A step reads `16 * CH + spill`
/// bytes from `o = 16 * CH * i`.
#[target_feature(enable = "avx2")]
fn ycc_kernel<const CH: usize>(dst: &mut [u16], src: &[u8], c: &Coef) {
    let s = setup::<CH>(c);
    for (i, d) in dst.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let o = 16 * CH * i;
        let (Some(v0), Some(v1)) = (ld8::<CH>(src, o), ld8::<CH>(src, o + 8 * CH)) else {
            break;
        };
        let (t0, t1) = (dot(v0, &s), dot(v1, &s));
        st256w(d, pack(finish(t0, &s), finish(t1, &s)));
    }
}

/// 4:2:0 chroma, 16 outputs per step from 32 pixels of each row. Each pixel's `t` is `>> 2` (floor),
/// the rows add, VPHADDD adds neighbouring pixels, and the sum of four goes through `finish`: the
/// scalar `row_sub`, bit for bit (integer addition is exact and order free).
#[target_feature(enable = "avx2")]
fn ycc420_kernel<const CH: usize>(dst: &mut [u16], r0: &[u8], r1: &[u8], c: &Coef) {
    let s = setup::<CH>(c);
    for (i, d) in dst.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let o = 32 * CH * i;
        let mut sum = [_mm256_setzero_si256(); 4];
        for (k, acc) in sum.iter_mut().enumerate() {
            let (Some(a), Some(b)) = (ld8::<CH>(r0, o + 8 * CH * k), ld8::<CH>(r1, o + 8 * CH * k))
            else {
                return;
            };
            let ta = _mm256_srai_epi32::<2>(dot(a, &s));
            let tb = _mm256_srai_epi32::<2>(dot(b, &s));
            *acc = _mm256_add_epi32(ta, tb);
        }
        // hadd gives [o0 o1 o4 o5 | o2 o3 o6 o7]; the permute puts the outputs in order.
        let h0 = _mm256_permute4x64_epi64::<0xD8>(_mm256_hadd_epi32(sum[0], sum[1]));
        let h1 = _mm256_permute4x64_epi64::<0xD8>(_mm256_hadd_epi32(sum[2], sum[3]));
        st256w(d, pack(finish(h0, &s), finish(h1, &s)));
    }
}
