//! RGB(A) to Y'CbCr planes for a video encoder (Rust only; raster-go has no counterpart).
//!
//! Integer fixed point, i32 accumulators, shift `SH = 30 - D` for output depth `D`. The nine
//! coefficients (and the alpha one) are computed per call by exact integer rounding, so the
//! library uses no floating point. Each output is within 1 LSB of the real-number formula (the
//! error is at most 0.5 from the final rounding plus `1.5 * (2^S - 1) * 2^(D - 30)` from the
//! coefficients, which is 0.375 at the worst, 16-bit input and 12-bit output, and under 0.025 for
//! a source of 12 bits or less). Gamma is not touched: Y' comes from R'G'B' as stored.
//!
//! One pass per output plane, each a `par_rows` over that plane's rows, as `luma` does.

use crate::limits::{Budget, Ctx, simd_row_work};
use crate::simd;
use crate::{Dims, Error, Limits, Plane, cancelled};
use std::sync::atomic::AtomicBool;

/// The luma weights. Y' = Kr R' + Kg G' + Kb B', Cb = (B' - Y') / (2 (1 - Kb)), Cr likewise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Matrix {
    /// Kr 0.299, Kb 0.114. H.273 matrix coefficients code 6 (code 5 has the same weights).
    Bt601,
    /// Kr 0.2126, Kb 0.0722. H.273 code 1.
    Bt709,
    /// BT.2020 non-constant luminance: Kr 0.2627, Kb 0.0593. H.273 code 9.
    Bt2020Ncl,
}

/// Output range. Full uses all of `0..=2^D-1`; limited is 16..=235 (Y) and 16..=240 (Cb, Cr)
/// scaled by `2^(D-8)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Range {
    Full,
    Limited,
}

/// Plane layout. The variants are those of av1-rs `enc::Layout`, so a caller maps them one to
/// one. `Yuv420` chroma is `w.div_ceil(2)` by `h.div_ceil(2)`, each sample the average of the 2x2
/// block of the full-resolution Cb or Cr (an odd last column or row averages what exists); the
/// siting is centred, as in JPEG. AV1 cannot signal centred siting: write
/// `chroma_sample_position` 0 (unknown).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    Yuv420,
    Yuv444,
    /// Y only; the Cb and Cr planes are not touched.
    Mono,
}

/// A 16-bit interleaved raster: `channels` is 3 (RGB) or 4 (RGBA), `stride` is in samples, and
/// each sample has `depth` bits (8 to 16; a sample above `2^depth - 1` counts as `2^depth - 1`).
#[derive(Debug, Clone, Copy)]
pub struct Plane16<'a> {
    pub pix: &'a [u16],
    pub w: usize,
    pub h: usize,
    pub stride: usize,
    pub channels: usize,
    pub depth: u8,
}

/// The destination of [`ycbcr()`] and [`ycbcr16`]: one `u16` per sample at every depth, strides in
/// samples, as av1-rs `Image`.
#[derive(Debug)]
pub struct YCbCrMut<'a> {
    /// Y, Cb, Cr. For `Layout::Mono` the Cb and Cr planes are not touched and may be `&mut []`.
    pub planes: [&'a mut [u16]; 3],
    /// Row strides of the three planes; ignored for a plane that is not used.
    pub strides: [usize; 3],
    /// Alpha plane and its stride, written full range at `depth` (the source alpha scaled to the
    /// depth, never premultiplied); needs a 4-channel source. `None` drops the alpha.
    pub alpha: Option<(&'a mut [u16], usize)>,
    /// Output bit depth: 8, 10 or 12.
    pub depth: u8,
    pub layout: Layout,
    pub matrix: Matrix,
    pub range: Range,
}

/// What one plane's pass needs: the weights of R, G, B, A (`t = sum k[c] * x[c]`, in units of
/// `2^-sh` of an output step), the offset added after the shift, the output maximum, and the
/// source maximum `ms` that a sample is clamped to.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Coef {
    pub k: [i32; 4],
    pub off: i32,
    pub max: i32,
    pub sh: u32,
    pub ms: u32,
}

/// `round(num * scale * 2^sh / (den * ms))`, half away from zero. `|num * scale| << sh` is below
/// 2^48, so i64 is exact.
fn q(num: i64, den: i64, scale: i64, sh: u32, ms: i64) -> i32 {
    let n = (num.abs() * scale) << sh;
    let m = (2 * n + den * ms) / (2 * den * ms);
    (if num < 0 { -m } else { m }) as i32
}

/// The coefficients of Y, Cb, Cr and alpha for source depth `s` and output depth `d`.
pub(crate) fn coefs(m: Matrix, r: Range, d: u32, s: u32) -> [Coef; 4] {
    const ONE: i64 = 10_000;
    let (kr, kb) = match m {
        Matrix::Bt601 => (2990, 1140),
        Matrix::Bt709 => (2126, 722),
        Matrix::Bt2020Ncl => (2627, 593),
    };
    let kg = ONE - kr - kb;
    let sh = 30 - d;
    let ms = (1i64 << s) - 1;
    let full = (1i64 << d) - 1;
    let (ys, cs, yoff) = match r {
        Range::Full => (full, full, 0),
        Range::Limited => (219 << (d - 8), 224 << (d - 8), 16 << (d - 8)),
    };
    let coef = |k: [i32; 4], off: i64| Coef {
        k,
        off: off as i32,
        max: full as i32,
        sh,
        ms: ms as u32,
    };
    let t = |num: i64, den: i64, scale: i64| q(num, den, scale, sh, ms);
    let (db, dr) = (2 * (ONE - kb), 2 * (ONE - kr));
    let mid = 1i64 << (d - 1);
    [
        coef([t(kr, ONE, ys), t(kg, ONE, ys), t(kb, ONE, ys), 0], yoff),
        coef([t(-kr, db, cs), t(-kg, db, cs), t(1, 2, cs), 0], mid),
        coef([t(1, 2, cs), t(-kg, dr, cs), t(-kb, dr, cs), 0], mid),
        coef([0, 0, 0, t(1, 1, full)], 0),
    ]
}

/// A source raster of any sample type.
#[derive(Clone, Copy)]
struct Src<'a, T> {
    pix: &'a [T],
    stride: usize,
    w: usize,
    h: usize,
    ch: usize,
}

/// `(dst, src, channels, coef) -> outputs done`: see `Kernels::ycc`.
type FullKernel<T> = fn(&mut [u16], &[T], usize, &Coef) -> usize;
/// `(dst, row0, row1, channels, coef) -> outputs done`: see `Kernels::ycc420`.
type SubKernel<T> = fn(&mut [u16], &[T], &[T], usize, &Coef) -> usize;

#[derive(Clone, Copy)]
struct Simd<T> {
    full: Option<FullKernel<T>>,
    sub: Option<SubKernel<T>>,
}

/// `sum k[c] * min(x[c], ms)` of one pixel (`px` has the source channels).
fn dot<T: Copy + Into<i32>>(px: &[T], c: &Coef) -> i32 {
    let ms = c.ms as i32;
    px.iter()
        .zip(c.k)
        .map(|(&v, k)| {
            let x: i32 = v.into();
            k * x.min(ms)
        })
        .sum()
}

/// `t` (in units of `2^-sh`) to an output sample: round half up, add the offset, clamp.
fn finish(t: i32, c: &Coef) -> u16 {
    (((t + (1 << (c.sh - 1))) >> c.sh) + c.off).clamp(0, c.max) as u16
}

/// The scalar reference: `out.len()` samples from the first `out.len()` pixels of `src`.
pub(crate) fn row_full<T: Copy + Into<i32>>(out: &mut [u16], src: &[T], ch: usize, c: &Coef) {
    // A constant channel count lets the compiler unroll `dot` and vectorize the row.
    if ch == 3 {
        row_full_c::<T, 3>(out, src, c);
    } else {
        row_full_c::<T, 4>(out, src, c);
    }
}

fn row_full_c<T: Copy + Into<i32>, const CH: usize>(out: &mut [u16], src: &[T], c: &Coef) {
    for (o, px) in out.iter_mut().zip(src.as_chunks::<CH>().0) {
        *o = finish(dot(px, c), c);
    }
}

/// The scalar reference for 4:2:0: `out[j]` is chroma column `first + j` of the rows `r0` and
/// `r1` (`w` pixels each). Each pixel's `t` is divided by 4 (floor) before the sum, so the sum
/// stays in i32; the last column, and `r1` at the last row, repeat, which averages what exists.
pub(crate) fn row_sub<T: Copy + Into<i32>>(
    out: &mut [u16],
    first: usize,
    rows: (&[T], &[T]),
    (w, ch): (usize, usize),
    c: &Coef,
) {
    // As `row_full`: the channel count is 3 or 4.
    if ch == 3 {
        row_sub_c::<T, 3>(out, first, rows, w, c);
    } else {
        row_sub_c::<T, 4>(out, first, rows, w, c);
    }
}

fn row_sub_c<T: Copy + Into<i32>, const CH: usize>(
    out: &mut [u16],
    first: usize,
    (r0, r1): (&[T], &[T]),
    w: usize,
    c: &Coef,
) {
    let (r0, r1) = (&r0.as_chunks::<CH>().0[..w], &r1.as_chunks::<CH>().0[..w]);
    for (j, o) in out.iter_mut().enumerate() {
        let x0 = 2 * (first + j);
        let x1 = (x0 + 1).min(w - 1);
        let mut sum = 0;
        for r in [r0, r1] {
            for x in [x0, x1] {
                sum += dot(&r[x], c) >> 2;
            }
        }
        *o = finish(sum, c);
    }
}

/// One output plane of `cols` by `rows` samples: 1:1 with the source (`sub` false) or the 4:2:0
/// reduction of it.
fn pass<T: Copy + Into<i32> + Sync>(
    out: &mut [u16],
    stride: usize,
    (cols, rows): (usize, usize),
    sub: bool,
    (s, c, simd): (Src<T>, &Coef, Simd<T>),
    ctx: Ctx,
) -> Result<(), Error> {
    let kernel = if sub {
        simd.sub.is_some()
    } else {
        simd.full.is_some()
    };
    // Not measured: the weights are as `luma`'s, doubled for 4:2:0 (two rows, four pixels each).
    let one = if kernel { simd_row_work(cols) } else { cols };
    let work = if sub { 2 * one } else { one };
    let need = (rows - 1) * stride + cols;
    let row_len = s.w * s.ch;
    ctx.bud
        .par_rows(&mut out[..need], (stride, rows, work), |band, y0, y1| {
            for y in y0..y1 {
                cancelled(ctx.cancel)?;
                let o = &mut band[(y - y0) * stride..][..cols];
                if sub {
                    let r0 = &s.pix[2 * y * s.stride..][..row_len];
                    let r1 = &s.pix[(2 * y + 1).min(s.h - 1) * s.stride..][..row_len];
                    let done = simd.sub.map_or(0, |f| f(o, r0, r1, s.ch, c));
                    row_sub(&mut o[done..], done, (r0, r1), (s.w, s.ch), c);
                } else {
                    let px = &s.pix[y * s.stride..][..row_len];
                    let done = simd.full.map_or(0, |f| f(o, px, s.ch, c));
                    row_full(&mut o[done..], &px[done * s.ch..], s.ch, c);
                }
            }
            Ok(())
        })
}

/// Converts interleaved 8-bit RGB (3 channels) or RGBA (4) to Y'CbCr planes of `u16`, for an
/// AV1 encoder (av1-rs `Image`). The matrix, range, depth (8, 10, 12) and layout are in `dst`.
///
/// Arithmetic: i32 fixed point with the coefficients rounded to `2^-(30 - depth)` of an output
/// step; Y, Cb, Cr and alpha are each within 1 LSB of the real-number formula (within
/// 0.5 + 0.0015 for an 8-bit source, see the module doc), and equal to it rounded half up unless
/// the exact value is within that margin of a tie. 4:2:0 averages the per-pixel Cb and Cr (not the RGB), the same
/// as libavif's default; the pixels' values are divided by 4 before the sum, which adds at most
/// `3 * 2^-(30 - depth)`. Alpha is scaled to the depth and never premultiplied. Gamma is not
/// touched.
///
/// For the encoder's colour info: matrix coefficients (H.273) Bt601 is 6, Bt709 is 1, Bt2020Ncl
/// is 9; `color_range` is full for `Range::Full`; for 4:2:0 write `chroma_sample_position` 0
/// (unknown), because the siting is centred and AV1 can signal only unknown, vertical or
/// colocated. av1-rs takes depth 8 or 10 today; 12 is produced for later.
///
/// Limits: `max_pixels` (`w * h`), `max_output` (2 bytes per sample over every plane written, as
/// columns times rows, without padding). It allocates nothing, so `max_alloc` does not apply. Each
/// output plane is its own pass over up to `max_threads` threads (1 touches no pool), splitting
/// whole rows (pairs of source rows for 4:2:0 chroma), with the same output for every count. The
/// flag is checked per output row of each pass, so after [`Error::Cancelled`] the planes may be
/// partly written, Y complete while Cb is not.
///
/// SIMD: AVX2 (and so AVX-512) does the 8-bit source; the NEON tier and the 16-bit source run the
/// scalar code.
///
/// # Errors
///
/// - [`Error::Invalid`]: a bad source plane (zero size, channels not 3 or 4, stride below the
///   row, a buffer too short), a depth other than 8, 10 or 12, a destination plane too small
///   for its size and stride, or an alpha plane with a 3-channel source.
/// - [`Error::PixelLimit`]: the source has more than `max_pixels` pixels.
/// - [`Error::OutputLimit`]: the planes written are more than `max_output` bytes.
/// - [`Error::Cancelled`]: the flag was set; the planes may be partly written.
pub fn ycbcr(
    dst: &mut YCbCrMut,
    src: &Plane,
    lim: &Limits,
    cancel: &AtomicBool,
) -> Result<(), Error> {
    ycbcr_with(dst, src, lim, cancel, &Budget::new(lim))
}

pub(crate) fn ycbcr_with(
    dst: &mut YCbCrMut,
    src: &Plane,
    lim: &Limits,
    cancel: &AtomicBool,
    bud: &Budget,
) -> Result<(), Error> {
    let k = simd::kernels();
    let simd = Simd {
        full: k.and_then(|k| k.ycc),
        sub: k.and_then(|k| k.ycc420),
    };
    let s = Src {
        pix: src.pix,
        stride: src.stride,
        w: src.w,
        h: src.h,
        ch: src.channels,
    };
    run(dst, (s, 8), simd, lim, Ctx { bud, cancel })
}

/// [`ycbcr()`] for a 16-bit source (for example a 16-bit PNG): `src.depth` (8 to 16) is the bit
/// depth of the samples, which are scaled to the output depth. A sample above `2^depth - 1`
/// counts as `2^depth - 1`. Everything else is as [`ycbcr()`], except that it has no SIMD tier.
///
/// # Errors
///
/// As [`ycbcr()`], and [`Error::Invalid`] for a `src.depth` outside 8 to 16.
pub fn ycbcr16(
    dst: &mut YCbCrMut,
    src: &Plane16,
    lim: &Limits,
    cancel: &AtomicBool,
) -> Result<(), Error> {
    ycbcr16_with(dst, src, lim, cancel, &Budget::new(lim))
}

pub(crate) fn ycbcr16_with(
    dst: &mut YCbCrMut,
    src: &Plane16,
    lim: &Limits,
    cancel: &AtomicBool,
    bud: &Budget,
) -> Result<(), Error> {
    if !(8..=16).contains(&src.depth) {
        return Err(Error::Invalid("source depth not 8 to 16"));
    }
    let s = Src {
        pix: src.pix,
        stride: src.stride,
        w: src.w,
        h: src.h,
        ch: src.channels,
    };
    let simd = Simd {
        full: None,
        sub: None,
    };
    run(dst, (s, src.depth), simd, lim, Ctx { bud, cancel })
}

fn run<T: Copy + Into<i32> + Sync>(
    dst: &mut YCbCrMut,
    (s, sdepth): (Src<T>, u8),
    simd: Simd<T>,
    lim: &Limits,
    ctx: Ctx,
) -> Result<(), Error> {
    let (w, h) = (s.w, s.h);
    // Geometry first, then the limits, as `check`.
    if w == 0 || h == 0 || (s.ch != 3 && s.ch != 4) {
        return Err(Error::Invalid("bad width, height or channels"));
    }
    Dims {
        w,
        h,
        stride: s.stride,
        channels: s.ch,
        len: s.pix.len(),
    }
    .fits()?;
    if !matches!(dst.depth, 8 | 10 | 12) {
        return Err(Error::Invalid("output depth not 8, 10 or 12"));
    }
    let (cw, chh) = if dst.layout == Layout::Yuv420 {
        (w.div_ceil(2), h.div_ceil(2))
    } else {
        (w, h)
    };
    let plane = |len: usize, stride: usize, cols: usize, rows: usize| {
        Dims {
            w: cols,
            h: rows,
            stride,
            channels: 1,
            len,
        }
        .validate()
    };
    plane(dst.planes[0].len(), dst.strides[0], w, h)?;
    if dst.layout != Layout::Mono {
        for p in [1, 2] {
            plane(dst.planes[p].len(), dst.strides[p], cw, chh)?;
        }
    }
    if let Some((a, stride)) = &dst.alpha {
        if s.ch != 4 {
            return Err(Error::Invalid("alpha needs a 4-channel source"));
        }
        plane(a.len(), *stride, w, h)?;
    }
    let pixels = w as u64 * h as u64;
    if pixels > lim.max_pixels {
        return Err(Error::PixelLimit {
            got: pixels,
            max: lim.max_pixels,
        });
    }
    let count = |cols: usize, rows: usize| (cols as u64).saturating_mul(rows as u64);
    let mut samples = count(w, h);
    if dst.layout != Layout::Mono {
        samples = samples.saturating_add(count(cw, chh).saturating_mul(2));
    }
    if dst.alpha.is_some() {
        samples = samples.saturating_add(count(w, h));
    }
    let out = samples.saturating_mul(2);
    if out > lim.max_output {
        return Err(Error::OutputLimit {
            got: out,
            max: lim.max_output,
        });
    }

    let co = coefs(
        dst.matrix,
        dst.range,
        u32::from(dst.depth),
        u32::from(sdepth),
    );
    let strides = dst.strides;
    let sub = dst.layout == Layout::Yuv420;
    let [y, cb, cr] = &mut dst.planes;
    pass(y, strides[0], (w, h), false, (s, &co[0], simd), ctx)?;
    if dst.layout != Layout::Mono {
        pass(cb, strides[1], (cw, chh), sub, (s, &co[1], simd), ctx)?;
        pass(cr, strides[2], (cw, chh), sub, (s, &co[2], simd), ctx)?;
    }
    if let Some((a, stride)) = &mut dst.alpha {
        pass(a, *stride, (w, h), false, (s, &co[3], simd), ctx)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const MATRICES: [Matrix; 3] = [Matrix::Bt601, Matrix::Bt709, Matrix::Bt2020Ncl];
    const RANGES: [Range; 2] = [Range::Full, Range::Limited];

    /// Every (matrix, range, source depth, output depth): the coefficients cannot overflow, and
    /// each is within half a unit of the real one, which bounds the error as the docs say.
    #[test]
    fn coefficients_fit_and_are_close() {
        let mut worst = 0f64;
        for m in MATRICES {
            let (kr, kb) = match m {
                Matrix::Bt601 => (0.299, 0.114),
                Matrix::Bt709 => (0.2126, 0.0722),
                Matrix::Bt2020Ncl => (0.2627, 0.0593),
            };
            for r in RANGES {
                for s in 8..=16u32 {
                    for d in [8u32, 10, 12] {
                        let co = coefs(m, r, d, s);
                        let ms = f64::from((1u32 << s) - 1);
                        let (full, sc) = (f64::from((1u32 << d) - 1), f64::from(1u32 << (d - 8)));
                        let (ys, cs) = match r {
                            Range::Full => (full, full),
                            Range::Limited => (219.0 * sc, 224.0 * sc),
                        };
                        let kg = 1.0 - kr - kb;
                        let real = [
                            [kr * ys, kg * ys, kb * ys],
                            [
                                -kr / (2.0 * (1.0 - kb)) * cs,
                                -kg / (2.0 * (1.0 - kb)) * cs,
                                0.5 * cs,
                            ],
                            [
                                0.5 * cs,
                                -kg / (2.0 * (1.0 - kr)) * cs,
                                -kb / (2.0 * (1.0 - kr)) * cs,
                            ],
                        ];
                        let unit = f64::from(1u32 << (30 - d));
                        let eps = 1.5 * ms * 2f64.powi(d as i32 - 30);
                        for (c, want) in co.iter().zip(real) {
                            let mut err = 0.0;
                            for (&k, w) in c.k.iter().zip(want) {
                                assert!(i64::from(k).abs() < (1 << 30) + 2, "{m:?} {r:?} {s} {d}");
                                err += (f64::from(k) - w * unit / ms).abs() * ms / unit;
                            }
                            assert!(err <= eps + 1e-12, "{m:?} {r:?} {s} {d}: {err} > {eps}");
                            worst = worst.max(err);
                        }
                        for c in &co {
                            let sum: i64 = c.k.iter().map(|&k| i64::from(k).abs()).sum();
                            let top = sum * i64::from(c.ms) + (1i64 << (c.sh - 1));
                            assert!(top < 1 << 31, "{m:?} {r:?} {s} {d}: {top}");
                        }
                        // Alpha: one coefficient, half a unit off at most.
                        let a = f64::from(co[3].k[3]) - full * unit / ms;
                        assert!(a.abs() <= 0.5 + 1e-12, "alpha {s} {d}");
                    }
                }
            }
        }
        eprintln!("worst coefficient error term: {worst}");
    }

    fn one(c: &Coef, px: &[u8]) -> u16 {
        let mut o = [0u16];
        row_full(&mut o, px, px.len(), c);
        o[0]
    }

    /// Grey is neutral for every grey level, white and black land on the range ends, and
    /// full-range Cb of pure blue is clamped to the maximum.
    #[test]
    fn exact_values() {
        for m in MATRICES {
            for d in [8u32, 10, 12] {
                let sc = 1u16 << (d - 8);
                let max = (1u16 << d) - 1;
                for r in RANGES {
                    let co = coefs(m, r, d, 8);
                    for g in 0..=255u8 {
                        assert_eq!(one(&co[1], &[g, g, g]), 128 * sc, "{m:?} {r:?} {d} {g}");
                        assert_eq!(one(&co[2], &[g, g, g]), 128 * sc, "{m:?} {r:?} {d} {g}");
                    }
                    let (black, white) = match r {
                        Range::Full => (0, max),
                        Range::Limited => (16 * sc, 235 * sc),
                    };
                    assert_eq!(one(&co[0], &[0, 0, 0]), black, "{m:?} {r:?} {d}");
                    assert_eq!(one(&co[0], &[255, 255, 255]), white, "{m:?} {r:?} {d}");
                }
                let co = coefs(m, Range::Full, d, 8);
                assert_eq!(one(&co[1], &[0, 0, 255]), max);
                assert_eq!(one(&co[2], &[255, 0, 0]), max);
            }
        }
    }

    /// Alpha is the identity at the source depth and the rounded scale otherwise.
    #[test]
    fn alpha_scale() {
        for d in [8u32, 10, 12] {
            let max = (1u64 << d) - 1;
            for s in 8..=16u32 {
                let co = coefs(Matrix::Bt709, Range::Full, d, s);
                let ms = (1u64 << s) - 1;
                for a in [0, 1, 2, 77, 127, 128, 200, ms / 2, ms - 1, ms] {
                    let a = a.min(ms);
                    let mut o = [0u16];
                    let px = [0i32, 0, 0, a as i32];
                    let t = dot(&px, &co[3]);
                    o[0] = finish(t, &co[3]);
                    if s == d {
                        assert_eq!(u64::from(o[0]), a, "s {s} d {d}");
                    }
                    let want = (2 * a * max + ms) / (2 * ms);
                    assert!(u64::from(o[0]).abs_diff(want) <= 1, "s {s} d {d} a {a}");
                }
            }
        }
    }
}
