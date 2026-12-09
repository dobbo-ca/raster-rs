//! `ycbcr` and `ycbcr16`: RGB(A) to Y'CbCr. raster-go has no such kernel, so there is no Go parity
//! here: every output is held to an f64 reference computed from the textbook formula with the
//! decimal Kr and Kb, and the SIMD tiers are held to the scalar one by CI running this file on the
//! default tier, with `RASTER_SIMD=avx2` and with `RASTER_SIMD=scalar`.
use raster::{Error, Layout, Limits, Matrix, Plane, Plane16, Range, YCbCrMut, ycbcr, ycbcr16};
use std::sync::atomic::AtomicBool;

const MATRICES: [Matrix; 3] = [Matrix::Bt601, Matrix::Bt709, Matrix::Bt2020Ncl];
const RANGES: [Range; 2] = [Range::Full, Range::Limited];
const LAYOUTS: [Layout; 3] = [Layout::Yuv444, Layout::Yuv420, Layout::Mono];
const UNSET: u16 = 0xEEEE;
const WIDTHS: [usize; 24] = [
    1, 2, 3, 15, 16, 17, 18, 19, 31, 32, 33, 34, 35, 63, 64, 65, 66, 67, 127, 128, 129, 130, 255,
    257,
];

fn rng(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

#[derive(Clone, Copy)]
struct Case {
    m: Matrix,
    r: Range,
    /// Output depth.
    d: u32,
    /// Source depth (8 runs `ycbcr`, anything else `ycbcr16`).
    s: u32,
    layout: Layout,
    w: usize,
    h: usize,
    ch: usize,
    /// Spare samples at the end of each source and destination row.
    spad: usize,
    dpad: usize,
    alpha: bool,
}

fn case(
    m: Matrix,
    r: Range,
    d: u32,
    s: u32,
    layout: Layout,
    (w, h, ch): (usize, usize, usize),
) -> Case {
    Case {
        m,
        r,
        d,
        s,
        layout,
        w,
        h,
        ch,
        spad: 0,
        dpad: 0,
        alpha: ch == 4,
    }
}

/// The destination planes: Y, Cb, Cr (Mono's are scratch that must stay untouched) and alpha, with
/// the padding set to `UNSET` so that a stray write shows.
struct Planes {
    v: [Vec<u16>; 3],
    a: Vec<u16>,
    st: [usize; 3],
    ast: usize,
    /// Columns and rows of each plane in use.
    dims: [(usize, usize); 3],
}

impl Planes {
    fn new(c: &Case) -> Planes {
        let (cw, chh) = if c.layout == Layout::Yuv420 {
            (c.w.div_ceil(2), c.h.div_ceil(2))
        } else {
            (c.w, c.h)
        };
        let dims = match c.layout {
            Layout::Mono => [(c.w, c.h), (0, 0), (0, 0)],
            _ => [(c.w, c.h), (cw, chh), (cw, chh)],
        };
        let make = |(cols, rows): (usize, usize)| {
            if cols == 0 {
                (vec![UNSET; 16], 16)
            } else {
                let stride = cols + c.dpad;
                (vec![UNSET; (rows - 1) * stride + cols], stride)
            }
        };
        let [(y, ys), (cb, cbs), (cr, crs)] = dims.map(make);
        let (a, ast) = make((c.w, c.h));
        Planes {
            v: [y, cb, cr],
            a,
            st: [ys, cbs, crs],
            ast,
            dims,
        }
    }
}

/// Runs the case on `px` (`w * h * ch` samples, tight) with a source padded by `spad`.
fn call(c: &Case, px: &[u16], lim: &Limits, cancel: &AtomicBool) -> (Result<(), Error>, Planes) {
    let ss = c.w * c.ch + c.spad;
    let mut src = vec![UNSET; (c.h - 1) * ss + c.w * c.ch];
    for y in 0..c.h {
        src[y * ss..][..c.w * c.ch].copy_from_slice(&px[y * c.w * c.ch..][..c.w * c.ch]);
    }
    let mut p = Planes::new(c);
    let r = {
        let [y, cb, cr] = &mut p.v;
        let mut dst = YCbCrMut {
            planes: [&mut y[..], &mut cb[..], &mut cr[..]],
            strides: p.st,
            alpha: if c.alpha {
                Some((&mut p.a[..], p.ast))
            } else {
                None
            },
            depth: c.d as u8,
            layout: c.layout,
            matrix: c.m,
            range: c.r,
        };
        if c.s == 8 {
            let b: Vec<u8> = src.iter().map(|&v| v as u8).collect();
            let s = Plane {
                pix: &b,
                w: c.w,
                h: c.h,
                stride: ss,
                channels: c.ch,
            };
            ycbcr(&mut dst, &s, lim, cancel)
        } else {
            let s = Plane16 {
                pix: &src,
                w: c.w,
                h: c.h,
                stride: ss,
                channels: c.ch,
                depth: c.s as u8,
            };
            ycbcr16(&mut dst, &s, lim, cancel)
        }
    };
    (r, p)
}

/// The exact, unclamped Y, Cb, Cr of normalised R, G, B (0 to 1), from the textbook formula.
fn exact(m: Matrix, r: Range, d: u32, [rr, gg, bb]: [f64; 3]) -> [f64; 3] {
    let (kr, kb) = match m {
        Matrix::Bt601 => (0.299, 0.114),
        Matrix::Bt709 => (0.2126, 0.0722),
        Matrix::Bt2020Ncl => (0.2627, 0.0593),
    };
    let y = kr * rr + (1.0 - kr - kb) * gg + kb * bb;
    let cb = (bb - y) / (2.0 * (1.0 - kb));
    let cr = (rr - y) / (2.0 * (1.0 - kr));
    let sc = f64::from(1u32 << (d - 8));
    let full = f64::from((1u32 << d) - 1);
    let (ys, cs, yo) = match r {
        Range::Full => (full, full, 0.0),
        Range::Limited => (219.0 * sc, 224.0 * sc, 16.0 * sc),
    };
    let mid = f64::from(1u32 << (d - 1));
    [ys * y + yo, cs * cb + mid, cs * cr + mid]
}

/// `out` is within 0.5 + eps of the clamped exact value `v`, and equals its round half up unless
/// `v + 0.5` is within eps of an integer.
fn near(out: u16, v: f64, d: u32, eps: f64, what: &str) {
    let max = f64::from((1u32 << d) - 1);
    let got = f64::from(out);
    assert!(
        (got - v.clamp(0.0, max)).abs() <= 0.5 + eps + 1e-9,
        "{what}: out {out}, exact {v}"
    );
    let u = v + 0.5;
    if (u - u.round()).abs() > eps + 1e-9 {
        assert_eq!(got, u.floor().clamp(0.0, max), "{what}: exact {v}");
    }
}

/// Every output of `p` against the f64 reference of `px`, and the padding untouched.
fn verify(c: &Case, px: &[u16], p: &Planes) {
    let ms = f64::from((1u32 << c.s) - 1);
    let msu = ((1u32 << c.s) - 1) as u16;
    // The bound of the module doc: 1.5 (2^S - 1) 2^(D - 30), and for 4:2:0 3 * 2^(D - 30) more.
    let unit = 2f64.powi(c.d as i32 - 30);
    let eps = 1.5 * ms * unit;
    let sample =
        |x: usize, y: usize, k: usize| f64::from(px[(y * c.w + x) * c.ch + k].min(msu)) / ms;
    let ex = |x: usize, y: usize| {
        exact(
            c.m,
            c.r,
            c.d,
            [sample(x, y, 0), sample(x, y, 1), sample(x, y, 2)],
        )
    };
    let at = |k: usize, x: usize, y: usize| p.v[k][y * p.st[k] + x];
    let what = format!("{:?} {:?} d{} s{} w{} h{}", c.m, c.r, c.d, c.s, c.w, c.h);
    for y in 0..c.h {
        for x in 0..c.w {
            near(
                at(0, x, y),
                ex(x, y)[0],
                c.d,
                eps,
                &format!("{what} Y ({x},{y})"),
            );
            if c.alpha {
                let a = sample(x, y, 3) * f64::from((1u32 << c.d) - 1);
                let got = p.a[y * p.ast + x];
                near(got, a, c.d, eps, &format!("{what} A ({x},{y})"));
            }
        }
    }
    match c.layout {
        Layout::Yuv444 => {
            for y in 0..c.h {
                for x in 0..c.w {
                    for k in [1, 2] {
                        near(
                            at(k, x, y),
                            ex(x, y)[k],
                            c.d,
                            eps,
                            &format!("{what} C{k} ({x},{y})"),
                        );
                    }
                }
            }
        }
        Layout::Yuv420 => {
            for i in 0..c.h.div_ceil(2) {
                for j in 0..c.w.div_ceil(2) {
                    for k in [1, 2] {
                        let (mut sum, mut n) = (0.0, 0.0);
                        for y in (2 * i..2 * i + 2).filter(|&y| y < c.h) {
                            for x in (2 * j..2 * j + 2).filter(|&x| x < c.w) {
                                sum += ex(x, y)[k];
                                n += 1.0;
                            }
                        }
                        near(
                            at(k, j, i),
                            sum / n,
                            c.d,
                            eps + 3.0 * unit,
                            &format!("{what} C{k} 420 ({j},{i})"),
                        );
                    }
                }
            }
        }
        Layout::Mono => {
            for k in [1, 2] {
                assert!(
                    p.v[k].iter().all(|&v| v == UNSET),
                    "{what}: Mono wrote plane {k}"
                );
            }
        }
    }
    // Padding: the spare samples at the end of each row are not written.
    let mut planes: Vec<(&Vec<u16>, usize, (usize, usize))> =
        (0..3).map(|k| (&p.v[k], p.st[k], p.dims[k])).collect();
    if c.alpha {
        planes.push((&p.a, p.ast, (c.w, c.h)));
    }
    for (v, st, (cols, rows)) in planes {
        if cols == 0 {
            continue;
        }
        for y in 0..rows - 1 {
            assert!(
                v[y * st + cols..(y + 1) * st].iter().all(|&s| s == UNSET),
                "{what}: padding written"
            );
        }
    }
}

/// `n` pixels of `ch` samples at source depth `s`: noise, with one sample in eight random over
/// all of u16 (so above the depth's maximum, which counts as the maximum).
fn noise(seed: u64, n: usize, ch: usize, s: u32) -> Vec<u16> {
    let mut st = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let ms = (1u64 << s) - 1;
    (0..n * ch)
        .map(|_| {
            let r = rng(&mut st);
            if (9..16).contains(&s) && r >> 61 == 0 {
                (r >> 8) as u16
            } else {
                ((r >> 11) % (ms + 1)) as u16
            }
        })
        .collect()
}

fn lim() -> Limits {
    Limits::default()
}

fn go() -> AtomicBool {
    AtomicBool::new(false)
}

#[test]
fn random_pixels_every_matrix_range_depth() {
    for m in MATRICES {
        for r in RANGES {
            for d in [8, 10, 12] {
                for s in [8, 10, 12, 16] {
                    for layout in [Layout::Yuv444, Layout::Yuv420] {
                        let c = case(m, r, d, s, layout, (64, 64, 4));
                        let px = noise(u64::from(d * 100 + s), 64 * 64, 4, s);
                        let (res, p) = call(&c, &px, &lim(), &go());
                        assert_eq!(res, Ok(()));
                        verify(&c, &px, &p);
                    }
                }
            }
        }
    }
}

/// All 125 colours with channels in {0, 1, Ms/2, Ms-1, Ms}, as one row (and, alpha cycling, RGBA).
#[test]
fn edge_colours() {
    for m in MATRICES {
        for r in RANGES {
            for d in [8, 10, 12] {
                for s in [8, 10, 12, 16] {
                    let ms = (1u32 << s) - 1;
                    let vals = [0, 1, ms / 2, ms - 1, ms].map(|v| v as u16);
                    for ch in [3, 4] {
                        let mut px = Vec::new();
                        for (i, &rr) in vals.iter().enumerate() {
                            for &gg in &vals {
                                for &bb in &vals {
                                    px.extend([rr, gg, bb]);
                                    if ch == 4 {
                                        px.push(vals[(i + 1) % 5]);
                                    }
                                }
                            }
                        }
                        for layout in LAYOUTS {
                            let c = case(m, r, d, s, layout, (125, 1, ch));
                            let (res, p) = call(&c, &px, &lim(), &go());
                            assert_eq!(res, Ok(()));
                            verify(&c, &px, &p);
                        }
                    }
                }
            }
        }
    }
}

/// Widths that hit the SIMD steps and their tails, odd and even sizes, padded and tight, both
/// channel counts; the 8-bit source (SIMD) and a 12-bit one (scalar).
#[test]
fn sizes_and_padding() {
    for &w in &WIDTHS {
        for h in [1, 2, 3, 5] {
            for ch in [3, 4] {
                for pad in [0, 3] {
                    for layout in LAYOUTS {
                        for s in [8, 12] {
                            let mut c =
                                case(Matrix::Bt709, Range::Limited, 10, s, layout, (w, h, ch));
                            (c.spad, c.dpad) = (pad, pad);
                            let px = noise((w * 31 + h * 7 + ch) as u64, w * h, ch, s);
                            let (res, p) = call(&c, &px, &lim(), &go());
                            assert_eq!(res, Ok(()), "w {w} h {h} ch {ch} pad {pad}");
                            verify(&c, &px, &p);
                        }
                    }
                }
            }
        }
    }
}

/// An alpha plane needs RGBA; without one the alpha is dropped.
#[test]
fn alpha_rules() {
    let px = noise(1, 20 * 3, 3, 8);
    let mut c = case(Matrix::Bt601, Range::Full, 8, 8, Layout::Yuv444, (20, 3, 3));
    c.alpha = true;
    let (res, p) = call(&c, &px, &lim(), &go());
    assert_eq!(res, Err(Error::Invalid("alpha needs a 4-channel source")));
    assert!(p.v[0].iter().all(|&v| v == UNSET));
    let px = noise(2, 20 * 3, 4, 8);
    let mut c = case(Matrix::Bt601, Range::Full, 8, 8, Layout::Yuv444, (20, 3, 4));
    c.alpha = false;
    let (res, p) = call(&c, &px, &lim(), &go());
    assert_eq!(res, Ok(()));
    verify(&c, &px, &p);
    // Alpha at depth 8 from 8 bits is the identity.
    c.alpha = true;
    let (res, p) = call(&c, &px, &lim(), &go());
    assert_eq!(res, Ok(()));
    for (i, &a) in p.a.iter().enumerate() {
        assert_eq!(a, px[i * 4 + 3]);
    }
}

fn dst_of(p: &mut Planes, d: u8, layout: Layout, alpha: bool) -> YCbCrMut<'_> {
    let [y, cb, cr] = &mut p.v;
    YCbCrMut {
        planes: [&mut y[..], &mut cb[..], &mut cr[..]],
        strides: p.st,
        alpha: if alpha {
            Some((&mut p.a[..], p.ast))
        } else {
            None
        },
        depth: d,
        layout,
        matrix: Matrix::Bt709,
        range: Range::Full,
    }
}

fn untouched(p: &Planes) -> bool {
    p.v.iter()
        .chain([&p.a])
        .all(|v| v.iter().all(|&s| s == UNSET))
}

fn invalid(r: Result<(), Error>) {
    assert!(matches!(r, Err(Error::Invalid(_))), "{r:?}");
}

/// Every invalid argument is `Invalid` and leaves the destination untouched.
#[test]
fn invalid_arguments() {
    let (w, h) = (9usize, 5usize);
    let rgb = vec![7u8; w * h * 3];
    let rgba = vec![7u8; w * h * 4];
    let good = Plane {
        pix: &rgba,
        w,
        h,
        stride: w * 4,
        channels: 4,
    };
    let s3 = Plane {
        pix: &rgb,
        w,
        h,
        stride: w * 3,
        channels: 3,
    };
    // Planes for 4:2:0 with alpha, which `good` fills.
    let c = case(Matrix::Bt709, Range::Full, 8, 8, Layout::Yuv420, (w, h, 4));
    let mut p = Planes::new(&c);
    let r = ycbcr(
        &mut dst_of(&mut p, 8, Layout::Yuv420, true),
        &good,
        &lim(),
        &go(),
    );
    assert_eq!(r, Ok(()));

    let run = |s: &Plane, d: u8, layout: Layout, alpha: bool, edit: &dyn Fn(&mut Planes)| {
        let mut p = Planes::new(&c);
        edit(&mut p);
        let r = ycbcr(&mut dst_of(&mut p, d, layout, alpha), s, &lim(), &go());
        invalid(r);
        assert!(untouched(&p));
    };
    let none = |_: &mut Planes| {};
    // Source.
    let bad = [
        Plane { w: 0, ..good },
        Plane { h: 0, ..good },
        Plane {
            channels: 1,
            ..good
        },
        Plane {
            channels: 2,
            ..good
        },
        Plane {
            channels: 5,
            ..good
        },
        Plane {
            stride: w * 4 - 1,
            ..good
        },
        Plane {
            w: usize::MAX,
            ..good
        },
        Plane {
            pix: &rgba[..w * h * 4 - 1],
            ..good
        },
    ];
    for s in &bad {
        run(s, 8, Layout::Yuv420, true, &none);
    }
    // Destination.
    for d in [0u8, 7, 9, 11, 13, 16] {
        run(&good, d, Layout::Yuv420, true, &none);
    }
    run(&s3, 8, Layout::Yuv420, true, &none);
    for k in 0..3 {
        let cut = move |p: &mut Planes| {
            let n = p.v[k].len() - 1;
            p.v[k].truncate(n);
        };
        run(&good, 8, Layout::Yuv420, true, &cut);
    }
    run(&good, 8, Layout::Yuv420, true, &|p: &mut Planes| {
        p.a.truncate(p.a.len() - 1);
    });
    run(&good, 8, Layout::Yuv420, true, &|p: &mut Planes| {
        p.st[1] -= 1
    });
    run(&good, 8, Layout::Mono, false, &|p: &mut Planes| {
        p.st[0] -= 1
    });
    run(&good, 8, Layout::Yuv420, true, &|p: &mut Planes| p.ast -= 1);

    // 16-bit source: a depth outside 8 to 16, and a short buffer.
    let pix16 = vec![9u16; w * h * 3];
    let mut bad16 = vec![];
    for depth in [0u8, 7, 17, 255] {
        bad16.push(Plane16 {
            pix: &pix16,
            w,
            h,
            stride: w * 3,
            channels: 3,
            depth,
        });
    }
    bad16.push(Plane16 {
        pix: &pix16[1..],
        w,
        h,
        stride: w * 3,
        channels: 3,
        depth: 10,
    });
    for s in &bad16 {
        let mut p = Planes::new(&c);
        invalid(ycbcr16(
            &mut dst_of(&mut p, 8, Layout::Yuv420, false),
            s,
            &lim(),
            &go(),
        ));
        assert!(untouched(&p));
    }
}

/// `max_pixels` and `max_output` fail one past the boundary and pass on it, for every layout, with
/// and without alpha; the error carries the numbers.
#[test]
fn limits_at_the_boundary() {
    let (w, h) = (7usize, 5usize);
    let px = noise(3, w * h, 4, 8);
    for layout in LAYOUTS {
        for alpha in [false, true] {
            let mut c = case(Matrix::Bt709, Range::Limited, 10, 8, layout, (w, h, 4));
            c.alpha = alpha;
            let (cw, chh) = match layout {
                Layout::Yuv420 => (w.div_ceil(2), h.div_ceil(2)),
                _ => (w, h),
            };
            let mut samples = w * h;
            if layout != Layout::Mono {
                samples += 2 * cw * chh;
            }
            if alpha {
                samples += w * h;
            }
            let bytes = 2 * samples as u64;
            let ok = Limits {
                max_output: bytes,
                max_pixels: (w * h) as u64,
                ..lim()
            };
            let (res, p) = call(&c, &px, &ok, &go());
            assert_eq!(res, Ok(()), "{layout:?} alpha {alpha}");
            verify(&c, &px, &p);
            let tight = Limits {
                max_output: bytes - 1,
                ..ok.clone()
            };
            let (res, p) = call(&c, &px, &tight, &go());
            assert_eq!(
                res,
                Err(Error::OutputLimit {
                    got: bytes,
                    max: bytes - 1
                }),
                "{layout:?} alpha {alpha}"
            );
            assert!(untouched(&p));
            let tight = Limits {
                max_pixels: (w * h) as u64 - 1,
                ..ok
            };
            let (res, p) = call(&c, &px, &tight, &go());
            assert_eq!(
                res,
                Err(Error::PixelLimit {
                    got: (w * h) as u64,
                    max: (w * h) as u64 - 1
                })
            );
            assert!(untouched(&p));
        }
    }
}

/// A flag that is already set writes nothing.
#[test]
fn cancelled_writes_nothing() {
    let (w, h) = (100, 50);
    let px = noise(4, w * h, 4, 8);
    for layout in LAYOUTS {
        let c = case(Matrix::Bt601, Range::Full, 8, 8, layout, (w, h, 4));
        let (res, p) = call(&c, &px, &lim(), &AtomicBool::new(true));
        assert_eq!(res, Err(Error::Cancelled));
        assert!(untouched(&p));
    }
}

/// The same planes for 1 and several threads, a big image so that it splits.
#[test]
fn threads_agree() {
    let (w, h) = (700, 400);
    for (s, ch) in [(8, 4), (16, 3)] {
        for layout in [Layout::Yuv444, Layout::Yuv420] {
            let c = case(Matrix::Bt2020Ncl, Range::Limited, 12, s, layout, (w, h, ch));
            let px = noise(5, w * h, ch, s);
            let one = Limits {
                max_threads: 1,
                ..lim()
            };
            let (res, want) = call(&c, &px, &one, &go());
            assert_eq!(res, Ok(()));
            for t in [0, 2, 3, 8] {
                let l = Limits {
                    max_threads: t,
                    ..lim()
                };
                let (res, got) = call(&c, &px, &l, &go());
                assert_eq!(res, Ok(()));
                assert!(
                    got.v == want.v && got.a == want.a,
                    "threads {t} s {s} {layout:?}"
                );
            }
        }
    }
}
