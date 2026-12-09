#![no_main]
use libfuzzer_sys::fuzz_target;
use raster::{Layout, Matrix, Plane16, Range, YCbCrMut};

include!("common.rs");

/// A `cols * rows` `u16` plane with `pad` spare samples per row, all 0xEEEE.
fn blank16(cols: usize, rows: usize, pad: usize) -> (Vec<u16>, usize) {
    let stride = cols + pad;
    (vec![0xEEEE; (rows - 1) * stride + cols], stride)
}

/// Every spare sample at the end of a row is still 0xEEEE.
fn padding_kept(v: &[u16], stride: usize, cols: usize, rows: usize) {
    for y in 0..rows - 1 {
        assert!(
            v[y * stride + cols..(y + 1) * stride]
                .iter()
                .all(|&s| s == 0xEEEE),
            "padding written"
        );
    }
}

// data = [w][h][pad][mode][mode2][samples...]. mode: bit 0 is RGB or RGBA, bits 1-2 the layout,
// bits 3-4 the matrix, bit 5 the range, bit 6 an alpha plane, bit 7 a 16-bit source. mode2: bits 0-1
// the output depth (8, 10, 12), bits 2-5 the source depth of a 16-bit source (8 to 16). It must
// succeed and leave the padding alone, and the planes must be the same from the SIMD tier and the
// scalar code (`force_scalar`, fuzzing builds only) and from 1 and 4 threads. Not in `ops`: that
// is the Go oracle's format.
fuzz_target!(|data: &[u8]| {
    check_tier();
    let Some((&[w, h, pad, mode, mode2], rest)) = data.split_first_chunk::<5>() else {
        return;
    };
    let (w, h, pad) = (
        usize::from(w) % 130 + 1,
        usize::from(h) % 6 + 1,
        usize::from(pad),
    );
    let ch = 3 + usize::from(mode & 1);
    let layout = [Layout::Yuv420, Layout::Yuv444, Layout::Mono][usize::from((mode >> 1) & 3) % 3];
    let matrix =
        [Matrix::Bt601, Matrix::Bt709, Matrix::Bt2020Ncl][usize::from((mode >> 3) & 3) % 3];
    let range = if mode & 0x20 == 0 {
        Range::Full
    } else {
        Range::Limited
    };
    let alpha = ch == 4 && mode & 0x40 != 0;
    let wide = mode & 0x80 != 0;
    let depth = [8u8, 10, 12][usize::from(mode2 & 3) % 3];
    let sdepth = 8 + ((mode2 >> 2) & 15) % 9;
    let (cw, chh) = if layout == Layout::Yuv420 {
        (w.div_ceil(2), h.div_ceil(2))
    } else {
        (w, h)
    };
    let spad = pad % 5;
    let (src8, ss) = source(rest, w, h, ch, spad);
    let src16: Vec<u16> = src8
        .iter()
        .enumerate()
        .map(|(i, &b)| u16::from_le_bytes([b, src8[(i * 7 + 3) % src8.len()]]))
        .collect();
    let run = |threads: usize, scalar: bool| {
        raster::force_scalar(scalar);
        let lim = Limits {
            max_threads: threads,
            ..Limits::default()
        };
        let (mut y, ys) = blank16(w, h, pad % 3);
        let (mut cb, cbs) = blank16(cw, chh, pad % 2);
        let (mut cr, crs) = blank16(cw, chh, pad % 4);
        let (mut a, a_s) = blank16(w, h, pad % 3);
        let mut dst = YCbCrMut {
            planes: if layout == Layout::Mono {
                [&mut y[..], &mut cb[..0], &mut cr[..0]]
            } else {
                [&mut y[..], &mut cb[..], &mut cr[..]]
            },
            strides: [ys, cbs, crs],
            alpha: if alpha { Some((&mut a[..], a_s)) } else { None },
            depth,
            layout,
            matrix,
            range,
        };
        let r = if wide {
            let s = Plane16 {
                pix: &src16,
                w,
                h,
                stride: ss,
                channels: ch,
                depth: sdepth,
            };
            raster::ycbcr16(&mut dst, &s, &lim, &no_cancel())
        } else {
            let s = Plane {
                pix: &src8,
                w,
                h,
                stride: ss,
                channels: ch,
            };
            raster::ycbcr(&mut dst, &s, &lim, &no_cancel())
        };
        raster::force_scalar(false);
        r.unwrap();
        padding_kept(&y, ys, w, h);
        if layout == Layout::Mono {
            // Mono leaves Cb and Cr alone (here they were not even passed).
            assert!(cb.iter().chain(&cr).all(|&s| s == 0xEEEE));
        } else {
            padding_kept(&cb, cbs, cw, chh);
            padding_kept(&cr, crs, cw, chh);
        }
        if alpha {
            padding_kept(&a, a_s, w, h);
        }
        (y, cb, cr, a)
    };
    let want = run(1, false);
    assert!(want == run(1, true), "tier differs from scalar");
    assert!(want == run(4, false), "threads differ");
});
