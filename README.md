# raster-rs

8-bit grey and RGB raster kernels in Rust: exact 2:1 scale, separable Catmull-Rom resample, RGB
to luma and quarter-turn rotation, and RGB(A) to Y'CbCr planes for video encoders. A port of
[dobbo-ca/raster-go](https://github.com/dobbo-ca/raster-go) at f2cae8f. Output is bit-identical to
Go, except the Y'CbCr kernels, which Go does not have. Pure Rust; the only dependency is `rayon`.
MIT licensed.

```toml
raster = { git = "https://github.com/dobbo-ca/raster-rs" }
```

## Usage

```rust
use raster::{Limits, Plane, PlaneMut};
use std::sync::atomic::AtomicBool;

fn main() -> Result<(), raster::Error> {
    let (w, h) = (640, 480);
    let src_bytes = vec![128u8; w * h];
    let mut dst_bytes = vec![0u8; (w / 2) * (h / 2)];

    // A caller in a 2-CPU, 1 GiB pod: at most 2 threads and 768 MiB for the call.
    let limits = Limits { max_threads: 2, max_alloc: 768 << 20, ..Limits::default() };
    let cancel = AtomicBool::new(false);

    let src = Plane { pix: &src_bytes, w, h, stride: w, channels: 1 };
    let mut dst = PlaneMut { pix: &mut dst_bytes, w: w / 2, h: h / 2, stride: w / 2, channels: 1 };
    raster::scale2to1(&mut dst, &src, &limits, &cancel)?;
    Ok(())
}
```

## RGB(A) to Y'CbCr

`ycbcr` (8-bit RGB or RGBA) and `ycbcr16` (16-bit samples with a stated source depth of 8 to 16)
write Y, Cb and Cr as `u16` planes at bit depth 8, 10 or 12, one `u16` per sample at every depth,
with strides in samples, so a result maps onto an AV1 encoder's image (av1-rs `Image`) directly.
The destination (`YCbCrMut`) carries the layout (4:4:4, 4:2:0 or Y only), the matrix (BT.601,
BT.709, BT.2020 non-constant luminance), the range (full or limited) and an optional alpha plane,
which is the source alpha scaled to the output depth and never premultiplied. Gamma is not touched.

```rust
use raster::{Layout, Limits, Matrix, Plane, Range, YCbCrMut};
use std::sync::atomic::AtomicBool;

fn main() -> Result<(), raster::Error> {
    let (w, h) = (64, 48);
    let rgb = vec![128u8; w * h * 3];
    let mut y = vec![0u16; w * h];
    let mut cb = vec![0u16; (w / 2) * (h / 2)];
    let mut cr = vec![0u16; (w / 2) * (h / 2)];

    let src = Plane { pix: &rgb, w, h, stride: w * 3, channels: 3 };
    let mut dst = YCbCrMut {
        planes: [&mut y, &mut cb, &mut cr],
        strides: [w, w / 2, w / 2],
        alpha: None,
        depth: 10,
        layout: Layout::Yuv420,
        matrix: Matrix::Bt709,
        range: Range::Full,
    };
    raster::ycbcr(&mut dst, &src, &Limits::default(), &AtomicBool::new(false))?;
    // Grey is neutral: Cb and Cr are the mid value of 10 bits.
    assert_eq!((cb[0], cr[0]), (512, 512));
    Ok(())
}
```

- **Accuracy:** integer fixed point (i32, shift `30 - depth`), no floating point in the library.
  Every output is within 1 LSB of the real-number formula (at worst 0.5 plus 0.375 for a 16-bit
  source at 12 bits, 0.5 plus 0.0015 or less for an 8-bit one) and equals it rounded half up
  unless the exact value is within that margin of a tie.
- **4:2:0:** each chroma sample is the average of the 2x2 block of the full-resolution Cb or Cr
  (not of the RGB first, which would overflow i32; libavif's default does the same), and an odd
  last column or row averages the pixels that exist. The siting is centred, as in JPEG; AV1 cannot
  signal that, so the caller writes `chroma_sample_position` 0 (unknown).
- **For the encoder's colour info:** matrix coefficients (H.273) 6 for `Bt601`, 1 for `Bt709`, 9
  for `Bt2020Ncl`; full range for `Range::Full`. av1-rs takes depth 8 or 10 today; 12 is produced
  for later.
- **Speed:** the 8-bit source has AVX2 kernels (and AVX-512 hosts use them); the 16-bit source and
  NEON run the scalar code. Each plane is its own pass, split over `max_threads` by rows.
- **Limits:** `max_pixels` is `w * h`; `max_output` counts 2 bytes per sample of every plane
  written; nothing is allocated, so `max_alloc` does not apply.

## Resource limits

Every function takes a `Limits` and a cancel flag; there is no unlimited call.

| Field | Default |
|---|---|
| `max_pixels` | `1 << 26` |
| `max_alloc` | `1 << 28` (256 MiB) |
| `max_output` | `1 << 28` |
| `max_threads` | `available_parallelism()`, 1 if unknown |
| `pool` | `None`: the crate's shared pool |

`max_alloc` is the enforced peak working memory of one call. `max_threads: 1` spawns no thread. A
caller's `pool` wins over the lazy shared pool. Details: [docs/limits.md](docs/limits.md).

## Docs

- [Limits, errors, cancellation](docs/limits.md)
- [Threading](docs/threading.md)
- [Safety and SIMD](docs/safety.md)
- [Go parity](docs/parity.md) and [tests](docs/testing.md)
- [Real-file quality check](docs/quality.md)
- [Fuzzing](docs/fuzzing.md)
- [Benchmarks](docs/benchmarks.md)
- [Performance: build profile, reusing a `Resampler`, PGO](docs/performance.md)
- [Differences from Go](docs/go-differences.md)
- [Dependencies](docs/dependencies.md)
