# Testing

Status: scalar, SIMD, threaded, with enforced resource limits, Go parity, fuzzing and a benchmark.
CI starts from a `/ci` comment on the PR (`pr.yml`, status `ci`). It runs fmt, clippy (x86_64 and aarch64), the tests on the detected tier, with `RASTER_SIMD=avx2`
and with `RASTER_SIMD=scalar`, the x86-64-v4 release tests, an aarch64 release build (`test` job), the
tests on a native arm64 runner (`arm64` job: NEON, then scalar), and the Go oracle against
`examples/oracle.rs` on the same inputs, four times: default threads, scalar tier, one thread, AVX2
tier (`parity` job; see `docs/parity.md`). The real-file quality check (`docs/quality.md`, run by
hand) compares seven outputs per tile with Go. `fuzz.yml` runs the fuzz targets weekly, and `bench.yml` (run by hand) the Go
and Rust benchmark side by side.
SIMD tiers in CI: scalar, AVX2 (x86_64) and NEON (aarch64) natively; the AVX-512 kernels under Intel
SDE (`avx512-sde`: the unit tests and the kernel tests of `tests/raster.rs` on `-spr` with
`RASTER_SIMD=avx512`, which fails on a CPU without AVX-512), and natively when the hosted runner has it.

| Function | What |
|---|---|
| `scale2to1` | exact 2:1 box, `(a+b+c+d+2)>>2` |
| `resample` | separable Catmull-Rom, Q14 taps, i32 accumulation |
| `luma` | RGB to grey, `(38R+75G+15B+64)>>7` |
| `rotate90` | quarter turn, clockwise or not |
| `ycbcr`, `ycbcr16` | RGB(A) to Y'CbCr `u16` planes; Rust only, no Go parity |

`ycbcr` and `ycbcr16` have no Go counterpart, so `tests/ycbcr.rs` holds every output to an f64
reference (the textbook formula with the decimal Kr and Kb, the 4:2:0 average over the pixels that
exist) instead: each output is within 0.5 + eps of the exact value, where eps is the bound proved in
`src/ycbcr.rs` (`1.5 (2^S - 1) 2^(D - 30)`, plus `3 * 2^(D - 30)` for 4:2:0), and equals the exact
value rounded half up whenever that is not within eps of a tie. It covers every matrix, range,
output depth (8, 10, 12) and source depth (8, 10, 12, 16) on pseudo-random pixels, all 125 edge
colours, samples above the source maximum, the 24 widths x heights 1, 2, 3, 5 x RGB and RGBA x
padding 0 and 3 x all layouts, the alpha rules, every invalid argument (the destination stays
untouched), the `max_pixels` and `max_output` boundaries and a pre-set cancel flag. The unit tests
in `src/ycbcr.rs` check the coefficients (no overflow, the error terms, exact grey, black, white
and alpha values). The SIMD tiers are held to the scalar code by `ycc_matches_scalar` and
`ycc420_matches_scalar` in `src/simd/mod.rs` (every Y'CbCr weight set, random, 0xff and 0 data,
offsets and sizes), by `tests/ycbcr.rs` running in CI on the detected tier, with `RASTER_SIMD=avx2`
and with `RASTER_SIMD=scalar`, and by the `ycbcr` fuzz target. The thread counts give the same planes
(`src/lib.rs`, `tests/ycbcr.rs`), a cancel mid-call keeps Y and the first Cb row
(`ycbcr_cancel_mid_call`), and `tests/alloc.rs` checks that `ycbcr` allocates nothing at one thread.


`tests/raster.rs` ports `raster_test.go`: exactness against the formulas at 24 widths and with row
padding, extremes, rotation, resample properties, invalid planes, limits, scratch bounds,
cancellation, and the 30 golden SHA-256 hashes (`tests/data/golden/hashes.txt`, copied from Go,
which generated them on amd64 with `-tags purego`). The fixtures (`tests/common`) reproduce Go's
xorshift pages exactly. Go's guard-page overread check has no scalar-Rust equivalent (slices are
bounds-checked). `TestImpl` is `tier_is_detected`.

The threading and limit tests: the output of every kernel is the same for 1 and several
thread counts (and 0, which is 1), and `resample`'s also for several `max_alloc`; the unit tests
read the charge ledger's peak against `max_alloc` and the live thread count against `max_threads`;
`tests/reuse_alloc.rs` runs one `Resampler` over many shapes and compares with the free `resample`; `tests/alloc.rs` counts every allocation (worker threads included) with a global allocator and
checks the peak against the need `resample` reports, at one and several threads;
`tests/shared_pool.rs` (its own binary, so no other test builds the pool first) checks that the
shared pool is not built by `max_threads: 1`, a caller's pool or a tiny image, and is built by the
first call that has work for a second thread.
