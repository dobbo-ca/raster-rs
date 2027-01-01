//! A call made on a worker of the caller's own rayon pool must not start the caller's other queued
//! jobs while it waits for its bands: they would nest on one stack until it overflows.

#![cfg(feature = "rayon")]

mod common;
use common::*;
use raster::{Limits, ThreadPool, resample, rotate90};
use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

thread_local!(static DEPTH: Cell<usize> = const { Cell::new(0) });

#[test]
fn call_on_a_rayon_worker_does_not_run_other_jobs() {
    let lim = Limits {
        max_threads: 2,
        pool: Some(ThreadPool::new(1).unwrap()),
        ..Limits::default()
    };
    let grey = plane(1, 512, 512, 1, 0);
    let rgb = plane(2, 512, 512, 3, 0);
    let deepest = AtomicUsize::new(0);
    let callers = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    callers.scope(|s| {
        for i in 0..200 {
            let (lim, grey, rgb, deepest) = (&lim, &grey, &rgb, &deepest);
            s.spawn(move |_| {
                let d = DEPTH.get() + 1;
                DEPTH.set(d);
                deepest.fetch_max(d, Relaxed);
                if i % 2 == 0 {
                    let mut dst = blank(256, 256, 1, 0);
                    resample(&mut dst.plane_mut(), &grey.plane(), lim, &NO_CANCEL).unwrap();
                } else {
                    let mut dst = blank(512, 512, 3, 0);
                    rotate90(&mut dst.plane_mut(), &rgb.plane(), true, lim, &NO_CANCEL).unwrap();
                }
                DEPTH.set(d - 1);
            });
        }
    });
    assert_eq!(deepest.into_inner(), 1, "calls nested on one stack");
}
