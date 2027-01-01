# Threading

Every kernel splits its destination rows into bands, one per thread:

- `scale2to1` and `luma`: bands of whole destination rows.
- `rotate90`: bands of whole 16-row tile bands of the destination, so tiles are never cut.
- `ycbcr`, `ycbcr16`: one pass per output plane (Y, then Cb, Cr, then alpha), each a split of that
  plane's rows (pairs of source rows for 4:2:0 chroma). The source is read once per plane; a
  single fused pass would need a splitter over several slices.
- `resample`: the horizontal pass over rows of the intermediate plane, the vertical pass over
  rows of the destination; the vertical bands need an accumulator row each (see `max_alloc` in limits.md).

A band has at least about 32 us of work (see limits.md), so small images never leave the calling thread and
never build the shared pool. Bands write disjoint rows, so the output does not depend on how the
rows are split.

A call made on a rayon worker thread (of any pool: inside a parallel iterator, `scope`, `spawn`
or `install`) runs on that thread alone, whatever `max_threads` and `pool` say. A worker waiting
for bands would run other queued jobs of its own pool, nesting calls on one stack until it
overflows. So one large image processed from inside a rayon job does not split.
