# R0 desktop replay

Run from the root with the locked Rust ManifoldX environment, a real desktop surface and the
five-file pack from the frame audit. The script verifies the pack hashes and records the native
extension hash. Use the same binary and GPU settings for all runs. Set `OPENBLAS_NUM_THREADS=1`
and a fresh output directory. No files are written to the pack.

```bash
PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 uv run --locked python bench/r0_trace.py PACK urban baseline OUT.json.gz
```

Replay each of `urban`, `zoom` and `teleport` in modes `baseline`, `gpu` and `trace`.
Repeat with identical inputs and interleave modes to detect drift. Use `urban control` to
validate an extra, deliberately sleeping scheduler callback. The verifier expects exactly one
extra callback per presented frame and checks its minimum elapsed duration. The same verifier
expects zero control callbacks in ordinary traces.

The desktop is 1920 × 1080 with all streaming layers, default renderer quality, immediate
presentation and a 30 Hz fixed simulation step. Frames 1–120 are fixed startup frames.
The urban case drives from the benchmark's Malecón coordinates on a straight 300 m route. Zoom
runs from 300 km to approximately 220 m and back above Havana. Teleport emits the game's event
for Santiago at the first frame after warmup. The input schedule is deterministic. Completion
of asynchronous work and settled state remain observations.

Use baseline to measure bounded native presentation with GPU timestamp queries disabled, GPU
mode to measure the cost of enabling query collection, and trace to measure the extra cost of
debug timing, the profiler and frame sampling together. Compare wall intervals after the
warmup in identical frame ranges. GPU queries cover the main render pass and share no
documented clock origin with Python. Native sample intervals refer to return from
`SurfaceTexture::present`. They measure presentation submission and elapsed intervals, with
no display scanout timestamp. Python spans use the monotonic wall clock and per-thread CPU
time. Frame metrics are matched to native presentation sequence, while a worker span's
frame field identifies the update active when it started. Frame 0 is outside the update
sequence. Worker completion can overlap later frames.

The raw gzip JSON keeps the bounded native desktop report, scheduler timings, per-thread
spans, streamer state at the beginning of each game frame and the input hashes. Rust
upload bytes in the desktop report measure work executed in rendering, while Python
streamer totals include queued writes. Read operations such as `stream_result` can
poll a receipt without finding one. Retire calls record requests. Future result spans
include reads of already-completed futures, so use nested condition waits and wall/CPU
time to inspect blocking. Nested spans overlap. Python finalizer spans cover visible
Python calls, and general Rust lock/barrier waits, implicit C-extension finalizers and
display completion remain outside this recorder's coverage.
