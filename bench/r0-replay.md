# R0 desktop replay

Run from the root with the locked Rust ManifoldX environment, a 1920 × 1080 desktop
surface and the five-file pack from the frame audit. The script verifies the pack hashes
and records the native extension hash. Use the same binary, display, input pack, Python and
GPU settings for the paired runs. Reserve the GPU for one replay at a time.

```bash
PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 uv run --locked python bench/r0_trace.py PACK urban light OUT.json.gz
```

Replay `urban`, `zoom`, `teleport`, `contact`, `bridge` and `backlog` in modes
`baseline` and `light`, three pairs per scenario. Alternate the order within each pair
across repetitions. The default 720 frames leave 600 measured frames after 120 startup
frames. Report each run's p50/p95/p99/max and count above 16.67 ms and 33.33 ms. Report
`light / baseline` ratios per matched pair. `light-gpu` adds main-pass GPU queries and
reads the results after the bounded run. `gpu` enables just these queries. `trace` keeps
the full Python profiler and per-system native debug metrics for attribution.

The renderer uses immediate presentation, all streaming layers, default quality and a
30 Hz fixed simulation step. Urban drives from the Malecón on a 300 m path. Zoom flies from
300 km to approximately 220 m and back above Havana. Teleport emits the game's event for
Santiago at the first measured frame. Contact and bridge route through the archived
cemetery junction and Almendares bridge endpoints on the verified CTG. Backlog adds 350 ms
to each native-cell builder and starts the urban route early. The input schedule is fixed.
Asynchronous completion, the first observed movement and the first frame with the
streamers settled are observations. Light mode samples position, height, speed, substeps,
route index and streamer totals every 30 frames.

For the deliberate controls, use `urban light-positive` and `urban light-negative`. The
positive run must register one extra native scheduler callback per frame and one
`Condition.wait` underneath a controlled worker future. The negative run uses a completed
future and must report neither. The heavy `control` mode separately verifies its profiler
can see the extra callback and its minimum elapsed duration.

## Clocks and counter coverage

- `wall_interval_ns` measures intervals between swapchain API returns. `acquire_ns`,
  `submit_ns` and `present_ns` measure the durations of the corresponding APIs.
  `gpu_render_ns` measures the main render pass on the GPU clock. None provides a
  display completion timestamp. The report states why display timing is unavailable.
- The opt-in engine probe records bounded main-thread samples keyed by swapchain
  sequence, with count and cumulative wall ns per named native site. Update includes
  simulation and callbacks. Render includes applying scene state and encoding work.
  Their child spans overlap the parent times. Startup and tail are separate buckets.
- Publish counts native commit attempts, with `PublishRejected` accounting for failures.
  Hide and retire count native command execution. Those commands can be logical no-ops,
  and retiring on the CPU does not identify a GPU fence or driver deallocation.
- Native lock counts are contended acquisitions on the tracked control and graphics
  scene mutexes. Attribution identifies the mutex. It does not identify the holder.
  Scheduler result polls and job submissions use nonblocking channel operations.
  Native worker joins count workers found unfinished when the join was called.
  Driver internals, CPython internals, OS preemption and non-instrumented mutexes are
  outside those counts.
- The light Python probe uses local code-object events, scoped to the main thread.
  Each aggregate contains calls, wall ns, thread CPU ns and CPU ns excluding nested
  recorded scopes. Frame-start CPU deltas measure main thread CPU between updates.
  A completed future can still enter `Future.result`. Outside the deliberate control,
  condition waits and joins name synchronization sites without identifying the peer.
- `CallbackRelease` covers explicit drops of callback-owning objects. Worker callback
  releases record the worker’s wall time at join. Python close and app-close are tracked
  separately in bucket 0. Arbitrary refcount-triggered Python finalizers, implicit
  C-extension destructors, and interpreter shutdown after report serialization are
  outside light coverage. Heavy mode can attribute visible Python finalizer calls during
  its capture window. Local return events omit Python calls that unwind.

Each gzip JSON contains the raw runtime measurements and input hashes. Frame 1 has no
preceding interval. Use sequence, not timing similarity, to join native frame records.

## R1 contact checks

Run the same copy of `r0_trace.py` and `r1_driver.py` on both checkouts. Preserve the
game SHA, native extension and pack hashes in the JSON. The crossing scenarios
`quinta-east`, `quinta-west` and `almendares` use the archived approach and exit
points on the verified graph. Each run checks the path spans the whole structure
and the car reaches the exit within four metres of the route end, while staying
within four metres of its centreline. The steep Almendares approach holds the
brake during warmup and starts with 6 m/s forward speed. Use `light --frames 1350 --warmup 150`. Compare
the crossing traces by simulated frame, checking the wheel heights, chase
camera and vehicle position through the structure.

Use `cold-miss` for a teleport into an empty resident generation and `backlog`
for delayed renderer builds with early throttle. Run both with `light --frames
1600 --warmup 500 --contact-delay-ms 250`. The delay applies only to the R1 worker,
when available. The frame probe counts triangle preparation, roof candidate
collection and terrain window reads on the consumer. It separately counts waits
under the contact lookup and coverage gate. The contact trace reports
the frame-boundary snapshot and the version selected for driving. Keep the
positive and negative R0 controls in the same capture set.
