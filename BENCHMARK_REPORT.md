# Benchmark Report

## Hardware tested

- **Primary dev/benchmark machine:** AMD Ryzen 5 5600H (x86-64, 6 cores / 12
  threads), 16 GB RAM, NVIDIA GTX 1650 (training only, not used for
  inference). **Not an Intel chip.** OpenVINO's CPU plugin (oneDNN) is
  generic x86-64, so it runs correctly and the numbers below are a
  reasonable stand-in for "CPU-only" performance, but they are not
  Intel-specific numbers.
- **NPU:** Not available on AMD Ryzen machine. `openvino.Core().available_devices`
  returns `['CPU']` only. **The NPU auto-selection code path
  (`src/device_utils.py`) is implemented and documented but untested on real
  NPU hardware** -- no Meteor Lake/Lunar Lake/Arrow Lake "Core Ultra" machine
  was accessible during this assignment.

## Two model variants

We trained and fully benchmarked two versions of the same architecture
(MobileNetV2-UNet) at different input resolutions, to make an informed,
evidence-based choice rather than assuming one setting was better:

| | `models/256px/` (recommended default) | `models/384px/` (optional, sharper) |
|---|---|---|
| Input size | 256x256 | 384x384 |
| Purpose | Maximum speed headroom | Sharper mask boundaries |

## Results (INT8, the deployed format)

| Metric | 256px | 384px |
|---|---|---|
| Mean IoU (val set, 300 images) | 0.7229 | 0.7399 |
| Mean pixel accuracy | 0.9559 | 0.9621 |
| Hz -- cold start (machine idle before any load) | 114.5 | ~47 |
| Hz -- sustained load (measured right after ~2hrs of continuous training) | ~37 | 18.56 |
| Hz -- post-cooldown (~10 min idle, fairest apples-to-apples comparison) | **52.66** | **21.11** |

Target: **>= 2 Hz (<= 500ms/frame).** Result: **met under every condition
tested, including worst-case (sustained load).** Even the slowest measured
configuration (384px, sustained load, 18.56 Hz / 53.9ms) has more than 9x
margin versus the requirement.

FP32 numbers (measured under sustained-load conditions, immediately
following each model's training run -- not re-measured post-cooldown):

| Metric | 256px FP32 | 384px FP32 |
|---|---|---|
| Mean IoU | 0.7255 | 0.7460 |
| Hz | 20.64 | 10.83 |

## An important methodology note: CPU speed is thermally sensitive

While benchmarking, we observed the *same* model, on the *same* machine,
running 3x slower shortly after ~2 hours of continuous back-to-back
training (58.9 Hz -> ~37 Hz for 256px INT8) than it did on a cold, idle
machine. A 10-minute idle cooldown recovered roughly half that gap (37 Hz ->
52.66 Hz), which is consistent with CPU thermal throttling under sustained
load, not a bug.

We consider this a genuinely useful finding rather than noise to hide: a
robot's CPU is realistically almost always "warm" from continuous
operation, so a cold-start best-case number alone would be an optimistic,
somewhat misleading headline. We report the full range above (cold /
sustained-load / post-cooldown) instead of a single cherry-picked number.
**Every point in that range still clears the 2 Hz requirement comfortably.**

This also **corrected an earlier hypothesis of ours**: we initially measured
a much larger 256px-vs-384px slowdown factor (~6.2x, comparing a cold 256px
run against a hot 384px run) and attributed it to CPU cache/memory-bandwidth
effects at larger spatial resolutions. Once both models were re-measured
under matched thermal conditions, the real slowdown factor is **2.49x** --
close to the 2.25x you'd expect from 384x384 simply having 2.25x more
pixels than 256x256. The original cache-effect theory was likely wrong, or
at least a minor factor next to the uncontrolled thermal variable; the
corrected, controlled measurement is the one reported above.

## A second methodology note: disk I/O inflates "postprocess" if you're not careful

`src/inference.py` optionally saves a visualized overlay image to disk for
every processed frame (its default behavior, useful for demos and manual
inspection). When benchmarking a new, higher-resolution video
(`samples/new_floor_video.mp4`, an out-of-distribution hallway video, see
`WRITEUP.md`), the default (saving) run measured `avg postprocess: 101.89
ms` and only **8.73 Hz** overall -- because JPEG-encoding and writing a
much larger image to disk, 239 times, is genuinely slow, and that cost was
being counted as "postprocess" time. Rerunning the identical video with
`--no-save` (disabling the disk write, isolating true inference latency)
dropped `postprocess` to **1.19 ms** and total speed to **13.88 ms/frame
(72.04 Hz)** -- consistent with our other 256px benchmark numbers.

**Lesson: always benchmark with `--no-save` for true deployed-inference
latency.** A real robot never writes a debug image to disk for every frame
it processes; that behavior is a demo/inspection convenience only, and
including it in a latency measurement would badly misrepresent real
deployment performance. All primary numbers in this report were measured
via `src/benchmark.py`, which never writes visual output at all -- this
note applies specifically to ad-hoc `inference.py` runs, and is recorded
here so the distinction is explicit and intentional rather than a silent
gotcha.

## Recommendation

**Use `models/256px/` as the default deployment model.** It clears the
real-time requirement with the largest margin under every thermal
condition we tested, and the accuracy gap versus 384px is small (1-2 IoU
points) relative to the 2-2.5x speed cost. This matches the assignment's
stated priority: *"a small, fast, well-quantized model that clears 2 Hz and
segments floor reasonably well is a better answer than a heavy model that's
accurate but doesn't run in real time."* `models/384px/` is kept and fully
documented as an available alternative for deployments that can spend the
extra latency on sharper mask boundaries.

## Method

- Val set: 300 images held out from training (never used for training or
  INT8 calibration), from the ADE20K-derived floor/rug dataset (see
  `WRITEUP.md` for dataset caveats).
- Latency measured with `src/benchmark.py`, excluding the first (warmup)
  frame, averaged over all 300 val images, default OpenVINO CPU-plugin
  thread settings (no manual tuning).
- IoU / pixel accuracy computed at native image resolution (predicted mask
  resized back up from the model's native output size with
  nearest-neighbor interpolation before comparison against ground truth).

## How to reproduce

```bash
# 256px (default)
python src/benchmark.py --model models/256px/floor_seg_fp32.xml --size 256 --device CPU
python src/benchmark.py --model models/256px/floor_seg_int8.xml --size 256 --device CPU

# 384px
python src/benchmark.py --model models/384px/floor_seg_fp32.xml --size 384 --device CPU
python src/benchmark.py --model models/384px/floor_seg_int8.xml --size 384 --device CPU
```

Omit `--device` to use the automatic NPU-if-available-else-CPU selection.
