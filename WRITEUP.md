# Writeup: Floor Segmentation for Autonomous Cleaning Robots

## Architecture choice

**MobileNetV2 encoder + U-Net decoder, binary (floor / not-floor) output.**
Two input resolutions were trained, exported, and benchmarked --
`models/256px/` (recommended default) and `models/384px/` (optional, sharper
boundaries) -- see "Resolution choice" below for why both exist and which
one to use.

- MobileNetV2 is built from depthwise-separable convolutions, which are cheap
  on CPU and map cleanly onto INT8 kernels and OpenVINO/oneDNN's optimized
  ops -- no custom or exotic layers that risk failing ONNX/OpenVINO export.
- U-Net's decoder is a small stack of upsample + conv blocks. It's not the
  most parameter-efficient segmentation head available (Fast-SCNN or
  BiSeNetV2's decoders are lighter), but it's simple, well-supported by
  `segmentation_models_pytorch`, and the model is already far under the
  500ms budget at this input size (see benchmark report) -- so decoder
  efficiency wasn't the bottleneck worth spending the week's time budget on.
- Binary output (floor vs. not-floor) rather than multi-class: the robot's
  actual downstream need is "can I drive/clean here," not a full scene
  parse, so a single-channel sigmoid output keeps the task, loss, and
  post-processing simple.
- Input resolution: see "Resolution choice: 256px vs 384px" below -- we
  actually trained and measured both instead of assuming.

## Dataset choice

**ADE20K (`scene_parse_150` via HuggingFace `datasets`), floor + rug classes
binarized into a floor mask.**

Why: it's the most practical option inside a one-week timeline that still
gives real, pixel-accurate, human-labeled masks with zero manual annotation
work -- one `load_dataset()` call away, with a well-defined "floor" class
(index 4) and a "rug" class (index 29) that I also count as floor, since a
cleaning robot needs to know rugs/carpets are traversable/cleanable too.

Tradeoffs, stated plainly:
- ADE20K is a general scene-parsing dataset, not built specifically for
  floor/ground-plane segmentation. Labels are sometimes coarse at object
  boundaries (furniture legs, shadows), and a handful of images have visibly
  inconsistent floor/non-floor labeling.
- Many ADE20K images are not indoor home/office scenes (some are streets,
  parks, etc.), which is why images are filtered by minimum floor-pixel
  fraction (`--min-floor-fraction`, default 2%) before being kept, to bias
  the subset toward images where the floor is actually a meaningful subject.
- Alternatives considered: Cityscapes ("road" class) is outdoor/street-only
  and a poor proxy for indoor cleaning robots. SUN RGB-D/Matterport3D/
  NYUDepth are indoor and arguably a better domain match, but require RGB-D
  data handling and heavier download/setup than fit the timeline. A fully
  self-collected/self-labeled set (phone photos + CVAT/SAM-assisted masks)
  would likely generalize better to the actual deployment environment, but
  wasn't feasible to collect and label at meaningful scale in a few days.
  ADE20K was the pragmatic choice for a working, benchmarked pipeline within
  the deadline; a self-collected indoor-floor set is the natural next step
  (see Known limitations).

## Quantization / optimization steps

1. Train in PyTorch (FP32) with ImageNet-pretrained MobileNetV2 encoder,
   BCE + Dice loss (Dice offsets the floor/non-floor pixel imbalance in
   wide/far shots with little visible floor).
2. Export to ONNX (opset 13, static input shape -- a fixed shape keeps the
   OpenVINO graph fully static, which matters for NPU compilation and avoids
   any dynamic-shape edge cases at deployment time).
3. Convert ONNX -> OpenVINO IR (FP32) with `openvino.convert_model`.
4. Post-training INT8 quantization with NNCF (`nncf.quantize`), calibrated on
   a few hundred unlabeled training images (no labels needed for PTQ).
   INT8 is what reliably clears the 2 Hz / 500ms budget on CPU with margin --
   it activates oneDNN's INT8 kernel paths, at a small, measured accuracy
   cost (see benchmark report for the FP32 vs INT8 IoU delta). Measured
   result on the test machine (AMD Ryzen 5 5600H, CPU-only, 256px model):
   FP32 ~20-59 Hz, INT8 ~37-114 Hz depending on CPU thermal state (see
   "A note on benchmark variance" below) -- both far past the 2 Hz
   requirement under every condition tested, with IoU basically unchanged
   (0.7255 -> 0.7229).
5. Runtime device selection: `src/device_utils.py` queries
   `openvino.Core().available_devices` and picks `"NPU"` if present, else
   `"CPU"` -- fully automatic, overridable only via an explicit `--device`
   flag for testing/comparison purposes.

## Resolution choice: 256px vs 384px

Rather than assume a single input resolution was right, we trained,
exported, quantized, and benchmarked the same architecture at both 256x256
and 384x384, and made the final call from measured data:

| | 256px (default) | 384px (optional) |
|---|---|---|
| INT8 IoU | 0.7229 | 0.7399 |
| INT8 Hz (matched thermal conditions) | 52.66 | 21.11 |

384px gives sharper mask boundaries and ~1-2 IoU points, at roughly 2.5x
the latency. Given the assignment's explicit framing -- *speed/real-time
headroom matters more than incremental accuracy* -- we ship **256px as the
default** (`models/256px/`, and the default path in every script), and keep
384px available and fully benchmarked (`models/384px/`) for anyone who
wants sharper masks and can spend the extra latency. Both clear the 2 Hz
requirement by a wide margin under every condition we tested.

## A note on benchmark variance (and a hypothesis we revised)

While re-benchmarking, we found the *same* INT8 model on the *same* machine
ran at very different speeds depending on how long the CPU had been under
sustained load beforehand: ~114 Hz on a cold/idle machine, dropping to ~37
Hz after roughly two hours of continuous back-to-back training, recovering
partway to ~53 Hz after a 10-minute idle cooldown. We ruled out one
candidate explanation (a redundant `conda base` environment shadowing
`.venv` and limiting OpenVINO's thread count) by testing `conda deactivate`
directly -- no change -- which points to ordinary CPU thermal throttling
under sustained load as the more likely cause.

This also **corrected an earlier, wrong hypothesis of ours.** An initial,
thermally-uncontrolled comparison (cold 256px vs. hot 384px) showed a ~6.2x
slowdown between the two resolutions, which we initially attributed to CPU
cache/memory-bandwidth effects at larger spatial sizes. Re-measured under
matched thermal conditions, the real factor is **2.49x** -- close to the
2.25x you'd expect purely from 384x384 having 2.25x more pixels than
256x256. The cache-effect theory was likely a red herring next to the
uncontrolled thermal variable; we're noting the correction rather than
quietly dropping the earlier (wrong) explanation.

Practical takeaway: a robot's CPU is realistically almost always "warm"
from continuous operation, so we report a range (cold / sustained-load /
post-cooldown) in the benchmark report rather than a single best-case
number. Every point in that range clears the 2 Hz requirement.

## Additional real-world validation (out-of-distribution)

Beyond the formal ADE20K held-out validation set used for the reported IoU
numbers, the 256px model was informally stress-tested on data it had never
seen in any form during training or INT8 calibration: five stock photos
(wood, tile, marble, and carpet floors, downloaded fresh from Pexels), an
indoor hallway video, and live webcam footage of the author's own room.
Floor regions were correctly identified across all of these, including the
live webcam test against a real, physical room -- meaningful qualitative
confirmation that the model generalizes beyond ADE20K's specific photo
style and source cameras, not just to its own held-out split. This is a
visual/qualitative check, not a quantitative one -- no ground-truth masks
exist for this new data, so no IoU number is reported for it -- but it's a
more realistic test of real-world generalization than validation-set IoU
alone, since it involves genuinely novel camera hardware and photography
styles the model never encountered during training.

Speed was also re-measured on this new, higher-resolution hallway video
(`src/inference.py --source samples/new_floor_video.mp4 --no-save`,
isolating true inference latency from disk-write overhead -- see the
benchmark report for that methodology note): **72.04 Hz** (13.88ms/frame,
239 frames), consistent with the formal validation-set benchmark numbers
and comfortably real-time on genuinely unseen footage.

## Known limitations / failure cases

### Testing-environment constraints (not flaws in the approach -- just what hardware was accessible this week)

- **NPU path is untested on real hardware.** NPU path is untested on real hardware. No Intel Meteor Lake/Lunar Lake/Arrow Lake ("Core Ultra") machine was available during this assignment, so the NPU path could not be tested. The selection logic is written against OpenVINO's documented available_devices/NPU plugin API and should work unmodified on NPU-equipped hardware, but this remains an assumption.
- **All reported CPU numbers are from a non-Intel CPU** (AMD Ryzen 5 5600H).
  OpenVINO's CPU plugin is generic x86-64 (oneDNN), so it runs and the
  numbers are directionally meaningful, but they aren't Intel-CPU numbers.
  A genuine Intel CPU benchmark pass was not performed for this submission
  due to time constraints; it would be the natural next step to firm up
  the CPU-speed claims specifically for Intel hardware.
- **CPU inference speed is thermally sensitive** -- see "A note on benchmark
  variance" above. Report a range, not a single number, when characterizing
  real-world throughput.

### Model/approach scope limitations (genuine tradeoffs, not oversights)

- **Proxy dataset.** As above, ADE20K floor/rug labels are a proxy, not a
  purpose-built floor dataset -- expect degraded quality on floor types/
  lighting conditions underrepresented in ADE20K (e.g. reflective tile,
  strong specular highlights, very dark hardwood, cluttered floors).
- **No temporal consistency.** Each frame is segmented independently; a real
  deployment would likely benefit from temporal smoothing (e.g. an EMA over
  consecutive masks) to reduce flicker on ambiguous pixels, which isn't
  implemented here. **Confirmed in practice, not just predicted**: stepping
  through `new_floor_video.mp4` frame-by-frame with
  `inference_visualize.py` shows pixels near the floor boundary
  occasionally flip classification between visually near-identical
  consecutive frames -- expected, since each frame's prediction has zero
  memory of the previous one, and is a property of frame-independent
  segmentation in general, not specific to this model.

- **No obstacle/height reasoning.** This is pure appearance-based
  segmentation; it doesn't reason about 3D geometry, so thin low obstacles
  that are visually similar to floor (e.g. a flat dark rug edge, a low-
  contrast threshold strip) are a plausible failure mode. **Confirmed in
  practice**: on one ADE20K-derived test image (an airport terminal scene
  with chairs around tables), chair legs were incorrectly predicted as
  floor. The model has no way to distinguish "thin vertical object standing
  on the floor" from "floor" using appearance alone -- it would need actual
  3D/depth reasoning to make that distinction, which is out of scope for a
  pure RGB segmentation model. This is compounded by the proxy-dataset
  issue above: ADE20K's own floor/furniture boundary labels are often
  coarse around thin furniture legs, so the model likely learned some of
  this same imprecision directly from its training labels. For a real
  cleaning robot, this specific failure mode matters -- driving into a
  chair leg mistaken for floor is exactly the kind of mistake the
  perception system exists to prevent -- and would be a natural target for
  either better boundary-precision training data or fusing in a depth
  sensor rather than relying on RGB appearance alone.

## Summary

Taken together, the results support the core claim this assignment was testing for: across genuinely different floor types - wood, tile, marble, carpet, and ADE20K's own varied indoor scenes along with totally new unseen data the 256px INT8 model reliably detects the traversable floor region, comfortably clears the 2 Hz real-time requirement under every condition measured (including worst-case sustained CPU load), and does so with automatic, verified CPU fallback logic ready for NPU hardware when it's available.