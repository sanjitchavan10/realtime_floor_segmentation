"""
Real-time floor-segmentation inference with automatic NPU/CPU hardware
selection. Runs on either a folder of images or a video/webcam stream, and
prints per-frame latency (preprocess / inference / postprocess) and effective
Hz for every frame plus a summary at the end.

Examples:
    python src/inference.py --source data/processed/val/images          # uses default 256px model
    python src/inference.py --source samples/demo.mp4
    python src/inference.py --source 0   # webcam
    python src/inference.py --model models/384px/floor_seg_int8.xml --size 384 --source samples/demo_images
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np
import openvino as ov

from device_utils import describe_devices, pick_device

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(frame_bgr, size):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    resized = cv2.resize(rgb, (size, size))
    normalized = (resized.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(normalized, (2, 0, 1))
    return np.expand_dims(chw, 0).astype(np.float32)


def postprocess(logits, orig_shape):
    probs = 1.0 / (1.0 + np.exp(-logits[0, 0]))
    mask = (probs > 0.5).astype(np.uint8) * 255
    return cv2.resize(mask, (orig_shape[1], orig_shape[0]), interpolation=cv2.INTER_NEAREST)


def overlay_mask(frame_bgr, mask):
    overlay = frame_bgr.copy()
    overlay[mask > 0] = (0.5 * overlay[mask > 0] + 0.5 * np.array([0, 200, 0])).astype(np.uint8)
    return overlay


def resolve_output_dir(source, base_output):
    """Builds a per-source subfolder under base_output, so different --source
    runs never overwrite each other's images -- this matters especially for
    video/webcam mode, where every source produces identically-named
    frame_000000.jpg, frame_000001.jpg, ... files."""
    if source.isdigit():
        return os.path.join(base_output, "webcam")

    is_video = not os.path.isdir(source)
    norm = os.path.normpath(source).replace("\\", "/").rstrip("/")

    if os.path.isabs(source):
        # source lives outside this project -- just use its own name, not the full path
        leaf = os.path.basename(norm)
        parts = [os.path.splitext(leaf)[0] if is_video else leaf]
    else:
        parts = norm.split("/")
        # drop this project's own dataset-root folders so subfolder names stay
        # short and readable (e.g. "data/processed/val/images" -> "val/images")
        known_roots = {"data", "processed", "samples"}
        while len(parts) > 1 and parts[0] in known_roots:
            parts = parts[1:]
        if is_video:
            parts[-1] = os.path.splitext(parts[-1])[0]

    if is_video:
        parts[-1] = parts[-1] + "_images"

    return os.path.join(base_output, *parts)


def iter_frames(source):
    """Yields (name, frame_bgr) for a folder of images, a video file, or a
    webcam index. Folder mode is exhausted after one pass; video/webcam mode
    streams until the source ends or is interrupted."""
    if os.path.isdir(source):
        for path in sorted(glob.glob(os.path.join(source, "*.jpg")) + glob.glob(os.path.join(source, "*.png"))):
            frame = cv2.imread(path)
            if frame is not None:
                yield os.path.basename(path), frame
        return

    cap_source = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cap_source)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video source: {source}")
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield f"frame_{frame_idx:06d}", frame
            frame_idx += 1
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="models/256px/floor_seg_int8.xml")
    parser.add_argument("--source", default="data/processed/val/images", help="folder, video file, or webcam index")
    parser.add_argument("--output", default="outputs")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--device", default="AUTO_NPU_CPU", help="override device, e.g. CPU, NPU, GPU")
    parser.add_argument("--max-frames", type=int, default=None)
    parser.add_argument("--no-save", action="store_true", help="skip writing overlay images (measure speed only)")
    args = parser.parse_args()

    core = ov.Core()
    print(describe_devices(core))
    device = pick_device(core, args.device)
    print(f"Selected inference device: {device}")

    model = core.read_model(args.model)
    compiled_model = core.compile_model(model, device)
    output_layer = compiled_model.output(0)

    output_dir = resolve_output_dir(args.source, args.output)
    if not args.no_save:
        os.makedirs(output_dir, exist_ok=True)
        print(f"Saving overlay images to: {output_dir}")

    pre_times, infer_times, post_times, total_times = [], [], [], []

    for i, (name, frame) in enumerate(iter_frames(args.source)):
        if args.max_frames is not None and i >= args.max_frames:
            break

        t0 = time.perf_counter()
        input_tensor = preprocess(frame, args.size)
        t1 = time.perf_counter()

        logits = compiled_model([input_tensor])[output_layer]
        t2 = time.perf_counter()

        mask = postprocess(logits, frame.shape[:2])
        if not args.no_save:
            result = overlay_mask(frame, mask)
            cv2.imwrite(os.path.join(output_dir, name if name.endswith((".jpg", ".png")) else name + ".jpg"), result)
        t3 = time.perf_counter()

        pre_ms, infer_ms, post_ms = (t1 - t0) * 1000, (t2 - t1) * 1000, (t3 - t2) * 1000
        total_ms = (t3 - t0) * 1000
        hz = 1000.0 / total_ms if total_ms > 0 else float("inf")

        print(
            f"[{i:04d}] {name} | preprocess {pre_ms:6.1f}ms | inference {infer_ms:6.1f}ms | "
            f"postprocess {post_ms:6.1f}ms | total {total_ms:6.1f}ms | {hz:5.1f} Hz"
        )

        # skip the first frame from aggregate stats: OpenVINO does lazy
        # kernel selection/compilation work on the first inference call
        if i > 0:
            pre_times.append(pre_ms)
            infer_times.append(infer_ms)
            post_times.append(post_ms)
            total_times.append(total_ms)

    if total_times:
        avg = lambda xs: sum(xs) / len(xs)
        print("\n--- Summary (excludes first warmup frame) ---")
        print(f"frames measured: {len(total_times)}")
        print(f"avg preprocess:  {avg(pre_times):.2f} ms")
        print(f"avg inference:   {avg(infer_times):.2f} ms")
        print(f"avg postprocess: {avg(post_times):.2f} ms")
        print(f"avg total:       {avg(total_times):.2f} ms")
        print(f"avg Hz:          {1000.0 / avg(total_times):.2f}")
    else:
        print("No frames processed.")


if __name__ == "__main__":
    main()
