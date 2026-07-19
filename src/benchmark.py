"""
Combined benchmark: segmentation quality (IoU, pixel accuracy) on the held-out
validation set, and speed (latency breakdown, Hz) on the selected device.

Run:
    python src/benchmark.py                                                       # default: 256px model
    python src/benchmark.py --model models/384px/floor_seg_int8.xml --size 384
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np
import openvino as ov

from device_utils import describe_devices, pick_device
from inference import postprocess, preprocess


def compute_iou_and_acc(model_output_mask, gt_mask):
    pred = (model_output_mask > 0).astype(np.uint8)
    gt = (gt_mask > 127).astype(np.uint8)
    intersection = np.logical_and(pred, gt).sum()
    union = np.logical_or(pred, gt).sum()
    iou = intersection / union if union > 0 else 1.0
    pixel_acc = (pred == gt).mean()
    return iou, pixel_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/256px/floor_seg_int8.xml")
    parser.add_argument("--val-dir", default="data/processed/val")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--device", default="AUTO_NPU_CPU")
    parser.add_argument("--warmup", type=int, default=5)
    args = parser.parse_args()

    core = ov.Core()
    print(describe_devices(core))
    device = pick_device(core, args.device)
    print(f"Selected inference device: {device}")

    model = core.read_model(args.model)
    compiled_model = core.compile_model(model, device)
    output_layer = compiled_model.output(0)

    image_paths = sorted(glob.glob(os.path.join(args.val_dir, "images", "*.jpg")))
    mask_dir = os.path.join(args.val_dir, "masks")

    ious, accs = [], []
    pre_times, infer_times, post_times, total_times = [], [], [], []

    for i, img_path in enumerate(image_paths):
        stem = os.path.splitext(os.path.basename(img_path))[0]
        gt_path = os.path.join(mask_dir, f"{stem}.png")
        frame = cv2.imread(img_path)
        gt_mask = cv2.imread(gt_path, cv2.IMREAD_GRAYSCALE)

        t0 = time.perf_counter()
        input_tensor = preprocess(frame, args.size)
        t1 = time.perf_counter()
        logits = compiled_model([input_tensor])[output_layer]
        t2 = time.perf_counter()
        pred_mask = postprocess(logits, frame.shape[:2])
        t3 = time.perf_counter()

        iou, acc = compute_iou_and_acc(pred_mask, gt_mask)
        ious.append(iou)
        accs.append(acc)

        if i >= args.warmup:
            pre_times.append((t1 - t0) * 1000)
            infer_times.append((t2 - t1) * 1000)
            post_times.append((t3 - t2) * 1000)
            total_times.append((t3 - t0) * 1000)

    avg = lambda xs: sum(xs) / len(xs) if xs else float("nan")
    print("\n=== Segmentation quality (val set) ===")
    print(f"images evaluated: {len(image_paths)}")
    print(f"mean IoU:         {avg(ious):.4f}")
    print(f"mean pixel acc:   {avg(accs):.4f}")

    print("\n=== Speed (device: %s) ===" % device)
    print(f"avg preprocess:  {avg(pre_times):.2f} ms")
    print(f"avg inference:   {avg(infer_times):.2f} ms")
    print(f"avg postprocess: {avg(post_times):.2f} ms")
    print(f"avg total:       {avg(total_times):.2f} ms")
    print(f"avg Hz:          {1000.0 / avg(total_times):.2f}")


if __name__ == "__main__":
    main()
