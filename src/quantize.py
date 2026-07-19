"""
Post-training INT8 quantization of the OpenVINO IR model using NNCF.

INT8 quantization is what reliably gets a CPU-only model under the 500ms/frame
budget with headroom: it roughly halves memory bandwidth and lets oneDNN use
faster INT8 kernels, at the cost of a small accuracy drop we measure in the
benchmark report.

Run:
    python src/quantize.py                                                          # default: 256px model
    python src/quantize.py --ir-model models/384px/floor_seg_fp32.xml --size 384 --out models/384px/floor_seg_int8.xml
"""
import argparse
import glob
import os

import cv2
import nncf
import numpy as np
import openvino as ov

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess(image_path, size):
    image = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (size, size))
    image = image.astype(np.float32) / 255.0
    image = (image - IMAGENET_MEAN) / IMAGENET_STD
    image = np.transpose(image, (2, 0, 1))
    return np.expand_dims(image, 0).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ir-model", default="models/256px/floor_seg_fp32.xml")
    parser.add_argument("--calib-dir", default="data/processed/train/images")
    parser.add_argument("--num-calib-samples", type=int, default=300)
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--out", default="models/256px/floor_seg_int8.xml")
    args = parser.parse_args()

    core = ov.Core()
    model = core.read_model(args.ir_model)

    image_paths = sorted(glob.glob(os.path.join(args.calib_dir, "*.jpg")))[: args.num_calib_samples]
    print(f"Calibrating on {len(image_paths)} images from {args.calib_dir}")

    def transform_fn(path):
        return preprocess(path, args.size)

    calibration_dataset = nncf.Dataset(image_paths, transform_fn)
    quantized_model = nncf.quantize(model, calibration_dataset, subset_size=len(image_paths))

    ov.save_model(quantized_model, args.out)
    print(f"Saved INT8 quantized IR to {args.out}")


if __name__ == "__main__":
    main()
