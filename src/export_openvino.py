"""
Export pipeline: PyTorch checkpoint -> ONNX -> OpenVINO IR (FP32).

Run:
    python src/export_openvino.py                                                # default: 256px model
    python src/export_openvino.py --checkpoint models/384px/checkpoint.pth --onnx-out models/384px/floor_seg.onnx --ir-dir models/384px --size 384
"""
import argparse
import os

import openvino as ov
import torch

from model import build_model


def export_onnx(checkpoint_path, onnx_path, size):
    model = build_model()
    model.load_state_dict(torch.load(checkpoint_path, map_location="cpu"))
    model.eval()

    dummy_input = torch.randn(1, 3, size, size)
    os.makedirs(os.path.dirname(onnx_path), exist_ok=True)
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        input_names=["input"],
        output_names=["output"],
        opset_version=13,
        dynamic_axes=None,  # fixed input size keeps OpenVINO graph fully static, which helps NPU compilation
    )
    print(f"Saved ONNX model to {onnx_path}")


def convert_to_ir(onnx_path, ir_dir, size):
    os.makedirs(ir_dir, exist_ok=True)
    ov_model = ov.convert_model(onnx_path, input=[1, 3, size, size])
    ir_path = os.path.join(ir_dir, "floor_seg_fp32.xml")
    ov.save_model(ov_model, ir_path)
    print(f"Saved OpenVINO IR (FP32) to {ir_path}")
    return ir_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="models/256px/checkpoint.pth")
    parser.add_argument("--onnx-out", default="models/256px/floor_seg.onnx")
    parser.add_argument("--ir-dir", default="models/256px")
    parser.add_argument("--size", type=int, default=256)
    args = parser.parse_args()

    export_onnx(args.checkpoint, args.onnx_out, args.size)
    convert_to_ir(args.onnx_out, args.ir_dir, args.size)


if __name__ == "__main__":
    main()
