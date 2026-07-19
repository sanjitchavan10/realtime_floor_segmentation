"""
Model: a lightweight U-Net with a MobileNetV2 encoder (ImageNet-pretrained).

Why this architecture:
 - MobileNetV2 is a depthwise-separable-conv backbone designed for mobile/CPU
   inference, and exports cleanly to ONNX -> OpenVINO IR without custom ops.
 - U-Net's decoder is simple (a handful of upsample+conv blocks), which keeps
   parameter count and latency low while still giving per-pixel output detail
   good enough for a coarse binary floor mask.
 - segmentation_models_pytorch gives us the pretrained encoder + decoder glue
   for free instead of hand-rolling one, which matters on a short timeline.
Output: single-channel logit map (apply sigmoid to get floor probability).
"""
import segmentation_models_pytorch as smp


def build_model():
    return smp.Unet(
        encoder_name="mobilenet_v2",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
        activation=None,
    )
