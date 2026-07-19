"""
Hardware auto-detection: prefer the Intel NPU when present, else fall back to
CPU. This is the "automatic, not a manual switch" requirement -- callers just
ask for a device and get whatever the machine actually has.
"""
import openvino as ov


def pick_device(core: ov.Core, requested: str = "AUTO_NPU_CPU") -> str:
    """Returns 'NPU' if an Intel NPU plugin is available on this machine,
    otherwise 'CPU'. Pass an explicit OpenVINO device string (e.g. 'CPU',
    'GPU') to override the auto-selection."""
    if requested != "AUTO_NPU_CPU":
        return requested

    available = core.available_devices
    if "NPU" in available:
        return "NPU"
    return "CPU"


def describe_devices(core: ov.Core) -> str:
    lines = [f"Available OpenVINO devices: {core.available_devices}"]
    for device in core.available_devices:
        try:
            name = core.get_property(device, "FULL_DEVICE_NAME")
            lines.append(f"  {device}: {name}")
        except Exception:
            pass
    return "\n".join(lines)
