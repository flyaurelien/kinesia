"""The accelerator the GPU stages run on: an NVIDIA GPU (CUDA), else Apple Metal (MPS).

Every stage takes the device chosen here instead of naming one. SAM 3.1's
video tracker is the exception: Meta's released code runs on CUDA only.
"""

from __future__ import annotations

import platform
import subprocess

NO_DEVICE = "no GPU found: the GPU stages need an NVIDIA GPU with CUDA"


def pick_device() -> str:
    """``"cuda"`` when an NVIDIA GPU is usable, else ``"mps"`` on an Apple silicon Mac."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    raise RuntimeError(NO_DEVICE)


def _apple_chip() -> str:
    result = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True, check=False)
    return result.stdout.strip() or platform.machine()


def device_name(device: str) -> str:
    """What to call the device: ``NVIDIA GeForce RTX 4090``, ``Apple M4 Max (MPS)``."""
    import torch

    if device == "cuda":
        return torch.cuda.get_device_name(0)
    return f"{_apple_chip()} (MPS)"


def device_memory_gb(device: str) -> float:
    """The memory the device can give to the models, in GB."""
    import torch

    if device == "cuda":
        return torch.cuda.get_device_properties(0).total_memory / 1e9
    return torch.mps.recommended_max_memory() / 1e9


def release_memory(device: str) -> None:
    """Hand the memory of freed tensors back, between two stages."""
    import torch

    if device == "cuda":
        torch.cuda.empty_cache()
    else:
        torch.mps.empty_cache()
