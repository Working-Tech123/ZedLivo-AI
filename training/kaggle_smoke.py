"""Minimal GPU availability check for ZedLivo's Kaggle runner.

This is an infrastructure smoke test only; it does not train a model.
"""
from __future__ import annotations

import json
import os
import platform
from pathlib import Path

import torch


def main() -> None:
    result = {
        "purpose": "zedlivo-kaggle-gpu-smoke-test",
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
    }

    if not torch.cuda.is_available():
        raise RuntimeError("Kaggle did not expose a CUDA GPU to this notebook.")

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    result["gpu_name"] = props.name
    result["gpu_memory_gib"] = round(props.total_memory / (1024**3), 2)

    # A tiny CUDA operation confirms the GPU is usable, without model training.
    a = torch.randn((512, 512), device=device)
    b = torch.randn((512, 512), device=device)
    _ = a @ b
    torch.cuda.synchronize()
    result["cuda_matmul"] = "passed"

    out_dir = Path("/kaggle/working")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "zedlivo-gpu-smoke.json"
    out_file.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
