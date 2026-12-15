"""Kaggle GPU diagnostic for ZedLivo.

Reports whether Kaggle exposed an NVIDIA GPU and whether PyTorch can use it.
This does not train a model.
"""
from __future__ import annotations

import json
import platform
import subprocess
from pathlib import Path

import torch


def main() -> None:
    report = {
        "purpose": "zedlivo-kaggle-gpu-diagnostic",
        "python": platform.python_version(),
        "pytorch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
    }

    nvidia_smi = subprocess.run(
        ["nvidia-smi"], capture_output=True, text=True, check=False
    )
    report["nvidia_smi_available"] = nvidia_smi.returncode == 0
    report["nvidia_smi_output"] = (
        nvidia_smi.stdout[:12000]
        if nvidia_smi.returncode == 0
        else (nvidia_smi.stderr or nvidia_smi.stdout)[:4000]
    )

    if torch.cuda.is_available():
        device = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(device)
        report["gpu_name"] = props.name
        report["gpu_memory_gib"] = round(props.total_memory / (1024**3), 2)
        a = torch.randn((512, 512), device=device)
        b = torch.randn((512, 512), device=device)
        _ = a @ b
        torch.cuda.synchronize()
        report["cuda_matmul"] = "passed"
    else:
        report["gpu_name"] = None
        report["gpu_memory_gib"] = None
        report["cuda_matmul"] = "not-run"

    out_dir = Path("/kaggle/working")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "zedlivo-gpu-smoke.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
