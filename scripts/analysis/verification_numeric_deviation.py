#!/usr/bin/env python3
"""Measure CPU/GPU numerical deviation for the AASFed CNN-LSTM verifier.

This is an engineering calibration of the verification threshold. It does not model
FedProx drift and does not claim an i.i.d. floating-point error theorem. The
same float32 weights and inputs are evaluated on CPU, CUDA float32, and CUDA
AMP; the observed maximum deviation is reported with a configurable safety
factor. Hashing complexity is deliberately outside this tolerance: SHA-256
still processes O(model bytes) and checks exact serialized bytes.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_fl_cnn_lstm import build_model  # noqa: E402


def compare(seed: int, batch: int, window: int, features: int) -> dict[str, float]:
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    cpu = build_model("cnnlstm", n_features=features, window=window).eval()
    state = {name: value.detach().clone() for name, value in cpu.state_dict().items()}
    x_np = rng.normal(size=(batch, window, features)).astype(np.float32)
    x_cpu = torch.from_numpy(x_np)
    with torch.no_grad():
        y_cpu = cpu(x_cpu).detach().numpy().astype(np.float64)

    gpu = build_model("cnnlstm", n_features=features, window=window).cuda().eval()
    gpu.load_state_dict(state)
    x_gpu = torch.from_numpy(x_np).cuda()
    with torch.no_grad():
        y_gpu = gpu(x_gpu).float().cpu().numpy().astype(np.float64)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            y_amp = gpu(x_gpu).float().cpu().numpy().astype(np.float64)

    fp32 = y_gpu - y_cpu
    amp = y_amp - y_cpu
    return {
        "seed": int(seed),
        "fp32_max_abs": float(np.max(np.abs(fp32))),
        "fp32_rmse": float(np.sqrt(np.mean(fp32 * fp32))),
        "amp_max_abs": float(np.max(np.abs(amp))),
        "amp_rmse": float(np.sqrt(np.mean(amp * amp))),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="42,43,44,45,46")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--window", type=int, default=30)
    parser.add_argument("--features", type=int, default=14)
    parser.add_argument("--safety-factor", type=float, default=10.0)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for CPU/GPU deviation calibration")

    rows = [
        compare(int(seed), args.batch, args.window, args.features)
        for seed in args.seeds.split(",")
        if seed.strip()
    ]
    max_fp32 = max(row["fp32_max_abs"] for row in rows)
    max_amp = max(row["amp_max_abs"] for row in rows)
    report = {
        "scope": "same CNN-LSTM weights and inputs; inference only",
        "torch_version": torch.__version__,
        "cuda_device": torch.cuda.get_device_name(0),
        "batch": args.batch,
        "window": args.window,
        "features": args.features,
        "runs": rows,
        "observed_max_abs_cpu_cuda_fp32": max_fp32,
        "observed_max_abs_cpu_cuda_amp": max_amp,
        "safety_factor": args.safety_factor,
        "candidate_fp32_tolerance": args.safety_factor * max_fp32,
        "candidate_amp_tolerance": args.safety_factor * max_amp,
        "qualification": (
            "Engineering calibration only. Recalibrate after hardware, CUDA, "
            "PyTorch, model, or precision changes; do not add a FedProx term."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
