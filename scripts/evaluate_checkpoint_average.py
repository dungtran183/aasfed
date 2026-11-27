#!/usr/bin/env python3
"""Evaluate uniform checkpoint averages without modifying recorded run results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import run_fl_cnn_lstm as runner


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint-dir", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--dataset", choices=["FD001", "FD004"], required=True)
    p.add_argument("--windows", default="1,2,3,5,10",
                   help="Comma-separated counts of trailing checkpoints to average")
    p.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    files = sorted(args.checkpoint_dir.glob("checkpoint_round_*.pt"))
    if not files:
        raise SystemExit(f"no checkpoints in {args.checkpoint_dir}")
    states = [(path, np.asarray(torch.load(path, map_location="cpu", weights_only=False)["w_global"], dtype=np.float32))
              for path in files]
    data = runner.load_dataset_bundle(
        args.data_dir, args.dataset, 30, 125, [1, 5, 6, 10, 16, 18, 19], True,
        args.dataset in {"FD002", "FD004"},
    )
    cfg = SimpleNamespace(
        device=args.device, backbone="cnnlstm", prediction_batch_size=1024,
        normalize_targets=False, max_prediction=125.0,
    )
    requested = [int(x.strip()) for x in args.windows.split(",") if x.strip()]
    rows = []
    for count in requested:
        selected = states[-min(count, len(states)):]
        averaged = np.mean(np.stack([state for _, state in selected]), axis=0).astype(np.float32)
        prediction = runner.predict_torch(averaged, int(data["n_features"]), data["X_test"], cfg)
        rows.append({
            "checkpoint_count": len(selected),
            "first_checkpoint": selected[0][0].name,
            "last_checkpoint": selected[-1][0].name,
            "rmse": runner.rmse(data["y_test"], prediction),
            "score": runner.score_metric(data["y_test"], prediction),
        })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
