#!/usr/bin/env python3
"""Run publication-grade federated benchmarks with a CNN-LSTM / TFT backend.

This is the paper-faithful federated runner. It produces the per-run CSV,
round-log, and AAS payload-audit schema consumed by the analysis scripts
(``summarize_fl_results.py`` and ``significance_tests.py``).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import time
from contextlib import nullcontext
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from aas_encoder import encode_update_jsonld, write_encoded_update
from layerwise_compression import compress_state_dict
import prepare_cmapss_data as prep
import prepare_ncmapss_data as ncmapss_prep
import robust_aggregation as ra


SUPPORT_DISCLOSURE = "topk_sparse_indices_in_payload"
SUPPORT_CONFIDENTIALITY = "not_provided_by_sparse_compression"
SECURE_AGGREGATION_BACKEND = "none"
PUBLIC_TRIM_MEMBERSHIP = False

# Dataset key that routes load_dataset_bundle to the N-CMAPSS DS02 loader.
NCMAPSS_DATASET = "N-CMAPSS-DS02"

# FedCompass semi-asynchronous scheduler parameters (see fedcompass_aggregate).
FEDCOMPASS_NUM_TIERS = 3
FEDCOMPASS_STALENESS_DECAY = 0.5

# Byzantine attack parameters (paper Section "Byzantine Robustness").
ALIE_Z = 0.5                 # ALIE: standard deviations against the benign mean
IPM_EPSILON = 0.5            # IPM: inner-product manipulation scale
SCALED_ATTACK_FACTOR = 10    # scaled magnitude attack (x10, paper configuration)
FLTRUST_ROOT_SIZE = 200      # FLTrust server clean-root dataset size
FANG_B = 2.0                 # Fang et al. (USENIX Sec'20) trimmed-mean attack range factor

# Collusion attacks are crafted jointly from the honest updates of the round.
COLLUSION_ATTACKS = {"alie", "ipm", "fang_trmean"}

# AASFed variants that aggregate with coordinate-wise trimmed mean.
TRIMMED_MEAN_METHODS = {"AASFed", "AASFed-NoEF", "AASFed-NoMask", "AASFed-NoEMA"}
# Variants that apply the trim-acknowledgement mask (Eq. tamr) at the gateway.
TRIM_MASK_METHODS = {"AASFed", "AASFed-NoEMA"}
# Variants that apply the adaptive residual decay (Eq. adaptive_ema) and the
# periodic residual flush every R_ckpt rounds.
RESIDUAL_EMA_METHODS = {"AASFed", "AASFed-NoMask"}


class CheckpointStop(Exception):
    """Raised after an intentional checkpoint/resume validation stop."""


def parse_list(raw: str) -> List[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def aggregation_rule(method: str) -> str:
    if method in TRIMMED_MEAN_METHODS:
        return "coordinate_trimmed_mean"
    if method == "AASFed-Median":
        return "coordinate_median"
    if method == "AASFed-MultiKrum":
        return "multi_krum"
    if method == "AASFed-Bulyan":
        return "bulyan"
    if method == "GeoFed":
        return "geometric_median"
    if method == "FLTrust":
        return "trust_bootstrapped_average"
    if method == "FedCompass":
        return "compute_tier_staleness_weighted_average"
    if method == "DAG-FL":
        return "dag_tip_weighted_average"
    return "sample_weighted_average"


@dataclass
class TrainConfig:
    rounds: int
    local_epochs: int
    batch_size: int
    lr: float
    fedprox_mu: float
    rho: float
    bits: int
    beta: int
    participation_rate: float
    aas_metadata_bytes: int
    use_aas_encoder: bool
    emit_aas_dir: Path | None
    blockchain_hash_rounds: int
    track_round_metrics: bool
    grad_clip: float
    grad_accum_steps: int
    use_amp: bool
    max_prediction: float
    max_client_samples: int
    checkpoint_every: int
    checkpoint_dir: Path
    resume_checkpoints: bool
    stop_after_round: int
    size_audit_path: Path | None
    device: str
    backbone: str = "cnnlstm"
    clip_kappa: float = 6.0
    clip_quantile: float = 0.999
    clip_mode: str = "adaptive"
    static_clip_threshold: float = 0.05
    quantization_scope: str = "per-layer"
    lambda_min: float = 0.95
    lambda_max: float = 0.99
    flush_rounds: int = 10
    quarantine_threshold: str = "auto"
    quarantine_action: str = "flag"
    trim_log_dir: Path | None = None
    trim_stats_coords: int = 512
    fang_b: float = FANG_B
    transport_profile: str = "binary"
    prediction_batch_size: int = 1024
    normalize_targets: bool = False
    lr_schedule: str = "constant"
    min_lr_ratio: float = 0.01
    optimizer: str = "adam"
    central_epochs: int = 100
    validation_last_window: bool = False
    early_stopping_patience: int = 0
    early_stopping_min_delta: float = 0.0
    restore_best_validation: bool = False
    validation_engine_fraction: float = 0.0
    sgd_momentum: float = 0.0
    weight_decay: float = 0.0
    lr_step_round: int = 10
    lr_step_gamma: float = 0.1
    server_ema_decay: float = 0.0
    server_ema_start: int = 1
    attacker_selection: str = "largest"
    sign_flip_factor: float = 1.0
    scaled_attack_factor: float = SCALED_ATTACK_FACTOR


@dataclass
class DAGNode:
    node_id: str
    state: np.ndarray
    cumulative_weight: float
    depth: int
    children: int = 0


class CNNLSTMRegressor(nn.Module):
    def __init__(self, n_features: int) -> None:
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv1d(n_features, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32, track_running_stats=False),
            nn.ReLU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm1d(64, track_running_stats=False),
            nn.ReLU(),
        )
        # hidden_size=104 sizes the compact CNN-LSTM at the manuscript's
        # ~89K-parameter dense footprint for the FD004 reference configuration
        # (n_features=14, window=30). The exact count (89,097 trainable
        # parameters, 356.4 KB dense at 4 bytes per float32, decimal KB) is
        # verified by the module self-test (`--model-summary cnnlstm`).
        self.lstm = nn.LSTM(input_size=64, hidden_size=104, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(104, 100),
            nn.ReLU(),
            nn.Linear(100, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, window, features]
        x = x.transpose(1, 2)  # [batch, features, window]
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.transpose(1, 2)  # [batch, window, channels]
        x, _ = self.lstm(x)
        x = x[:, -1, :]
        out = self.fc(x)
        return out.squeeze(-1)


# Temporal Fusion Transformer hyper-parameters (paper Section "Transformer Backbone").
# d_model=128, nhead=4, num_encoder_layers=2 are fixed by the manuscript. The
# position-wise feed-forward width below is the only free knob; it is sized so the
# compact TFT lands at the manuscript's ~2.1M-parameter / 8441 KB dense footprint
# (decimal KB, 4 bytes per float32) for the FD004 reference configuration
# (n_features=14, window=30). The exact count is verified by the module
# self-test (`--model-summary tft`).
TFT_D_MODEL = 128
TFT_NHEAD = 4
TFT_NUM_ENCODER_LAYERS = 2
TFT_DIM_FEEDFORWARD = 3705


class GatedResidualNetwork(nn.Module):
    """Gated Residual Network, the core nonlinearity of the Temporal Fusion Transformer.

    Implements GRN(x) = LayerNorm(x + GLU(W2 * ELU(W1 x))) with all linear maps
    operating in the model dimension. Deterministic and dropout-free so the
    backbone is reproducible given the global seed.
    """

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_model)
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(d_model, d_model)
        self.gate = nn.Linear(d_model, 2 * d_model)
        self.glu = nn.GLU(dim=-1)
        self.layer_norm = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.fc2(self.elu(self.fc1(x)))
        gated = self.glu(self.gate(a))
        return self.layer_norm(x + gated)


class TFTRegressor(nn.Module):
    """Compact Temporal Fusion Transformer RUL regressor (~2.1M parameters).

    Pipeline: input projection -> gated residual variable enrichment -> learned
    positional encoding over the fixed window -> a two-layer Transformer encoder
    (nhead=4, d_model=128) -> LayerNorm over the temporal mean -> scalar RUL head.

    Parameter count for the FD004 reference configuration (n_features=14,
    window=30, d_model=128, nhead=4, num_encoder_layers=2,
    dim_feedforward=3686): approximately 2.10M trainable parameters
    (about 8.4 MB / 8441 KB dense at 4 bytes per float32), matching the
    manuscript's reported TFT footprint. The exact count is printed by the
    module self-test (`--model-summary tft`).

    The encoder and gated residual network use dropout=0.0 so that, given a fixed
    global seed, the forward/backward pass is fully deterministic.
    """

    def __init__(self, n_features: int, window: int) -> None:
        super().__init__()
        self.window = int(window)
        self.input_proj = nn.Linear(n_features, TFT_D_MODEL)
        self.enrich_grn = GatedResidualNetwork(TFT_D_MODEL)
        # Learned positional encoding over the fixed-length window.
        self.pos_encoding = nn.Parameter(torch.zeros(1, int(window), TFT_D_MODEL))
        nn.init.trunc_normal_(self.pos_encoding, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=TFT_D_MODEL,
            nhead=TFT_NHEAD,
            dim_feedforward=TFT_DIM_FEEDFORWARD,
            dropout=0.0,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=TFT_NUM_ENCODER_LAYERS)
        self.norm = nn.LayerNorm(TFT_D_MODEL)
        self.head = nn.Linear(TFT_D_MODEL, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [batch, window, features]
        h = self.input_proj(x)  # [batch, window, d_model]
        h = self.enrich_grn(h)
        h = h + self.pos_encoding[:, : h.size(1), :]
        h = self.encoder(h)  # [batch, window, d_model]
        h = self.norm(h.mean(dim=1))  # temporal mean pooling -> [batch, d_model]
        out = self.head(h)
        return out.squeeze(-1)


def build_model(backbone: str, n_features: int, window: int) -> nn.Module:
    """Construct the requested backbone. Both backbones expose flattened
    parameter vectors and per-layer parameter groups, so the compression,
    error-feedback, aggregation, and AAS encoding paths are backbone-agnostic."""
    if backbone == "cnnlstm":
        return CNNLSTMRegressor(n_features=n_features)
    if backbone == "tft":
        return TFTRegressor(n_features=n_features, window=window)
    raise ValueError(f"Unknown backbone: {backbone!r} (expected 'cnnlstm' or 'tft')")


def count_parameters(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters()))


def print_model_summary(backbone: str, n_features: int = 14, window: int = 30) -> None:
    model = build_model(backbone, n_features=n_features, window=window)
    n_params = count_parameters(model)
    dense_kb = n_params * 4 / 1024.0
    print(f"[ok] backbone={backbone} n_features={n_features} window={window}")
    print(f"[ok] trainable_parameters={n_params:,}")
    print(f"[ok] dense_size_kb={dense_kb:.1f} (4 bytes/param, 1024-byte KB)")
    print(f"[ok] dense_size_kb_decimal={n_params * 4 / 1000.0:.1f} (4 bytes/param, 1000-byte KB)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the CNN-LSTM federated benchmark matrix")
    parser.add_argument("--run-matrix", type=Path, default=Path("artifacts/run_matrix.csv"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/federated_campaign/raw_results.csv"))
    parser.add_argument("--round-log-dir", type=Path, default=Path("artifacts/federated_campaign/round_logs"))
    parser.add_argument("--data-dir", type=Path, default=Path("CMAPSSData"))
    parser.add_argument("--families", default="")
    parser.add_argument("--datasets", default="")
    parser.add_argument("--methods", default="")
    parser.add_argument("--seeds", default="")
    parser.add_argument("--alphas", default="")
    parser.add_argument("--attack-modes", default="",
                        help="Optional comma-separated attack_mode filter")
    parser.add_argument("--attack-clients", default="",
                        help="Optional comma-separated adversarial-client count filter")
    parser.add_argument("--betas", default="",
                        help="Optional comma-separated trimmed-mean beta filter")
    parser.add_argument("--max-runs", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1,
                        help="Split the selected matrix into deterministic index-modulo shards")
    parser.add_argument("--shard-index", type=int, default=0,
                        help="Zero-based shard to execute (requires --num-shards)")
    parser.add_argument("--rounds", type=int, default=100)
    parser.add_argument("--local-epochs", type=int, default=5)
    parser.add_argument("--central-epochs", type=int, default=100,
                        help="Epoch budget for Centralized/LocalOnly baselines; independent of FL rounds")
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--lr-schedule", choices=["constant", "cosine", "step"], default="constant",
                        help="Client learning-rate schedule over communication rounds")
    parser.add_argument("--min-lr-ratio", type=float, default=0.01,
                        help="Final/initial learning-rate ratio for cosine scheduling")
    parser.add_argument("--lr-step-round", type=int, default=10,
                        help="First round using the decayed rate for step scheduling")
    parser.add_argument("--lr-step-gamma", type=float, default=0.1,
                        help="Multiplicative decay applied once by the step schedule")
    parser.add_argument("--optimizer", choices=["adam", "adamw", "sgd"], default="adam",
                        help="Local optimizer; explicit for reproducible calibration")
    parser.add_argument("--sgd-momentum", type=float, default=0.0,
                        help="Momentum for SGD; ignored by Adam")
    parser.add_argument("--weight-decay", type=float, default=0.0,
                        help="Optimizer weight decay (AdamW recommended when nonzero)")
    parser.add_argument("--server-ema-decay", type=float, default=0.0,
                        help="EMA decay for global weights used at final evaluation; 0 disables")
    parser.add_argument("--server-ema-start", type=int, default=1,
                        help="First communication round included in the server-weight EMA")
    parser.add_argument(
        "--validation-last-window",
        action="store_true",
        help="Reserve the final training window of every engine for model selection (never uses the test set)",
    )
    parser.add_argument(
        "--validation-engine-fraction",
        type=float,
        default=0.0,
        help="Hold out this fraction of complete training-engine trajectories for validation (recommended over last-window validation)",
    )
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=0,
        help="Stop after this many non-improving validation rounds; 0 disables early stopping",
    )
    parser.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=0.0,
        help="Minimum validation-RMSE improvement required to reset patience",
    )
    parser.add_argument(
        "--restore-best-validation",
        action="store_true",
        help="Evaluate the model selected by validation RMSE instead of the last communication round",
    )
    parser.add_argument("--fedprox-mu", type=float, default=0.01)
    parser.add_argument("--rho", type=float, default=0.3)
    parser.add_argument("--bits", type=int, default=8)
    parser.add_argument("--beta", type=int, default=1)
    parser.add_argument("--clip-kappa", type=float, default=6.0,
                        help="Tail-aware clip coefficient (Eq. 4 of paper); epsilon = max(q_999, kappa*IQR)")
    parser.add_argument("--clip-quantile", type=float, default=0.999,
                        help="Empirical quantile floor for the tail-aware clip threshold")
    parser.add_argument("--clip-mode", choices=["adaptive", "static", "none"], default="adaptive",
                        help="Clipping ablation: adaptive tail-aware rule, one fixed threshold, or no clipping")
    parser.add_argument("--static-clip-threshold", type=float, default=0.05,
                        help="Fixed absolute value threshold used when --clip-mode static")
    parser.add_argument("--quantization-scope", choices=["per-layer", "global"], default="per-layer",
                        help="Use an independent uint8 range per layer or one range shared by all layers")
    parser.add_argument("--lambda-min", type=float, default=0.95,
                        help="Lower bound of the adaptive residual-buffer EMA (Eq. of paper)")
    parser.add_argument("--lambda-max", type=float, default=0.99,
                        help="Upper bound of the adaptive residual-buffer EMA")
    parser.add_argument("--checkpoint-flush-rounds", type=int, default=10,
                        help="Hard residual-buffer flush period R_ckpt (rounds)")
    parser.add_argument("--transport-profile", default="binary",
                        choices=["binary", "json"],
                        help="Transport profile used for byte accounting: binary blobs + metadata document, or JSON with Base64 blobs")
    parser.add_argument("--participation-rate", type=float, default=1.0,
                        help="Fraction of gateways selected per synchronous round (paper setting: 1.0)")
    parser.add_argument(
        "--quarantine-threshold",
        default="auto",
        help="Quarantine verdict threshold theta_q on the fraction of a record's transmitted "
        "coordinates that trimmed mean discards (Definition 2.3). A number in (0,1] or 'auto' "
        "for theta_q = (1 + median round trim rate)/2. The verdict is an audit flag and does not alter aggregation.",
    )
    parser.add_argument(
        "--quarantine-action",
        choices=["flag", "exclude"],
        default="flag",
        help="'flag' records the verdict only; 'exclude' drops quarantined records and recomputes the "
        "trimmed mean over the remaining records when at least 2*beta+1 remain (two-pass policy).",
    )
    parser.add_argument(
        "--trim-log-dir",
        type=Path,
        default=None,
        help="Write per-round, per-gateway trim rates, mask sizes and attacker labels for "
        "trimmed-mean runs (used by analyze_quarantine_sweep.py and for tau_mix estimation).",
    )
    parser.add_argument("--trim-stats-coords", type=int, default=512,
                        help="Number of fixed random coordinates whose trim indicators are tracked for tau_mix")
    parser.add_argument("--fang-b", type=float, default=FANG_B,
                        help="Range factor b of the Fang et al. trimmed-mean attack (b > 1)")
    parser.add_argument(
        "--attacker-selection",
        choices=["largest", "random-fixed"],
        default="largest",
        help="Choose adversarial clients by sample count or as a deterministic seed-fixed subset",
    )
    parser.add_argument("--sign-flip-factor", type=float, default=1.0,
                        help="Magnitude in delta <- -factor*delta for sign-flip")
    parser.add_argument("--scaled-attack-factor", type=float, default=SCALED_ATTACK_FACTOR,
                        help="Signed factor in delta <- factor*delta for the scaled attack")
    parser.add_argument("--num-clients", type=int, default=10)
    parser.add_argument("--window-size", type=int, default=30)
    parser.add_argument("--max-rul", type=int, default=125)
    parser.add_argument("--drop-sensors", default="1,5,6,10,16,18,19")
    parser.add_argument("--pad-short-sequences", action="store_true", default=True)
    parser.add_argument("--no-pad-short-sequences", dest="pad_short_sequences", action="store_false")
    parser.add_argument("--multi-regime", action="store_true", help="Use per-operating-regime scaling for FD002/FD004")
    parser.add_argument("--aas-metadata-bytes", type=int, default=3482)
    parser.add_argument("--use-aas-encoder", dest="use_aas_encoder", action="store_true", default=True)
    parser.add_argument("--no-aas-encoder", dest="use_aas_encoder", action="store_false")
    parser.add_argument("--emit-aas-dir", type=Path, default=None)
    parser.add_argument("--blockchain-hash-rounds", type=int, default=600)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument("--amp", dest="use_amp", action="store_true", help="Enable CUDA automatic mixed precision")
    parser.add_argument("--no-amp", dest="use_amp", action="store_false")
    parser.add_argument("--max-prediction", type=float, default=125.0)
    parser.add_argument("--normalize-targets", dest="normalize_targets", action="store_true",
                        help="Train on RUL/max_prediction and rescale predictions (calibration option)")
    parser.add_argument("--raw-targets", dest="normalize_targets", action="store_false",
                        help="Train directly on RUL units; retained for calibration comparisons")
    parser.add_argument("--prediction-batch-size", type=int, default=1024,
                        help="Evaluation batch size; bounds GPU memory for TFT and N-CMAPSS")
    parser.add_argument(
        "--backbone",
        default="cnnlstm",
        choices=["cnnlstm", "tft"],
        help="Model backbone: 'cnnlstm' (default, ~89K params) or 'tft' (~2.1M-param Temporal Fusion Transformer)",
    )
    parser.add_argument(
        "--ncmapss-file",
        type=Path,
        default=None,
        help="Path to the N-CMAPSS DS02 HDF5 file (e.g. N-CMAPSS_DS02-006.h5). Required when a run uses dataset "
        f"'{NCMAPSS_DATASET}'.",
    )
    parser.add_argument(
        "--ncmapss-window-size",
        type=int,
        default=50,
        help="Sliding-window length for N-CMAPSS DS02 (paper uses 50).",
    )
    parser.add_argument("--max-client-samples", type=int, default=0,
                        help="Per-client sample cap for smoke runs; 0 uses the full local partition (paper setting)")
    parser.add_argument("--checkpoint-every", type=int, default=0)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("artifacts/federated_campaign/checkpoints"))
    parser.add_argument("--stop-after-round", type=int, default=0, help="Resume validation hook: save checkpoint then stop after N rounds")
    parser.add_argument("--size-audit-path", type=Path, default=Path("artifacts/aas_emitted/size_audit.csv"))
    parser.add_argument("--config-hash", default="", help="Optional externally supplied config hash")
    parser.add_argument("--track-round-metrics", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument(
        "--torch-threads",
        type=int,
        default=0,
        help="CPU intra-op thread count; 0 keeps the PyTorch default",
    )
    parser.add_argument(
        "--torch-interop-threads",
        type=int,
        default=0,
        help="CPU inter-op thread count; 0 keeps the PyTorch default",
    )
    parser.add_argument(
        "--model-summary",
        default=None,
        choices=["cnnlstm", "tft"],
        help="Print the parameter count and dense size for the given backbone, then exit (no training).",
    )
    parser.set_defaults(use_amp=False, normalize_targets=False)
    return parser.parse_args()


def parse_float_alpha(alpha_value: str) -> float:
    text = str(alpha_value).strip()
    if text in {"NA", "", "nan", "NaN", "None"}:
        return 1.0
    try:
        value = float(text)
    except ValueError:
        return 1.0
    if np.isnan(value) or value <= 0:
        return 1.0
    return value


def learning_rate_for_round(cfg: TrainConfig, round_num: int) -> float:
    """Return a deterministic global-round learning rate for local optimizers."""
    if cfg.lr_schedule == "constant" or cfg.rounds <= 1:
        return cfg.lr
    if cfg.lr_schedule == "step":
        return float(cfg.lr * (cfg.lr_step_gamma if round_num >= cfg.lr_step_round else 1.0))
    progress = (round_num - 1) / max(1, cfg.rounds - 1)
    cosine = 0.5 * (1.0 + np.cos(np.pi * progress))
    ratio = cfg.min_lr_ratio + (1.0 - cfg.min_lr_ratio) * cosine
    return float(cfg.lr * ratio)


def parse_beta(beta_value: object, default_beta: int) -> int:
    text = str(beta_value).strip()
    if text in {"NA", "", "nan", "NaN", "None"}:
        return default_beta
    try:
        return int(float(text))
    except ValueError:
        return default_beta


def parse_int_safe(value: object, default_value: int) -> int:
    text = str(value).strip()
    if text in {"NA", "", "nan", "NaN", "None"}:
        return default_value
    try:
        return int(float(text))
    except ValueError:
        return default_value


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def score_metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    h = y_pred - y_true
    neg = h < 0
    pos = ~neg
    score = np.zeros_like(h, dtype=np.float64)
    score[neg] = np.exp(np.clip(-h[neg] / 13.0, -50.0, 50.0)) - 1.0
    score[pos] = np.exp(np.clip(h[pos] / 10.0, -50.0, 50.0)) - 1.0
    return float(np.sum(score))


def weighted_average(vectors: Sequence[np.ndarray], weights: Sequence[float]) -> np.ndarray:
    stacked = np.stack(vectors, axis=0)
    w = np.asarray(weights, dtype=np.float64)
    w = w / np.sum(w)
    return np.tensordot(w, stacked, axes=1)


def fedcompass_compute_tier(client_id: int, run_seed: int, num_tiers: int = FEDCOMPASS_NUM_TIERS) -> int:
    """Deterministic per-client compute-speed tier in [0, num_tiers).

    FedCompass groups clients by computing power. Here each client is assigned a
    fixed speed profile derived deterministically from (client id, seed) via a
    SHA-256 digest, so the tier assignment is stable across rounds and fully
    reproducible given the run seed. Tier 0 is the fastest group; higher tiers
    are progressively slower (more stale).
    """
    digest = hashlib.sha256(f"fedcompass|{int(run_seed)}|{int(client_id)}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], "big")
    return bucket % max(1, int(num_tiers))


def fedcompass_aggregate(
    local_updates: Mapping[int, np.ndarray],
    local_sizes: Mapping[int, int],
    run_seed: int,
    num_tiers: int = FEDCOMPASS_NUM_TIERS,
    staleness_decay: float = FEDCOMPASS_STALENESS_DECAY,
) -> np.ndarray:
    """Computing-power-aware semi-asynchronous aggregation (FedCompass).

    The synchronous round harness cannot run clients asynchronously, so the
    FedCompass scheduler is reproduced as a staleness/grouping-aware weighted
    aggregation that does NOT collapse to FedAvg:

    1. Each participating client is assigned a deterministic compute-speed tier
       ``t in {0, ..., T-1}`` from ``fedcompass_compute_tier`` (tier 0 fastest).
    2. Fast tiers report their fresh current-round delta. Slower tiers, which in
       a real semi-async deployment would arrive late, contribute a partially
       stale delta modelled as the within-tier group-mean delta blended with the
       client's own delta: ``stale_i = (1 - s_t) * delta_i + s_t * tier_mean``,
       where the staleness fraction ``s_t = 1 - decay**t`` grows with the tier
       index. Tier 0 has ``s_0 = 0`` (no staleness); deeper tiers mix in more of
       the lagging tier-average direction.
    3. Each client keeps its sample-size weight, multiplied by a bounded
       staleness weight ``w_t = decay**t in (0, 1]`` so that faster (fresher)
       tiers dominate the aggregate, exactly as FedCompass up-weights timely
       arrivals relative to stale ones.

    The result is a deterministic, sample-and-staleness weighted average of the
    (possibly staleness-blended) client deltas. Because slow tiers inject the
    tier-mean direction and are down-weighted, the output differs measurably from
    the plain sample-weighted FedAvg average whenever more than one tier
    participates.
    """
    used = sorted(local_updates.keys())
    if not used:
        raise ValueError("No local updates available for FedCompass aggregation")

    decay = float(staleness_decay)
    if not (0.0 < decay <= 1.0):
        raise ValueError(f"FedCompass staleness_decay must be in (0, 1], got {decay}")

    tiers = {cid: fedcompass_compute_tier(cid, run_seed, num_tiers) for cid in used}

    # Per-tier sample-weighted mean delta, used as the lagging (stale) direction.
    tier_members: Dict[int, List[int]] = {}
    for cid in used:
        tier_members.setdefault(tiers[cid], []).append(cid)
    tier_mean: Dict[int, np.ndarray] = {}
    for tier, members in tier_members.items():
        tier_mean[tier] = weighted_average(
            [local_updates[cid] for cid in members],
            [float(max(1, int(local_sizes[cid]))) for cid in members],
        )

    blended_updates: List[np.ndarray] = []
    blended_weights: List[float] = []
    for cid in used:
        tier = tiers[cid]
        staleness_fraction = 1.0 - decay ** tier  # s_0 = 0, grows with tier
        staleness_fraction = float(min(max(staleness_fraction, 0.0), 1.0))
        stale_delta = (
            (1.0 - staleness_fraction) * local_updates[cid] + staleness_fraction * tier_mean[tier]
        ).astype(np.float32)
        staleness_weight = decay ** tier  # w_t in (0, 1], fastest tier = 1.0
        blended_updates.append(stale_delta)
        blended_weights.append(float(max(1, int(local_sizes[cid]))) * staleness_weight)

    return weighted_average(blended_updates, blended_weights).astype(np.float32)


def trimmed_mean(vectors: Sequence[np.ndarray], beta: int, *, require_valid_budget: bool = False) -> np.ndarray:
    stacked = np.stack(vectors, axis=0)
    m = stacked.shape[0]
    if beta < 0:
        raise ValueError(f"Trimmed-mean beta must be non-negative, got {beta}")
    if beta == 0:
        return np.mean(stacked, axis=0)
    if m <= 2 * beta:
        if require_valid_budget:
            raise ValueError(
                f"Coordinate trimmed mean requires participants > 2*beta; got participants={m}, beta={beta}"
            )
        return np.mean(stacked, axis=0)
    sorted_vals = np.sort(stacked, axis=0)
    return np.mean(sorted_vals[beta : m - beta, :], axis=0)


def coordinate_median(vectors: Sequence[np.ndarray]) -> np.ndarray:
    return np.median(np.stack(vectors, axis=0), axis=0).astype(np.float32)


def krum_scores(vectors: Sequence[np.ndarray], f: int) -> List[float]:
    stacked = np.stack(vectors, axis=0)
    m = stacked.shape[0]
    neighbor_count = max(1, min(m - 1, m - f - 2))
    scores: List[float] = []
    for i in range(m):
        distances = np.sum((stacked - stacked[i]) ** 2, axis=1)
        nearest = np.sort(distances)[1 : neighbor_count + 1]
        scores.append(float(np.sum(nearest)))
    return scores


def multi_krum(vectors: Sequence[np.ndarray], f: int) -> np.ndarray:
    m = len(vectors)
    if m <= 2 * f + 2:
        return coordinate_median(vectors)
    scores = krum_scores(vectors, f)
    select_count = max(1, m - f - 2)
    selected = np.argsort(np.asarray(scores))[:select_count]
    return np.mean(np.stack([vectors[int(i)] for i in selected], axis=0), axis=0).astype(np.float32)


def bulyan(vectors: Sequence[np.ndarray], f: int) -> np.ndarray:
    remaining = [np.asarray(vector, dtype=np.float32) for vector in vectors]
    m = len(remaining)
    theta = m - 2 * f
    if f <= 0 or theta <= 0 or m < 4 * f + 3:
        return multi_krum(remaining, f)

    selected: List[np.ndarray] = []
    while len(selected) < theta and remaining:
        scores = krum_scores(remaining, f)
        winner = int(np.argmin(np.asarray(scores)))
        selected.append(remaining.pop(winner))

    return trimmed_mean(selected, beta=f)


def geometric_median(vectors: Sequence[np.ndarray], *, max_iter: int = 100, tol: float = 1e-6) -> np.ndarray:
    """Weiszfeld geometric median of the update vectors (GeoFed aggregator).

    GeoFed performs geometry-aware robust aggregation. The geometric median is
    the canonical geometry-aware estimator: it minimises the sum of Euclidean
    distances to the inputs and has a breakdown point of one half, so a minority
    of arbitrarily large Byzantine updates cannot drag it away from the honest
    cluster. The Weiszfeld iteration below is deterministic given the inputs.
    """
    stacked = np.stack(vectors, axis=0).astype(np.float64)
    median = np.mean(stacked, axis=0)
    for _ in range(max_iter):
        distances = np.linalg.norm(stacked - median, axis=1)
        nonzero = distances > 1e-12
        if not np.any(nonzero):
            break
        inv = 1.0 / distances[nonzero]
        weights = inv / np.sum(inv)
        new_median = np.tensordot(weights, stacked[nonzero], axes=1)
        if float(np.linalg.norm(new_median - median)) < tol:
            median = new_median
            break
        median = new_median
    return median.astype(np.float32)


def fltrust_aggregate(
    updates: Sequence[np.ndarray],
    server_update: np.ndarray,
) -> np.ndarray:
    """FLTrust trust-bootstrapped aggregation against a clean server update.

    FLTrust bootstraps trust from a small clean root dataset held by the server.
    Each client update is scored by the ReLU of its cosine similarity with the
    server update (so updates pointing away from the trusted direction get zero
    weight) and rescaled to the server-update magnitude before a trust-weighted
    average. The aggregation is deterministic given the inputs.
    """
    g0 = np.asarray(server_update, dtype=np.float64)
    g0_norm = float(np.linalg.norm(g0)) + 1e-12
    weighted_sum = np.zeros_like(g0)
    trust_total = 0.0
    for update in updates:
        gi = np.asarray(update, dtype=np.float64)
        gi_norm = float(np.linalg.norm(gi)) + 1e-12
        cosine = float(np.dot(gi, g0) / (gi_norm * g0_norm))
        trust = max(0.0, cosine)  # ReLU clipping
        if trust <= 0.0:
            continue
        normalised = gi * (g0_norm / gi_norm)  # rescale to server magnitude
        weighted_sum += trust * normalised
        trust_total += trust
    if trust_total <= 0.0:
        return np.zeros_like(g0).astype(np.float32)
    return (weighted_sum / trust_total).astype(np.float32)


def alie_attack(benign_updates: Sequence[np.ndarray], z: float) -> np.ndarray:
    """A Little Is Enough (ALIE) optimisation attack.

    ALIE crafts a malicious update that stays inside the honest variance envelope
    so coordinate-wise statistical filters cannot detect it: the attacker moves
    ``z`` standard deviations against the benign coordinate-wise mean,
    ``mu - z * sigma``. The same crafted vector is shared by every colluding
    attacker (the worst case for the defender).
    """
    stacked = np.stack(benign_updates, axis=0).astype(np.float64)
    mu = np.mean(stacked, axis=0)
    sigma = np.std(stacked, axis=0)
    return (mu - float(z) * sigma).astype(np.float32)


def ipm_attack(benign_updates: Sequence[np.ndarray], epsilon: float) -> np.ndarray:
    """Inner-Product Manipulation (IPM) optimisation attack.

    IPM points the aggregate against the honest descent direction while keeping a
    small magnitude: the colluding attackers submit ``-epsilon * mean(benign)``,
    so the inner product between the aggregated update and the true gradient
    direction becomes negative without producing an obvious magnitude outlier.
    """
    stacked = np.stack(benign_updates, axis=0).astype(np.float64)
    mu = np.mean(stacked, axis=0)
    return (-float(epsilon) * mu).astype(np.float32)


def simulate_blockchain_overhead(payload_blobs: Sequence[bytes], hash_rounds: int) -> float:
    start = time.perf_counter()
    for blob in payload_blobs:
        digest = blob
        for _ in range(hash_rounds):
            digest = hashlib.sha256(digest).digest()
    return time.perf_counter() - start


def build_client_indices(unit_arr: np.ndarray, partitions: Dict[int, List[int]]) -> Dict[int, np.ndarray]:
    indices: Dict[int, np.ndarray] = {}
    for client_id, engines in partitions.items():
        if not engines:
            indices[client_id] = np.array([], dtype=np.int64)
            continue
        mask = np.isin(unit_arr, np.asarray(engines, dtype=np.int32))
        indices[client_id] = np.where(mask)[0]
    return indices


def choose_participants(method: str, all_clients: Sequence[int], rng: np.random.Generator, participation_rate: float) -> List[int]:
    if method != "DAG-FL":
        return list(all_clients)
    k = max(1, int(len(all_clients) * participation_rate))
    return sorted(rng.choice(np.asarray(all_clients), size=k, replace=False).tolist())


def select_dag_tips(
    dag_nodes: Mapping[str, DAGNode],
    dag_tip_ids: Sequence[str],
    rng: np.random.Generator,
    k: int = 2,
) -> List[str]:
    if not dag_tip_ids:
        return []
    tip_ids = list(dag_tip_ids)
    count = min(k, len(tip_ids))
    weights = np.asarray([max(1e-6, dag_nodes[tip].cumulative_weight) for tip in tip_ids], dtype=np.float64)
    weights = weights / weights.sum()
    return rng.choice(np.asarray(tip_ids), size=count, replace=False, p=weights).tolist()


def dag_reference_state(dag_nodes: Mapping[str, DAGNode], parent_ids: Sequence[str]) -> np.ndarray:
    if not parent_ids:
        raise ValueError("DAG reference state requires at least one parent")
    return weighted_average(
        [dag_nodes[parent_id].state for parent_id in parent_ids],
        [dag_nodes[parent_id].cumulative_weight for parent_id in parent_ids],
    ).astype(np.float32)


def dag_depth_smoke(rounds: int = 4, num_clients: int = 5, participation_rate: float = 0.8, seed: int = 42) -> int:
    """Small deterministic DAG-FL structural smoke test used by acceptance."""
    rng = np.random.default_rng(seed)
    nodes: Dict[str, DAGNode] = {
        "genesis": DAGNode(
            node_id="genesis",
            state=np.zeros(1, dtype=np.float32),
            cumulative_weight=1.0,
            depth=0,
        )
    }
    tips: List[str] = ["genesis"]
    clients = list(range(num_clients))
    for r in range(1, rounds + 1):
        participants = choose_participants("DAG-FL", clients, rng, participation_rate)
        new_tips: List[str] = []
        consumed: set[str] = set()
        for cid in participants:
            parents = select_dag_tips(nodes, tips, rng, k=2)
            if not parents:
                parents = [tips[-1]]
            parent_weight = sum(nodes[parent].cumulative_weight for parent in parents)
            parent_depth = max(nodes[parent].depth for parent in parents)
            node_id = f"r{r:03d}_c{cid:02d}_{len(nodes):04d}"
            nodes[node_id] = DAGNode(
                node_id=node_id,
                state=np.asarray([r + cid / 100.0], dtype=np.float32),
                cumulative_weight=parent_weight + 1.0,
                depth=parent_depth + 1,
            )
            for parent in parents:
                nodes[parent].children += 1
                consumed.add(parent)
            new_tips.append(node_id)
        tips = [tip for tip in tips if tip not in consumed] + new_tips
    return max(node.depth for node in nodes.values())


def choose_attackers(
    participants: Sequence[int],
    attack_clients: int,
    sample_counts: Dict[int, int],
    selection: str = "largest",
    seed: int = 0,
) -> List[int]:
    if attack_clients <= 0:
        return []
    if selection == "random-fixed":
        ranked = np.random.default_rng(seed).permutation(
            np.asarray(sorted(participants), dtype=np.int64)
        ).tolist()
    else:
        ranked = sorted(participants, key=lambda c: sample_counts.get(c, 0), reverse=True)
    return ranked[:attack_clients]


def flatten_state(model: nn.Module) -> np.ndarray:
    with torch.no_grad():
        return parameters_to_vector(model.parameters()).detach().cpu().numpy().astype(np.float32)


def load_vector_to_model(model: nn.Module, vec: np.ndarray, device: torch.device) -> None:
    with torch.no_grad():
        tv = torch.from_numpy(vec.astype(np.float32)).to(device)
        vector_to_parameters(tv, model.parameters())


def parameter_group_name(name: str) -> str:
    # CNN-LSTM backbone groups.
    if name.startswith("conv1."):
        return "conv1"
    if name.startswith("conv2."):
        return "conv2"
    if name.startswith("lstm."):
        return "lstm"
    if name.startswith("fc."):
        return "fc"
    # TFT backbone groups: keep each transformer encoder layer as its own named
    # group so the per-layer compression and AAS metadata reflect the deeper
    # architecture (more named layers than the CNN-LSTM, matching the paper).
    if name.startswith("encoder.layers."):
        parts = name.split(".")
        # encoder.layers.<idx>.<...> -> "encoder_layer_<idx>"
        return f"encoder_layer_{parts[2]}"
    return name.split(".", 1)[0]


def vector_to_layer_groups(model: nn.Module, vec: np.ndarray) -> Dict[str, np.ndarray]:
    grouped_parts: Dict[str, List[np.ndarray]] = {}
    offset = 0
    for name, param in model.named_parameters():
        n = param.numel()
        group_name = parameter_group_name(name)
        grouped_parts.setdefault(group_name, []).append(vec[offset : offset + n].astype(np.float32).reshape(-1))
        offset += n
    if offset != len(vec):
        raise ValueError(f"Vector length mismatch: consumed {offset}, got {len(vec)}")
    return {
        group_name: np.concatenate(parts).astype(np.float32)
        for group_name, parts in grouped_parts.items()
    }


def layer_groups_to_vector(model: nn.Module, groups: Mapping[str, np.ndarray]) -> np.ndarray:
    offsets: Dict[str, int] = {}
    parts = []
    for name, param in model.named_parameters():
        group_name = parameter_group_name(name)
        if group_name not in groups:
            raise KeyError(f"Missing layer group: {group_name}")
        group = np.asarray(groups[group_name], dtype=np.float32).reshape(-1)
        offset = offsets.get(group_name, 0)
        n = param.numel()
        parts.append(group[offset : offset + n])
        offsets[group_name] = offset + n
    return np.concatenate(parts).astype(np.float32)


def zero_residual_state(model: nn.Module) -> Dict[str, np.ndarray]:
    zero_vec = np.zeros_like(flatten_state(model), dtype=np.float32)
    return vector_to_layer_groups(model, zero_vec)


def train_local_torch(
    base_model: nn.Module,
    global_vec: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    rng: np.random.Generator,
    cfg: TrainConfig,
    prox_mu: float,
    c_server: Optional[np.ndarray],
    c_client: Optional[np.ndarray],
) -> Tuple[np.ndarray, int]:
    device = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")

    model = build_model(cfg.backbone, n_features=X.shape[2], window=X.shape[1]).to(device)
    load_vector_to_model(model, global_vec, device)
    model.train()

    if cfg.optimizer == "sgd":
        optimizer = torch.optim.SGD(
            model.parameters(), lr=cfg.lr, momentum=cfg.sgd_momentum, weight_decay=cfg.weight_decay
        )
    elif cfg.optimizer == "adamw":
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    criterion = nn.MSELoss()

    global_t = torch.from_numpy(global_vec).to(device)
    c_server_t = torch.from_numpy(c_server).to(device) if c_server is not None else None
    c_client_t = torch.from_numpy(c_client).to(device) if c_client is not None else None

    n = X.shape[0]
    steps = 0
    grad_accum_steps = max(1, int(cfg.grad_accum_steps))
    use_amp = bool(cfg.use_amp and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if hasattr(torch, "amp") else None
    autocast_ctx = (
        lambda: torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True)
        if use_amp
        else nullcontext()
    )

    optimizer.zero_grad(set_to_none=True)
    pending_batches = 0
    for _ in range(cfg.local_epochs):
        order = rng.permutation(n)
        for batch_index, start in enumerate(range(0, n, cfg.batch_size)):
            idx = order[start : start + cfg.batch_size]
            xb = torch.from_numpy(X[idx]).to(device)
            yb = torch.from_numpy(y[idx]).to(device)
            if cfg.normalize_targets:
                yb = yb / cfg.max_prediction

            with autocast_ctx():
                pred = model(xb)
                loss = criterion(pred, yb)

                if prox_mu > 0.0:
                    w_vec = parameters_to_vector(model.parameters())
                    prox_term = 0.5 * prox_mu * torch.sum((w_vec - global_t) ** 2)
                    loss = loss + prox_term

                loss = loss / grad_accum_steps

            if use_amp and scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            pending_batches += 1

            is_last_batch = batch_index == int(np.ceil(n / cfg.batch_size)) - 1
            if pending_batches < grad_accum_steps and not is_last_batch:
                continue

            if use_amp and scaler is not None:
                scaler.unscale_(optimizer)

            # SCAFFOLD-style correction: g <- g - c_client + c_server
            if c_server_t is not None and c_client_t is not None:
                grads = []
                for p in model.parameters():
                    if p.grad is None:
                        grads.append(torch.zeros_like(p).view(-1))
                    else:
                        grads.append(p.grad.view(-1))
                grad_vec = torch.cat(grads)
                grad_vec = grad_vec - c_client_t + c_server_t

                offset = 0
                for p in model.parameters():
                    nparam = p.numel()
                    gslice = grad_vec[offset : offset + nparam].view_as(p)
                    if p.grad is None:
                        p.grad = gslice.clone()
                    else:
                        p.grad.copy_(gslice)
                    offset += nparam

            if cfg.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)

            if use_amp and scaler is not None:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            steps += 1
            pending_batches = 0

    local_vec = flatten_state(model)
    return local_vec, steps


def predict_torch(model_vec: np.ndarray, n_features: int, X_test: np.ndarray, cfg: TrainConfig) -> np.ndarray:
    device = torch.device(cfg.device if cfg.device != "cuda" or torch.cuda.is_available() else "cpu")
    model = build_model(cfg.backbone, n_features=n_features, window=X_test.shape[1]).to(device)
    load_vector_to_model(model, model_vec, device)
    model.eval()
    outputs: List[np.ndarray] = []
    batch_size = max(1, int(cfg.prediction_batch_size))
    with torch.no_grad():
        for start in range(0, len(X_test), batch_size):
            xb = torch.from_numpy(X_test[start : start + batch_size]).to(device)
            outputs.append(model(xb).detach().cpu().numpy().astype(np.float32))
    out = np.concatenate(outputs) if outputs else np.zeros((0,), dtype=np.float32)
    if cfg.normalize_targets:
        out = out * cfg.max_prediction
    return np.clip(out, 0.0, cfg.max_prediction)


def load_ncmapss_bundle(ncmapss_file: Path | None, window_size: int) -> Dict[str, np.ndarray]:
    """Load the N-CMAPSS DS02 bundle via the dedicated preprocessing module.

    Raises a clear, actionable error if the HDF5 file is missing or h5py is not
    installed; never fabricates data.
    """
    return ncmapss_prep.prepare_ncmapss_bundle(ncmapss_file, window_size=window_size)


def ncmapss_engine_partition(unit_train: np.ndarray) -> Dict[int, List[int]]:
    """One development engine unit per gateway (K=6 for DS02)."""
    return ncmapss_prep.ncmapss_engine_partition(unit_train.tolist())


def load_dataset_bundle(
    data_dir: Path,
    subset: str,
    window_size: int,
    max_rul: int,
    drop_sensors: Sequence[int],
    pad_short_sequences: bool,
    multi_regime: bool,
    ncmapss_file: Path | None = None,
    ncmapss_window_size: int = 50,
) -> Dict[str, np.ndarray]:
    if subset == NCMAPSS_DATASET:
        return load_ncmapss_bundle(ncmapss_file, ncmapss_window_size)

    train_df, test_df, rul_df = prep.load_subset(data_dir, subset)
    feature_cols = prep.select_feature_columns(drop_sensors)
    if multi_regime:
        train_df, test_df, _ = prep.minmax_scale_by_regime(train_df, test_df, feature_cols)
    else:
        train_df, test_df, _ = prep.minmax_scale(train_df, test_df, feature_cols)
    train_df = prep.add_train_rul(train_df, max_rul)
    test_df = prep.add_test_rul(test_df, rul_df, max_rul)

    train_windows = prep.build_windows(
        train_df,
        feature_cols,
        window_size,
        pad_short_sequences=pad_short_sequences,
    )
    test_windows_last = prep.build_last_windows(
        test_df,
        feature_cols,
        window_size,
        pad_short_sequences=pad_short_sequences,
    )

    return {
        "X_train": train_windows.X.astype(np.float32),
        "y_train": train_windows.y.astype(np.float32),
        "unit_train": train_windows.unit.astype(np.int32),
        "X_test": test_windows_last.X.astype(np.float32),
        "y_test": test_windows_last.y.astype(np.float32),
        "n_features": int(train_windows.X.shape[2]),
    }


def filter_run_matrix(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    out = df.copy()

    if args.families:
        out = out[out["experiment_family"].isin(set(parse_list(args.families)))]
    if args.datasets:
        out = out[out["dataset"].isin(set(parse_list(args.datasets)))]
    if args.methods:
        out = out[out["method"].isin(set(parse_list(args.methods)))]
    if args.seeds:
        seeds = set(int(x) for x in parse_list(args.seeds))
        out = out[out["seed"].astype(int).isin(seeds)]
    if args.alphas:
        alphas = set(parse_list(args.alphas))
        out = out[out["alpha"].astype(str).isin(alphas)]
    if args.attack_modes:
        out = out[out["attack_mode"].astype(str).isin(set(parse_list(args.attack_modes)))]
    if args.attack_clients:
        attack_clients = set(int(x) for x in parse_list(args.attack_clients))
        out = out[out["attack_clients"].astype(int).isin(attack_clients)]
    if args.betas:
        betas = set(int(x) for x in parse_list(args.betas))
        numeric_beta = pd.to_numeric(out["beta"], errors="coerce")
        out = out[numeric_beta.isin(betas)]

    if args.num_shards < 1:
        raise ValueError("--num-shards must be at least 1")
    if not (0 <= args.shard_index < args.num_shards):
        raise ValueError("--shard-index must satisfy 0 <= shard-index < num-shards")
    if args.num_shards > 1:
        positions = np.arange(len(out))
        out = out[(positions % args.num_shards) == args.shard_index]

    if args.max_runs and args.max_runs > 0:
        out = out.head(args.max_runs)

    return out.reset_index(drop=True)


def load_existing_run_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    df = pd.read_csv(path)
    if "status" in df.columns:
        df = df[df["status"].astype(str) == "ok"]
    return set(df["run_id"].astype(str).tolist())


def resolve_git_commit(workdir: Path) -> str:
    proc = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=workdir,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    if proc.returncode != 0:
        return "unknown"
    return proc.stdout.strip() or "unknown"


def make_config_hash(args: argparse.Namespace) -> str:
    payload = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
        if key not in {"resume", "fail_fast", "config_hash", "stop_after_round"}
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def write_campaign_manifest(args: argparse.Namespace, git_commit: str, config_hash: str) -> None:
    campaign_dir = args.output.parent
    campaign_dir.mkdir(parents=True, exist_ok=True)

    audit = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "config_hash": config_hash,
        "platform": platform.platform(),
        "uname": " ".join(platform.uname()),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "mps_available": bool(torch.backends.mps.is_available()),
    }
    for name, cmd in {
        "lscpu": ["lscpu"],
        "nvidia_smi": ["nvidia-smi"],
    }.items():
        try:
            proc = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=8)
            audit[name] = proc.stdout.strip() if proc.returncode == 0 else ""
        except (FileNotFoundError, subprocess.TimeoutExpired):
            audit[name] = ""

    (campaign_dir / "hardware.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    (campaign_dir / "git_commit.txt").write_text(git_commit + "\n", encoding="utf-8")
    manifest = {
        "output": str(args.output),
        "run_matrix": str(args.run_matrix),
        "round_log_dir": str(args.round_log_dir),
        "checkpoint_dir": str(args.checkpoint_dir),
        "timestamp_utc": audit["timestamp_utc"],
        "git_commit": git_commit,
        "config_hash": config_hash,
        "secure_aggregation_backend": SECURE_AGGREGATION_BACKEND,
        "support_disclosure": SUPPORT_DISCLOSURE,
        "support_confidentiality": SUPPORT_CONFIDENTIALITY,
        "public_trim_membership": PUBLIC_TRIM_MEMBERSHIP,
    }
    (campaign_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def latest_checkpoint_path(checkpoint_dir: Path, run_id: str) -> Path | None:
    run_dir = checkpoint_dir / run_id
    if not run_dir.exists():
        return None
    candidates = sorted(run_dir.glob("checkpoint_round_*.pt"))
    return candidates[-1] if candidates else None


def save_checkpoint(path: Path, payload: Mapping[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(payload), path)
    torch.save(dict(payload), path.parent / "latest.pt")


def load_checkpoint(path: Path) -> Dict[str, object]:
    return torch.load(path, map_location="cpu", weights_only=False)


def dag_nodes_to_checkpoint(nodes: Mapping[str, DAGNode]) -> Dict[str, Dict[str, object]]:
    return {
        node_id: {
            "state": node.state,
            "cumulative_weight": node.cumulative_weight,
            "depth": node.depth,
            "children": node.children,
        }
        for node_id, node in nodes.items()
    }


def dag_nodes_from_checkpoint(raw_nodes: Mapping[str, Mapping[str, object]]) -> Dict[str, DAGNode]:
    return {
        node_id: DAGNode(
            node_id=node_id,
            state=np.asarray(payload["state"], dtype=np.float32),
            cumulative_weight=float(payload["cumulative_weight"]),
            depth=int(payload["depth"]),
            children=int(payload.get("children", 0)),
        )
        for node_id, payload in raw_nodes.items()
    }


def write_size_audit_rows(rows: List[Dict[str, object]], path: Path | None) -> None:
    if not rows or path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "run_id",
        "dataset",
        "alpha",
        "seed",
        "method",
        "round",
        "client_id",
        "layer_name",
        "total_params",
        "selected_params",
        "raw_bytes",
        "compressed_payload_bytes",
        "compression_ratio",
        "relative_l2_error",
        "clip_threshold",
        "quantization_scope",
    ]
    write_header = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def write_results(rows: List[Dict[str, object]], output_path: Path, append: bool) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fields = [
        "run_id",
        "experiment_family",
        "dataset",
        "alpha",
        "seed",
        "method",
        "attack_mode",
        "attack_clients",
        "beta",
        "aggregation_rule",
        "secure_aggregation_backend",
        "support_disclosure",
        "support_confidentiality",
        "public_trim_membership",
        "rounds",
        "local_epochs",
        "central_epochs",
        "learning_rate",
        "lr_schedule",
        "lr_step_round",
        "lr_step_gamma",
        "optimizer",
        "sgd_momentum",
        "weight_decay",
        "server_ema_decay",
        "server_ema_start",
        "attacker_selection",
        "sign_flip_factor",
        "scaled_attack_factor",
        "validation_last_window",
        "validation_engine_fraction",
        "early_stopping_patience",
        "best_validation_round",
        "best_validation_rmse",
        "rmse",
        "score",
        "train_seconds",
        "raw_bytes",
        "compressed_payload_bytes",
        "metadata_bytes",
        "transmitted_bytes",
        "compression_ratio",
        "metadata_overhead_pct",
        "blockchain_overhead_sec",
        "trim_mask_enabled",
        "residual_ema_enabled",
        "clip_kappa",
        "clip_mode",
        "static_clip_threshold",
        "quantization_scope",
        "quarantine_threshold",
        "quarantine_honest_flag_rate",
        "quarantine_attacker_flag_rate",
        "trim_mask_bytes",
        "trim_tau_mix",
        "round_log_path",
        "timestamp_utc",
        "git_commit",
        "config_hash",
        "status",
        "error",
    ]

    # Resume may append to an artifact produced by an older runner schema.
    # Never append wider rows below a stale header: migrate the existing file
    # atomically first so every subsequent row remains column-aligned.
    if append and output_path.exists():
        with output_path.open("r", newline="", encoding="utf-8") as f:
            existing = list(csv.reader(f))
        old_fields = existing[0] if existing else []
        if old_fields and old_fields != fields:
            unknown = [name for name in old_fields if name not in fields]
            if unknown:
                raise ValueError(
                    f"cannot migrate result schema for {output_path}: "
                    f"unknown columns {unknown}"
                )
            migrated: List[Dict[str, object]] = []
            defaults: Dict[str, object] = {
                "clip_mode": "adaptive",
                "static_clip_threshold": "",
                "quantization_scope": "per-layer",
            }
            for line_number, values in enumerate(existing[1:], start=2):
                if len(values) != len(old_fields):
                    raise ValueError(
                        f"cannot migrate result schema for {output_path}: "
                        f"line {line_number} has {len(values)} values for "
                        f"{len(old_fields)} columns"
                    )
                record: Dict[str, object] = dict(zip(old_fields, values))
                for name, value in defaults.items():
                    record.setdefault(name, value)
                migrated.append(record)
            temporary = output_path.with_suffix(output_path.suffix + ".schema.tmp")
            with temporary.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader()
                writer.writerows(migrated)
            temporary.replace(output_path)

    mode = "a" if append and output_path.exists() else "w"
    write_header = not (append and output_path.exists())

    with output_path.open(mode, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def run_single_training(
    row: pd.Series,
    cfg: TrainConfig,
    data_bundle: Dict[str, np.ndarray],
    client_indices: Dict[int, np.ndarray],
    run_seed: int,
    num_clients: int,
    round_log_dir: Path,
    git_commit: str,
    config_hash: str,
) -> Dict[str, object]:
    method = str(row["method"])
    family = str(row["experiment_family"])
    attack_mode = str(row["attack_mode"])
    attack_clients = parse_int_safe(row.get("attack_clients", 0), 0)
    beta = parse_beta(row.get("beta", cfg.beta), cfg.beta)
    rule = aggregation_rule(method)

    # Seed model initialisation as well as client sampling. The original runner
    # seeded only NumPy, so the same run-matrix row could start from a different
    # global model on every invocation.
    if hasattr(torch, "manual_seed"):
        torch.manual_seed(int(run_seed))
    if hasattr(torch, "cuda") and torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(run_seed))
    if hasattr(torch, "backends") and hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    X_train = data_bundle["X_train"]
    y_train = data_bundle["y_train"]
    X_test = data_bundle["X_test"]
    y_test = data_bundle["y_test"]
    n_features = int(data_bundle["n_features"])

    # Model selection must never inspect C-MAPSS test labels.  For calibration,
    # reserve exactly one end-of-trajectory window per training engine.  This
    # mirrors the test protocol (one final window per engine), avoids temporal
    # overlap in the validation targets, and leaves all earlier windows for FL.
    X_val: Optional[np.ndarray] = None
    y_val: Optional[np.ndarray] = None
    if cfg.validation_engine_fraction > 0.0:
        unit_train = np.asarray(data_bundle["unit_train"])
        unique_units = np.unique(unit_train)
        n_val_units = max(1, int(round(unique_units.size * cfg.validation_engine_fraction)))
        n_val_units = min(n_val_units, max(1, unique_units.size - num_clients))
        validation_rng = np.random.default_rng(run_seed + 8675309)
        validation_units = validation_rng.choice(unique_units, size=n_val_units, replace=False)
        val_indices = np.flatnonzero(np.isin(unit_train, validation_units)).astype(np.int64)
        val_set = set(int(i) for i in val_indices)
        X_val = X_train[val_indices]
        y_val = y_train[val_indices]
        client_indices = {
            cid: np.asarray([int(i) for i in indices if int(i) not in val_set], dtype=np.int64)
            for cid, indices in client_indices.items()
        }
    elif cfg.validation_last_window:
        unit_train = np.asarray(data_bundle["unit_train"])
        val_indices = np.asarray(
            [np.flatnonzero(unit_train == unit)[-1] for unit in np.unique(unit_train)],
            dtype=np.int64,
        )
        val_set = set(int(i) for i in val_indices)
        X_val = X_train[val_indices]
        y_val = y_train[val_indices]
        client_indices = {
            cid: np.asarray([int(i) for i in indices if int(i) not in val_set], dtype=np.int64)
            for cid, indices in client_indices.items()
        }

    base_model = build_model(cfg.backbone, n_features=n_features, window=int(X_train.shape[1]))
    w_global = flatten_state(base_model)
    dag_nodes: Dict[str, DAGNode] = {}
    dag_tip_ids: List[str] = []
    if method == "DAG-FL":
        dag_nodes["genesis"] = DAGNode(
            node_id="genesis",
            state=w_global.copy(),
            cumulative_weight=1.0,
            depth=0,
        )
        dag_tip_ids = ["genesis"]

    rng = np.random.default_rng(run_seed)

    client_residuals = {cid: zero_residual_state(base_model) for cid in range(num_clients)}
    client_c = {cid: np.zeros_like(w_global, dtype=np.float32) for cid in range(num_clients)}
    server_c = np.zeros_like(w_global, dtype=np.float32)

    raw_bytes_total = 0
    compressed_bytes_total = 0
    metadata_bytes_total = 0
    transmitted_bytes_total = 0
    blockchain_overhead_total = 0.0

    round_rows: List[Dict[str, object]] = []
    size_audit_rows: List[Dict[str, object]] = []
    start_round = 1

    all_clients = list(range(num_clients))
    sample_counts = {cid: int(len(client_indices[cid])) for cid in all_clients}

    method_uses_prox = method in {
        "FedProx",
        "AASFed",
        "AASFed-NoEF",
        "AASFed-NoByz",
        "AASFed-NoMask",
        "AASFed-NoEMA",
        "AASFed-Median",
        "AASFed-MultiKrum",
        "AASFed-Bulyan",
    }
    method_uses_scaffold = method == "SCAFFOLD"
    method_uses_fedcompass = method == "FedCompass"
    method_uses_trimmed = method in TRIMMED_MEAN_METHODS
    method_uses_median = method == "AASFed-Median"
    method_uses_multikrum = method == "AASFed-MultiKrum"
    method_uses_bulyan = method == "AASFed-Bulyan"
    method_uses_geomedian = method == "GeoFed"
    method_uses_fltrust = method == "FLTrust"
    method_uses_compression = method in {
        "AASFed",
        "AASFed-NoEF",
        "AASFed-NoByz",
        "AASFed-NoMask",
        "AASFed-NoEMA",
        "AASFed-Median",
        "AASFed-MultiKrum",
        "AASFed-Bulyan",
    }
    method_uses_ef = method in {
        "AASFed",
        "AASFed-NoByz",
        "AASFed-NoMask",
        "AASFed-NoEMA",
        "AASFed-Median",
        "AASFed-MultiKrum",
        "AASFed-Bulyan",
    }
    # Trim-acknowledgement mask and adaptive residual decay (manuscript Eqs.
    # tamr and adaptive_ema); both act only on trimmed-mean variants with EF.
    use_trim_mask = method_uses_trimmed and method_uses_ef and method in TRIM_MASK_METHODS
    use_residual_ema = method_uses_trimmed and method_uses_ef and method in RESIDUAL_EMA_METHODS
    trim_log_rows: List[Dict[str, object]] = []
    last_trim_rate: Dict[int, float] = {}
    quarantine_counts = {"honest_flags": 0, "honest_records": 0, "attacker_flags": 0, "attacker_records": 0}
    trim_mask_bytes_total = 0
    theta_q_last = float("nan")
    stats_rng = np.random.default_rng(run_seed + 424242)
    stats_coords: Optional[np.ndarray] = None
    trim_indicator_history: Dict[int, List[np.ndarray]] = {}

    final_predictions: Optional[np.ndarray] = None
    server_ema_state: Optional[np.ndarray] = None
    best_validation_rmse = float("inf")
    best_validation_round = 0
    best_validation_state: Optional[np.ndarray] = None
    validation_bad_rounds = 0

    if cfg.resume_checkpoints and method not in {"Centralized", "LocalOnly"}:
        ckpt_path = latest_checkpoint_path(cfg.checkpoint_dir, str(row["run_id"]))
        if ckpt_path is not None:
            ckpt = load_checkpoint(ckpt_path)
            saved_hash = str(ckpt.get("config_hash", ""))
            if saved_hash and saved_hash != config_hash:
                raise RuntimeError(
                    f"checkpoint configuration mismatch for {row['run_id']}: "
                    f"saved={saved_hash} current={config_hash}"
                )
            w_global = np.asarray(ckpt["w_global"], dtype=np.float32)
            client_residuals = {
                int(cid): {name: np.asarray(arr, dtype=np.float32) for name, arr in residuals.items()}
                for cid, residuals in ckpt.get("client_residuals", {}).items()
            }
            for cid in range(num_clients):
                client_residuals.setdefault(cid, zero_residual_state(base_model))
            client_c = {
                int(cid): np.asarray(vec, dtype=np.float32)
                for cid, vec in ckpt.get("client_c", {}).items()
            }
            for cid in range(num_clients):
                client_c.setdefault(cid, np.zeros_like(w_global, dtype=np.float32))
            server_c = np.asarray(ckpt.get("server_c", server_c), dtype=np.float32)
            raw_bytes_total = int(ckpt.get("raw_bytes_total", raw_bytes_total))
            compressed_bytes_total = int(ckpt.get("compressed_bytes_total", compressed_bytes_total))
            metadata_bytes_total = int(ckpt.get("metadata_bytes_total", metadata_bytes_total))
            transmitted_bytes_total = int(ckpt.get("transmitted_bytes_total", transmitted_bytes_total))
            blockchain_overhead_total = float(ckpt.get("blockchain_overhead_total", blockchain_overhead_total))
            round_rows = list(ckpt.get("round_rows", []))
            size_audit_rows = list(ckpt.get("size_audit_rows", []))
            rng.bit_generator.state = ckpt["rng_state"]  # type: ignore[index]
            last_trim_rate = {int(k): float(v) for k, v in ckpt.get("last_trim_rate", {}).items()}
            quarantine_counts.update(ckpt.get("quarantine_counts", {}))
            trim_mask_bytes_total = int(ckpt.get("trim_mask_bytes_total", 0))
            trim_log_rows = list(ckpt.get("trim_log_rows", []))
            best_validation_rmse = float(ckpt.get("best_validation_rmse", best_validation_rmse))
            best_validation_round = int(ckpt.get("best_validation_round", best_validation_round))
            saved_best_state = ckpt.get("best_validation_state")
            if saved_best_state is not None:
                best_validation_state = np.asarray(saved_best_state, dtype=np.float32)
            validation_bad_rounds = int(ckpt.get("validation_bad_rounds", validation_bad_rounds))
            saved_server_ema = ckpt.get("server_ema_state")
            if saved_server_ema is not None:
                server_ema_state = np.asarray(saved_server_ema, dtype=np.float32)
            if method == "DAG-FL":
                dag_nodes = dag_nodes_from_checkpoint(ckpt.get("dag_nodes", {}))
                dag_tip_ids = [str(x) for x in ckpt.get("dag_tip_ids", [])]
            start_round = int(ckpt["round"]) + 1

    # Centralized uses all samples as one optimization process.
    if method == "Centralized":
        start_train = time.perf_counter()
        local_cfg = TrainConfig(**{**cfg.__dict__, "rounds": 1, "local_epochs": max(1, cfg.central_epochs)})
        w_global, _ = train_local_torch(
            base_model=base_model,
            global_vec=w_global,
            X=X_train,
            y=y_train,
            rng=np.random.default_rng(run_seed),
            cfg=local_cfg,
            prox_mu=0.0,
            c_server=None,
            c_client=None,
        )
        train_seconds = time.perf_counter() - start_train
    elif method == "LocalOnly":
        start_train = time.perf_counter()
        preds = []
        pred_weights = []
        local_cfg = TrainConfig(**{**cfg.__dict__, "rounds": 1, "local_epochs": max(1, cfg.central_epochs)})
        for cid in all_clients:
            idx = client_indices[cid]
            if len(idx) == 0:
                continue
            if cfg.max_client_samples > 0 and len(idx) > cfg.max_client_samples:
                idx = rng.choice(idx, size=cfg.max_client_samples, replace=False)
            local_vec, _ = train_local_torch(
                base_model=base_model,
                global_vec=w_global,
                X=X_train[idx],
                y=y_train[idx],
                rng=np.random.default_rng(run_seed + cid),
                cfg=local_cfg,
                prox_mu=0.0,
                c_server=None,
                c_client=None,
            )
            preds.append(predict_torch(local_vec, n_features, X_test, cfg))
            pred_weights.append(float(len(idx)))
        if preds:
            final_predictions = weighted_average(preds, pred_weights)
        train_seconds = time.perf_counter() - start_train
    else:
        start_train = time.perf_counter()

        for r in range(start_round, cfg.rounds + 1):
            round_start = time.perf_counter()
            round_lr = learning_rate_for_round(cfg, r)
            # Error-feedback buffers are expressed in update units.  Reusing a
            # buffer accumulated under a larger learning rate after a schedule
            # drop replays stale mass at the old scale and can move the global
            # model even when the new rate is zero.  Rescale at the schedule
            # boundary so the feedback remains consistent with the optimiser.
            if method_uses_ef and r > 1:
                previous_lr = learning_rate_for_round(cfg, r - 1)
                if previous_lr > 0.0 and round_lr < previous_lr:
                    residual_scale = np.float32(round_lr / previous_lr)
                    client_residuals = {
                        cid: {name: (arr * residual_scale).astype(np.float32) for name, arr in residual.items()}
                        for cid, residual in client_residuals.items()
                    }
            round_cfg = TrainConfig(**{**cfg.__dict__, "lr": round_lr})
            participants = choose_participants(method, all_clients, rng, cfg.participation_rate)
            attackers = choose_attackers(
                participants,
                attack_clients,
                sample_counts,
                selection=cfg.attacker_selection,
                seed=run_seed + 424242,
            )

            local_updates: Dict[int, np.ndarray] = {}
            local_sizes: Dict[int, int] = {}
            scaffold_delta_c: Dict[int, np.ndarray] = {}
            dag_parent_ids_by_client: Dict[int, List[str]] = {}
            dag_local_state_by_client: Dict[int, np.ndarray] = {}
            payload_blobs: List[bytes] = []

            # Raw (pre-compression) per-client deltas, used to craft collusion
            # attacks (ALIE, IPM) from the honest updates and to build the
            # FLTrust clean server update before aggregation.
            raw_deltas: Dict[int, np.ndarray] = {}
            client_base_by_id: Dict[int, np.ndarray] = {}
            collusion_attack = attack_mode in COLLUSION_ATTACKS and len(attackers) > 0

            for cid in participants:
                idx = client_indices[cid]
                if len(idx) == 0:
                    continue

                if cfg.max_client_samples > 0 and len(idx) > cfg.max_client_samples:
                    idx = rng.choice(idx, size=cfg.max_client_samples, replace=False)

                Xc = X_train[idx]
                yc = y_train[idx]
                if cid in attackers and attack_mode == "label_flip":
                    # Regression analogue of label flipping: reflect RUL around
                    # the declared output range before local optimisation.
                    yc = (cfg.max_prediction - yc).astype(np.float32)
                local_sizes[cid] = len(idx)

                client_base_vec = w_global
                if method == "DAG-FL":
                    parent_ids = select_dag_tips(dag_nodes, dag_tip_ids, rng, k=2)
                    if not parent_ids and dag_tip_ids:
                        parent_ids = [dag_tip_ids[-1]]
                    if parent_ids:
                        client_base_vec = dag_reference_state(dag_nodes, parent_ids)
                    dag_parent_ids_by_client[cid] = parent_ids
                client_base_by_id[cid] = client_base_vec

                if round_cfg.lr == 0.0:
                    # Exact no-op optimisation.  Preserve the protocol rounds
                    # and byte accounting without spending GPU time on forward/
                    # backward passes that cannot change any parameter.
                    local_vec = client_base_vec.copy()
                    steps = cfg.local_epochs * max(1, int(np.ceil(len(Xc) / cfg.batch_size)))
                else:
                    local_vec, steps = train_local_torch(
                        base_model=base_model,
                        global_vec=client_base_vec,
                        X=Xc,
                        y=yc,
                        rng=np.random.default_rng(run_seed + 1000 * r + cid),
                        cfg=round_cfg,
                        prox_mu=cfg.fedprox_mu if method_uses_prox else 0.0,
                        c_server=server_c if method_uses_scaffold else None,
                        c_client=client_c[cid] if method_uses_scaffold else None,
                    )

                delta = (local_vec - client_base_vec).astype(np.float32)

                if method_uses_scaffold:
                    ci_old = client_c[cid]
                    ci_new = ci_old - server_c + (w_global - local_vec) / max(1, steps * round_cfg.lr)
                    scaffold_delta_c[cid] = ci_new - ci_old
                    client_c[cid] = ci_new

                # Per-client (non-colluding) attacks act on the client's own
                # delta and can be applied immediately. Collusion attacks (ALIE,
                # IPM) are crafted jointly after all honest deltas are known.
                if cid in attackers and not collusion_attack:
                    if attack_mode == "sign_flip":
                        delta = -float(cfg.sign_flip_factor) * delta
                    elif attack_mode == "scaled":
                        delta = delta * float(cfg.scaled_attack_factor)

                raw_deltas[cid] = delta

            # Craft collusion attacks from the honest updates: every colluding
            # attacker submits the same optimisation-crafted vector.
            if collusion_attack:
                honest_ids = [c for c in raw_deltas if c not in attackers]
                benign = [raw_deltas[c] for c in honest_ids] or [raw_deltas[c] for c in raw_deltas]
                if attack_mode == "fang_trmean":
                    # Fang et al. (USENIX Security 2020), full-knowledge attack on
                    # trimmed mean: each attacker draws its own values just outside
                    # the benign range, opposite to the benign update direction.
                    present = [c for c in attackers if c in raw_deltas]
                    fang_vectors = ra.fang_trimmed_mean_attack(
                        benign,
                        len(present),
                        np.random.default_rng(run_seed + 31337 * r),
                        b=cfg.fang_b,
                    )
                    for cid, vec in zip(present, fang_vectors):
                        raw_deltas[cid] = vec
                else:
                    if attack_mode == "alie":
                        crafted = alie_attack(benign, z=ALIE_Z)
                    else:  # ipm
                        crafted = ipm_attack(benign, epsilon=IPM_EPSILON)
                    for cid in attackers:
                        if cid in raw_deltas:
                            raw_deltas[cid] = crafted.astype(np.float32)

            # FLTrust clean server update: the server trains on a small held-out
            # root sample drawn deterministically from the pooled data.
            fltrust_server_delta: Optional[np.ndarray] = None
            if method_uses_fltrust:
                root_rng = np.random.default_rng(run_seed + 7919 * r)
                root_n = min(FLTRUST_ROOT_SIZE, X_train.shape[0])
                root_idx = root_rng.choice(X_train.shape[0], size=root_n, replace=False)
                root_vec, _ = train_local_torch(
                    base_model=base_model,
                    global_vec=w_global,
                    X=X_train[root_idx],
                    y=y_train[root_idx],
                    rng=np.random.default_rng(run_seed + 104729 * r),
                    cfg=round_cfg,
                    prox_mu=0.0,
                    c_server=None,
                    c_client=None,
                )
                fltrust_server_delta = (root_vec - w_global).astype(np.float32)

            for cid in participants:
                if cid not in raw_deltas:
                    continue
                client_sample_count = int(local_sizes[cid])
                delta = raw_deltas[cid]
                client_base_vec = client_base_by_id[cid]

                if method_uses_compression:
                    delta_state = vector_to_layer_groups(base_model, delta)
                    dense_state, new_residual, compressed_layers, compression_metrics = compress_state_dict(
                        delta_state,
                        residuals=client_residuals[cid],
                        rho=cfg.rho,
                        bits=cfg.bits,
                        use_error_feedback=method_uses_ef,
                        clip_kappa=cfg.clip_kappa,
                        clip_quantile=cfg.clip_quantile,
                        clip_mode=cfg.clip_mode,
                        static_clip_threshold=cfg.static_clip_threshold,
                        quantization_scope=cfg.quantization_scope,
                    )
                    dense_delta = layer_groups_to_vector(base_model, dense_state)
                    client_residuals[cid] = new_residual
                    delta_for_agg = dense_delta
                    raw_b = int(compression_metrics["raw_bytes"])
                    compressed_b = int(compression_metrics["compressed_payload_bytes"])
                    raw_bytes_total += raw_b
                    compressed_bytes_total += compressed_b
                    for layer_name, layer in compressed_layers.items():
                        original_layer = delta_state[layer_name].reshape(-1)
                        dense_layer = dense_state[layer_name].reshape(-1)
                        denom = float(np.linalg.norm(original_layer)) + 1e-12
                        rel_err = float(np.linalg.norm(original_layer - dense_layer) / denom)
                        size_audit_rows.append(
                            {
                                "run_id": str(row["run_id"]),
                                "dataset": str(row["dataset"]),
                                "alpha": str(row["alpha"]),
                                "seed": int(row["seed"]),
                                "method": method,
                                "round": r,
                                "client_id": cid,
                                "layer_name": layer_name,
                                "total_params": layer.total_params,
                                "selected_params": layer.selected_params,
                                "raw_bytes": layer.raw_bytes,
                                "compressed_payload_bytes": layer.payload_bytes,
                                "compression_ratio": float(layer.raw_bytes / max(1, layer.payload_bytes)),
                                "relative_l2_error": rel_err,
                                "clip_threshold": layer.clip_threshold,
                                "quantization_scope": layer.quantization_scope,
                            }
                        )
                    if cfg.use_aas_encoder:
                        encoded = encode_update_jsonld(
                            compressed_layers,
                            round_num=r,
                            dataset_size=client_sample_count,
                            loss_value=0.0,
                            gateway_id=f"gateway_{cid:02d}",
                            extra_metadata={
                                "run_id": str(row["run_id"]),
                                "method": method,
                                "aggregation_rule": rule,
                                "dataset": str(row["dataset"]),
                                "alpha": str(row["alpha"]),
                                "seed": int(row["seed"]),
                                "secure_aggregation_backend": SECURE_AGGREGATION_BACKEND,
                                "support_disclosure": SUPPORT_DISCLOSURE,
                                "support_confidentiality": SUPPORT_CONFIDENTIALITY,
                                "public_trim_membership": PUBLIC_TRIM_MEMBERSHIP,
                            },
	                        )
                        if cfg.emit_aas_dir is not None:
                            write_encoded_update(
                                cfg.emit_aas_dir / str(row["run_id"]) / f"round_{r:03d}" / f"client_{cid:02d}.json",
                                encoded,
                            )
                        # The JSON-LD file is an audit artifact. Communication
                        # accounting follows the selected transport profile:
                        # binary = layer blobs + metadata document (Blob values
                        # removed); json = full document with Base64 blobs.
                        transmitted = int(
                            encoded.transport_bytes_json if cfg.transport_profile == "json" else encoded.transport_bytes_binary
                        )
                        metadata_b = int(encoded.metadata_bytes)
                        payload_blobs.append(encoded.json_bytes)
                    else:
                        metadata_b = cfg.aas_metadata_bytes
                        transmitted = compressed_b + metadata_b
                        payload_blobs.append(
                            np.asarray([compressed_b, metadata_b, cid, r], dtype=np.int64).tobytes()
                        )
                    metadata_bytes_total += metadata_b
                    transmitted_bytes_total += transmitted
                else:
                    delta_for_agg = delta
                    raw_b = int(delta.size * 4)
                    raw_bytes_total += raw_b
                    transmitted_bytes_total += raw_b
                    payload_blobs.append(np.asarray([raw_b, cid, r], dtype=np.int64).tobytes())

                local_updates[cid] = delta_for_agg
                if method == "DAG-FL":
                    dag_local_state_by_client[cid] = (client_base_vec + delta_for_agg).astype(np.float32)

            if not local_updates:
                continue

            used = sorted(local_updates.keys())
            updates = [local_updates[c] for c in used]
            weights = [float(local_sizes[c]) for c in used]

            if method == "DAG-FL":
                consumed_tips: set[str] = set()
                new_tips: List[str] = []
                for cid in used:
                    parent_ids = dag_parent_ids_by_client.get(cid, [])
                    if not parent_ids:
                        parent_ids = dag_tip_ids[-1:] if dag_tip_ids else ["genesis"]
                    parent_weight = float(sum(dag_nodes[parent].cumulative_weight for parent in parent_ids))
                    parent_depth = int(max(dag_nodes[parent].depth for parent in parent_ids))
                    node_id = f"r{r:03d}_c{cid:02d}_{len(dag_nodes):04d}"
                    dag_nodes[node_id] = DAGNode(
                        node_id=node_id,
                        state=dag_local_state_by_client[cid],
                        cumulative_weight=parent_weight + float(local_sizes[cid]),
                        depth=parent_depth + 1,
                    )
                    for parent in parent_ids:
                        dag_nodes[parent].children += 1
                        consumed_tips.add(parent)
                    new_tips.append(node_id)
                dag_tip_ids = [tip for tip in dag_tip_ids if tip not in consumed_tips] + new_tips
                w_global = dag_reference_state(dag_nodes, dag_tip_ids)
            elif method_uses_fedcompass:
                agg_delta = fedcompass_aggregate(local_updates, local_sizes, run_seed=run_seed)
            elif method_uses_geomedian:
                agg_delta = geometric_median(updates)
            elif method_uses_fltrust:
                server_delta = fltrust_server_delta if fltrust_server_delta is not None else weighted_average(updates, weights)
                agg_delta = fltrust_aggregate(updates, server_delta)
            elif method_uses_trimmed:
                trim_result = ra.trimmed_mean_with_mask(updates, beta)
                agg_delta = trim_result.aggregate
            elif method_uses_median:
                agg_delta = coordinate_median(updates)
            elif method_uses_multikrum:
                agg_delta = multi_krum(updates, f=attack_clients)
            elif method_uses_bulyan:
                agg_delta = bulyan(updates, f=attack_clients)
            else:
                agg_delta = weighted_average(updates, weights)

            if method_uses_trimmed:
                sparse_records = method_uses_compression
                round_trim_rates = [
                    ra.trim_rate(trim_result.trimmed[i], updates[i], sparse_records) for i in range(len(used))
                ]
                theta_q = ra.quarantine_threshold(cfg.quarantine_threshold, beta, len(used), round_trim_rates)
                theta_q_last = theta_q
                if cfg.quarantine_action == "exclude":
                    keep_idx = [
                        i for i in range(len(used)) if not ra.quarantine_verdict(round_trim_rates[i], theta_q)
                    ]
                    if len(keep_idx) < len(used) and len(keep_idx) > 2 * beta:
                        second = ra.trimmed_mean_with_mask([updates[i] for i in keep_idx], beta)
                        agg_delta = second.aggregate
                        # Excluded records are treated as fully trimmed; retained records
                        # take their membership from the second pass.
                        trimmed_all = np.ones_like(trim_result.trimmed)
                        for pos, i in enumerate(keep_idx):
                            trimmed_all[i] = second.trimmed[pos]
                        trim_result = ra.TrimmedMeanResult(second.aggregate, trimmed_all, beta)

            if method != "DAG-FL":
                w_global = w_global + agg_delta.astype(np.float32)

            if cfg.server_ema_decay > 0.0 and r >= cfg.server_ema_start:
                if server_ema_state is None:
                    server_ema_state = w_global.copy()
                else:
                    decay = np.float32(cfg.server_ema_decay)
                    server_ema_state = (decay * server_ema_state + (np.float32(1.0) - decay) * w_global).astype(np.float32)

            if method_uses_trimmed:
                if stats_coords is None:
                    n_track = int(min(max(0, cfg.trim_stats_coords), agg_delta.size))
                    stats_coords = np.sort(stats_rng.choice(agg_delta.size, size=n_track, replace=False))
                flush_now = use_residual_ema and cfg.flush_rounds > 0 and r % cfg.flush_rounds == 0
                for i, cid in enumerate(used):
                    submitted = updates[i]
                    trimmed_row = trim_result.trimmed[i]
                    is_attacker = cid in attackers
                    rate = round_trim_rates[i]
                    flagged = ra.quarantine_verdict(rate, theta_q)
                    key = "attacker" if is_attacker else "honest"
                    quarantine_counts[f"{key}_records"] += 1
                    quarantine_counts[f"{key}_flags"] += int(flagged)
                    mask = ra.ack_mask(trimmed_row, submitted, sparse_records)
                    mask_bytes = ra.mask_rle_bytes(mask, ra.support_mask(submitted) if sparse_records else None)
                    if use_trim_mask:
                        trim_mask_bytes_total += mask_bytes
                    if not is_attacker and method_uses_ef:
                        if use_trim_mask:
                            res_vec = layer_groups_to_vector(base_model, client_residuals[cid])
                            res_vec = ra.restore_trimmed_mass(res_vec, submitted, agg_delta, mask)
                            client_residuals[cid] = vector_to_layer_groups(base_model, res_vec)
                        if use_residual_ema:
                            # The per-gateway trim rate is returned with the aggregation
                            # response, so the gateway computes lambda_k^r locally.
                            lam = ra.adaptive_ema_lambda(rate, cfg.lambda_min, cfg.lambda_max)
                            if flush_now:
                                lam = 0.0
                            client_residuals[cid] = {
                                name: (arr * np.float32(lam)).astype(np.float32)
                                for name, arr in client_residuals[cid].items()
                            }
                        if stats_coords is not None and stats_coords.size > 0:
                            trim_indicator_history.setdefault(cid, []).append(
                                trimmed_row[stats_coords].astype(np.int8)
                            )
                    last_trim_rate[cid] = rate
                    trim_log_rows.append(
                        {
                            "round": r,
                            "client_id": cid,
                            "is_attacker": int(is_attacker),
                            "support_size": int(ra.support_mask(submitted).sum()) if sparse_records else int(submitted.size),
                            "trim_rate": rate,
                            "quarantine_threshold": theta_q,
                            "quarantined": int(flagged),
                            "mask_ones": int(mask.sum()),
                            "mask_rle_bytes": mask_bytes,
                        }
                    )

            if method_uses_scaffold and scaffold_delta_c:
                dc_vectors = [scaffold_delta_c[cid] for cid in scaffold_delta_c.keys()]
                dc_weights = [float(local_sizes[cid]) for cid in scaffold_delta_c.keys()]
                server_c = server_c + weighted_average(dc_vectors, dc_weights)

            if family == "systems_blockchain":
                blockchain_overhead_total += simulate_blockchain_overhead(payload_blobs, cfg.blockchain_hash_rounds)

            if cfg.track_round_metrics:
                y_hat_round = predict_torch(w_global, n_features, X_test, cfg)
                validation_rmse = ""
                if X_val is not None and y_val is not None:
                    validation_rmse = rmse(y_val, predict_torch(w_global, n_features, X_val, cfg))
                round_rows.append(
                    {
                        "round": r,
                        "learning_rate": round_cfg.lr,
                        "rmse": rmse(y_test, y_hat_round),
                        "score": score_metric(y_test, y_hat_round),
                        "validation_rmse": validation_rmse,
                        "round_seconds": time.perf_counter() - round_start,
                        "raw_bytes_cumulative": raw_bytes_total,
                        "compressed_payload_bytes_cumulative": compressed_bytes_total,
                        "metadata_bytes_cumulative": metadata_bytes_total,
                        "transmitted_bytes_cumulative": transmitted_bytes_total,
                        "dag_depth": max((node.depth for node in dag_nodes.values()), default="") if method == "DAG-FL" else "",
                        "dag_tip_count": len(dag_tip_ids) if method == "DAG-FL" else "",
                    }
                )

            if X_val is not None and y_val is not None:
                current_validation_rmse = rmse(y_val, predict_torch(w_global, n_features, X_val, cfg))
                if current_validation_rmse < best_validation_rmse - cfg.early_stopping_min_delta:
                    best_validation_rmse = current_validation_rmse
                    best_validation_round = r
                    best_validation_state = w_global.copy()
                    validation_bad_rounds = 0
                else:
                    validation_bad_rounds += 1

            if cfg.checkpoint_every > 0 and (r % cfg.checkpoint_every == 0 or r == cfg.rounds):
                save_checkpoint(
                    cfg.checkpoint_dir / str(row["run_id"]) / f"checkpoint_round_{r:03d}.pt",
                    {
                        "run_id": str(row["run_id"]),
                        "round": r,
                        "w_global": w_global,
                        "client_residuals": client_residuals,
                        "client_c": client_c,
                        "server_c": server_c,
                        "raw_bytes_total": raw_bytes_total,
                        "compressed_bytes_total": compressed_bytes_total,
                        "metadata_bytes_total": metadata_bytes_total,
                        "transmitted_bytes_total": transmitted_bytes_total,
                        "blockchain_overhead_total": blockchain_overhead_total,
                        "round_rows": round_rows,
                        "size_audit_rows": size_audit_rows,
                        "rng_state": rng.bit_generator.state,
                        "dag_nodes": dag_nodes_to_checkpoint(dag_nodes),
                        "dag_tip_ids": dag_tip_ids,
                        "last_trim_rate": last_trim_rate,
                        "quarantine_counts": quarantine_counts,
                        "trim_mask_bytes_total": trim_mask_bytes_total,
                        "trim_log_rows": trim_log_rows,
                        "best_validation_rmse": best_validation_rmse,
                        "best_validation_round": best_validation_round,
                        "best_validation_state": best_validation_state,
                        "validation_bad_rounds": validation_bad_rounds,
                        "server_ema_state": server_ema_state,
                        "config_hash": config_hash,
                        "git_commit": git_commit,
                    },
                )

            if cfg.early_stopping_patience > 0 and validation_bad_rounds >= cfg.early_stopping_patience:
                break

            if cfg.stop_after_round > 0 and r >= cfg.stop_after_round:
                raise CheckpointStop(f"Stopped after round {r} for checkpoint/resume validation")

        train_seconds = time.perf_counter() - start_train

    if cfg.restore_best_validation and best_validation_state is not None:
        w_global = best_validation_state
    elif cfg.server_ema_decay > 0.0 and server_ema_state is not None:
        w_global = server_ema_state

    y_hat = final_predictions if final_predictions is not None else predict_torch(w_global, n_features, X_test, cfg)
    final_rmse = rmse(y_test, y_hat)
    final_score = score_metric(y_test, y_hat)

    compression_ratio = float(raw_bytes_total / transmitted_bytes_total) if transmitted_bytes_total > 0 else 1.0
    metadata_overhead_pct = (
        float(100.0 * metadata_bytes_total / max(1, compressed_bytes_total)) if compressed_bytes_total > 0 else 0.0
    )

    trim_tau_mix = float("nan")
    if trim_indicator_history:
        taus = [
            ra.mean_integrated_autocorrelation(np.stack(hist, axis=0))
            for hist in trim_indicator_history.values()
            if len(hist) >= 3
        ]
        taus = [t for t in taus if np.isfinite(t)]
        if taus:
            trim_tau_mix = float(np.mean(taus))
    if cfg.trim_log_dir is not None and trim_log_rows:
        cfg.trim_log_dir.mkdir(parents=True, exist_ok=True)
        with (cfg.trim_log_dir / f"{row['run_id']}.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(trim_log_rows[0].keys()))
            writer.writeheader()
            writer.writerows(trim_log_rows)

    def _rate(flags: int, records: int) -> float:
        return float(flags) / records if records > 0 else float("nan")

    if cfg.track_round_metrics and round_rows:
        round_log_dir.mkdir(parents=True, exist_ok=True)
        round_path = round_log_dir / f"{row['run_id']}.csv"
        with round_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "round",
                    "learning_rate",
                    "rmse",
                    "score",
                    "validation_rmse",
                    "round_seconds",
                    "raw_bytes_cumulative",
                    "compressed_payload_bytes_cumulative",
                    "metadata_bytes_cumulative",
                    "transmitted_bytes_cumulative",
                    "dag_depth",
                    "dag_tip_count",
                ],
            )
            writer.writeheader()
            writer.writerows(round_rows)
    else:
        round_path = None

    write_size_audit_rows(size_audit_rows, cfg.size_audit_path)

    return {
        "run_id": row["run_id"],
        "experiment_family": family,
        "dataset": row["dataset"],
        "alpha": row["alpha"],
        "seed": int(row["seed"]),
        "method": method,
        "attack_mode": attack_mode,
        "attack_clients": attack_clients,
        "beta": beta,
        "aggregation_rule": rule,
        "secure_aggregation_backend": SECURE_AGGREGATION_BACKEND,
        "support_disclosure": SUPPORT_DISCLOSURE,
        "support_confidentiality": SUPPORT_CONFIDENTIALITY,
        "public_trim_membership": PUBLIC_TRIM_MEMBERSHIP,
        "rounds": cfg.rounds,
        "local_epochs": cfg.local_epochs,
        "central_epochs": cfg.central_epochs,
        "learning_rate": cfg.lr,
        "lr_schedule": cfg.lr_schedule,
        "lr_step_round": cfg.lr_step_round,
        "lr_step_gamma": cfg.lr_step_gamma,
        "optimizer": cfg.optimizer,
        "sgd_momentum": cfg.sgd_momentum,
        "weight_decay": cfg.weight_decay,
        "server_ema_decay": cfg.server_ema_decay,
        "server_ema_start": cfg.server_ema_start,
        "attacker_selection": cfg.attacker_selection,
        "sign_flip_factor": cfg.sign_flip_factor,
        "scaled_attack_factor": cfg.scaled_attack_factor,
        "validation_last_window": int(cfg.validation_last_window),
        "validation_engine_fraction": cfg.validation_engine_fraction,
        "early_stopping_patience": cfg.early_stopping_patience,
        "best_validation_round": best_validation_round,
        "best_validation_rmse": best_validation_rmse if np.isfinite(best_validation_rmse) else "",
        "rmse": final_rmse,
        "score": final_score,
        "train_seconds": train_seconds,
        "raw_bytes": int(raw_bytes_total),
        "compressed_payload_bytes": int(compressed_bytes_total),
        "metadata_bytes": int(metadata_bytes_total),
        "transmitted_bytes": int(transmitted_bytes_total),
        "compression_ratio": compression_ratio,
        "metadata_overhead_pct": metadata_overhead_pct,
        "blockchain_overhead_sec": float(blockchain_overhead_total),
        "trim_mask_enabled": int(use_trim_mask),
        "residual_ema_enabled": int(use_residual_ema),
        "clip_kappa": cfg.clip_kappa,
        "clip_mode": cfg.clip_mode,
        "static_clip_threshold": cfg.static_clip_threshold,
        "quantization_scope": cfg.quantization_scope,
        "quarantine_threshold": theta_q_last,
        "quarantine_honest_flag_rate": _rate(quarantine_counts["honest_flags"], quarantine_counts["honest_records"]),
        "quarantine_attacker_flag_rate": _rate(quarantine_counts["attacker_flags"], quarantine_counts["attacker_records"]),
        "trim_mask_bytes": int(trim_mask_bytes_total),
        "trim_tau_mix": trim_tau_mix,
        "round_log_path": str(round_path) if round_path else "",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit,
        "config_hash": config_hash,
        "status": "ok",
        "error": "",
    }


def main() -> int:
    args = parse_args()
    if args.torch_threads < 0 or args.torch_interop_threads < 0:
        raise ValueError("CPU thread counts must be non-negative")
    if args.torch_threads:
        torch.set_num_threads(args.torch_threads)
    if args.torch_interop_threads:
        torch.set_num_interop_threads(args.torch_interop_threads)
    print(
        f"[runtime] torch_threads={torch.get_num_threads()} "
        f"torch_interop_threads={torch.get_num_interop_threads()}",
        flush=True,
    )
    if args.validation_last_window and args.validation_engine_fraction > 0.0:
        raise ValueError("choose either --validation-last-window or --validation-engine-fraction, not both")
    if args.model_summary is not None:
        print_model_summary(args.model_summary)
        return 0
    # Validate the quarantine threshold specification early.
    ra.quarantine_threshold(args.quarantine_threshold, max(0, args.beta), max(1, args.num_clients))
    git_commit = resolve_git_commit(Path.cwd())
    config_hash = args.config_hash.strip() or make_config_hash(args)
    write_campaign_manifest(args, git_commit, config_hash)

    if args.device == "mps" and not torch.backends.mps.is_available():
        print("[warn] MPS requested but unavailable; falling back to CPU")
        args.device = "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        print("[warn] CUDA requested but unavailable; falling back to CPU")
        args.device = "cpu"

    if not args.run_matrix.exists():
        raise FileNotFoundError(f"Run matrix not found: {args.run_matrix}")

    cfg = TrainConfig(
        rounds=args.rounds,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        fedprox_mu=args.fedprox_mu,
        rho=args.rho,
        bits=args.bits,
        beta=args.beta,
        participation_rate=args.participation_rate,
        aas_metadata_bytes=args.aas_metadata_bytes,
        use_aas_encoder=args.use_aas_encoder,
        emit_aas_dir=args.emit_aas_dir,
        blockchain_hash_rounds=args.blockchain_hash_rounds,
        track_round_metrics=args.track_round_metrics,
        grad_clip=args.grad_clip,
        grad_accum_steps=max(1, args.grad_accum_steps),
        use_amp=bool(args.use_amp and args.device == "cuda"),
        max_prediction=args.max_prediction,
        max_client_samples=args.max_client_samples,
        checkpoint_every=max(0, args.checkpoint_every),
        checkpoint_dir=args.checkpoint_dir,
        resume_checkpoints=bool(args.resume),
        stop_after_round=max(0, args.stop_after_round),
        size_audit_path=args.size_audit_path,
        device=args.device,
        backbone=args.backbone,
        clip_kappa=args.clip_kappa,
        clip_quantile=args.clip_quantile,
        clip_mode=args.clip_mode,
        static_clip_threshold=args.static_clip_threshold,
        quantization_scope=args.quantization_scope,
        lambda_min=args.lambda_min,
        lambda_max=args.lambda_max,
        flush_rounds=max(0, args.checkpoint_flush_rounds),
        quarantine_threshold=str(args.quarantine_threshold),
        quarantine_action=args.quarantine_action,
        trim_log_dir=args.trim_log_dir,
        trim_stats_coords=max(0, args.trim_stats_coords),
        fang_b=args.fang_b,
        transport_profile=args.transport_profile,
        prediction_batch_size=max(1, args.prediction_batch_size),
        normalize_targets=bool(args.normalize_targets),
        lr_schedule=args.lr_schedule,
        min_lr_ratio=max(0.0, min(1.0, args.min_lr_ratio)),
        optimizer=args.optimizer,
        central_epochs=max(1, args.central_epochs),
        validation_last_window=bool(args.validation_last_window),
        early_stopping_patience=max(0, args.early_stopping_patience),
        early_stopping_min_delta=max(0.0, args.early_stopping_min_delta),
        restore_best_validation=bool(args.restore_best_validation),
        validation_engine_fraction=max(0.0, min(0.9, args.validation_engine_fraction)),
        sgd_momentum=max(0.0, min(0.999, args.sgd_momentum)),
        weight_decay=max(0.0, args.weight_decay),
        lr_step_round=max(1, args.lr_step_round),
        lr_step_gamma=max(0.0, min(1.0, args.lr_step_gamma)),
        server_ema_decay=max(0.0, min(0.999999, args.server_ema_decay)),
        server_ema_start=max(1, args.server_ema_start),
        attacker_selection=args.attacker_selection,
        sign_flip_factor=max(0.0, args.sign_flip_factor),
        scaled_attack_factor=args.scaled_attack_factor,
    )

    matrix = pd.read_csv(args.run_matrix, keep_default_na=False)
    matrix = filter_run_matrix(matrix, args)

    if len(matrix) == 0:
        print("[warn] No runs selected after filtering.")
        return 0

    existing_ids = load_existing_run_ids(args.output) if args.resume else set()
    drop_sensors = prep.parse_int_list(args.drop_sensors)

    dataset_cache: Dict[str, Dict[str, np.ndarray]] = {}
    partition_cache: Dict[Tuple[str, str, int], Dict[int, np.ndarray]] = {}

    rows_out: List[Dict[str, object]] = []
    append_output = bool(args.resume)
    if not args.resume and args.size_audit_path is not None and args.size_audit_path.exists():
        args.size_audit_path.unlink()

    for i, row in matrix.iterrows():
        run_id = str(row["run_id"])
        if run_id in existing_ids:
            continue

        dataset = str(row["dataset"])
        alpha = str(row["alpha"])
        seed = parse_int_safe(row.get("seed", 0), 0)

        if dataset not in dataset_cache:
            dataset_cache[dataset] = load_dataset_bundle(
                data_dir=args.data_dir,
                subset=dataset,
                window_size=args.window_size,
                max_rul=args.max_rul,
                drop_sensors=drop_sensors,
                pad_short_sequences=args.pad_short_sequences,
                multi_regime=bool(args.multi_regime or dataset in {"FD002", "FD004"}),
                ncmapss_file=args.ncmapss_file,
                ncmapss_window_size=args.ncmapss_window_size,
            )

        data_bundle = dataset_cache[dataset]

        part_key = (dataset, alpha, seed)
        if part_key not in partition_cache:
            if dataset == NCMAPSS_DATASET:
                # N-CMAPSS DS02 uses a fixed one-development-engine-per-gateway
                # partition (K=6), independent of alpha/seed: the heterogeneity
                # is the natural per-engine covariate shift, not a Dirichlet split.
                partitions = ncmapss_engine_partition(data_bundle["unit_train"])
            else:
                # Centralized rows are heterogeneity-independent and use alpha
                # "NA" in the canonical matrix. A partition is still created
                # because the shared training function records client counts.
                alpha_value = 1.0 if str(row["method"]) == "Centralized" else parse_float_alpha(alpha)
                partitions = prep.dirichlet_engine_partition(
                    engine_ids=data_bundle["unit_train"].tolist(),
                    num_clients=args.num_clients,
                    alpha=alpha_value,
                    seed=seed,
                )
            partition_cache[part_key] = build_client_indices(data_bundle["unit_train"], partitions)

        client_indices = partition_cache[part_key]

        # N-CMAPSS DS02 fixes the gateway count at K=6 (one development engine per
        # gateway), independent of the --num-clients default used for C-MAPSS.
        run_num_clients = len(client_indices) if dataset == NCMAPSS_DATASET else args.num_clients

        print(
            f"[run {i+1}/{len(matrix)}] {run_id} {dataset} alpha={alpha} method={row['method']} seed={seed}",
            flush=True,
        )

        try:
            result = run_single_training(
                row=row,
                cfg=cfg,
                data_bundle=data_bundle,
                client_indices=client_indices,
                run_seed=seed,
                num_clients=run_num_clients,
                round_log_dir=args.round_log_dir,
                git_commit=git_commit,
                config_hash=config_hash,
            )
        except CheckpointStop as exc:
            print(f"[ok] {exc}", flush=True)
            break
        except Exception as exc:
            if args.fail_fast:
                raise
            result = {
                "run_id": run_id,
                "experiment_family": row["experiment_family"],
                "dataset": dataset,
                "alpha": alpha,
                "seed": seed,
                "method": row["method"],
                "attack_mode": row["attack_mode"],
                "attack_clients": parse_int_safe(row.get("attack_clients", 0), 0),
                "beta": parse_beta(row.get("beta", cfg.beta), cfg.beta),
                "aggregation_rule": aggregation_rule(str(row["method"])),
                "secure_aggregation_backend": SECURE_AGGREGATION_BACKEND,
                "support_disclosure": SUPPORT_DISCLOSURE,
                "support_confidentiality": SUPPORT_CONFIDENTIALITY,
                "public_trim_membership": PUBLIC_TRIM_MEMBERSHIP,
                "rounds": cfg.rounds,
                "local_epochs": cfg.local_epochs,
                "rmse": np.nan,
                "score": np.nan,
                "train_seconds": 0.0,
                "raw_bytes": 0,
                "compressed_payload_bytes": 0,
                "metadata_bytes": 0,
                "transmitted_bytes": 0,
                "compression_ratio": np.nan,
                "metadata_overhead_pct": np.nan,
                "blockchain_overhead_sec": 0.0,
                "round_log_path": "",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "git_commit": git_commit,
                "config_hash": config_hash,
                "status": "error",
                "error": str(exc),
            }

        rows_out.append(result)

        if len(rows_out) >= 10:
            write_results(rows_out, args.output, append=append_output)
            append_output = True
            rows_out = []

    if rows_out:
        write_results(rows_out, args.output, append=append_output)

    print(f"[ok] federated results written to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
