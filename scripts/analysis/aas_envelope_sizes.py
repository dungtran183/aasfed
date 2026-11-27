#!/usr/bin/env python3
"""Byte sizes of the FederatedModelExchange envelope for the 1D-CNN-LSTM layout.

Uses the exact parameter-group shapes of ``CNNLSTMRegressor`` (14 input
features, 89,097 parameters) and synthetic heavy-tailed update values, then runs
the release compressor and AAS encoder. Payload bytes depend on the update
values, so only the metadata-frame size and its per-layer scaling are
interpreted; payload figures are indicative.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aas_encoder import encode_update_jsonld  # noqa: E402
from layerwise_compression import compress_state_dict  # noqa: E402

# (group, [tensor sizes]) in the order of CNNLSTMRegressor.named_parameters()
CNN_LSTM_GROUPS = {
    "conv1": [32 * 14 * 3, 32, 32, 32],          # conv weight, conv bias, BN weight, BN bias
    "conv2": [64 * 32 * 3, 64, 64, 64],
    "lstm": [416 * 64, 416 * 104, 416, 416],     # weight_ih, weight_hh, bias_ih, bias_hh
    "fc": [100 * 104, 100, 1 * 100, 1],
}

EXTRA = {
    "run_id": "PRI_0042",
    "method": "AASFed",
    "aggregation_rule": "coordinate_trimmed_mean",
    "dataset": "FD001",
    "alpha": "1.0",
    "seed": 42,
    "secure_aggregation_backend": "none",
    "support_disclosure": "topk_sparse_indices_in_payload",
    "support_confidentiality": "not_provided_by_sparse_compression",
    "public_trim_membership": False,
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--output", type=Path, default=Path("artifacts/analysis/aas_envelope_sizes.json"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    update = {g: rng.laplace(0.0, 0.01, size=sum(sizes)).astype(np.float32) for g, sizes in CNN_LSTM_GROUPS.items()}
    d = sum(v.size for v in update.values())
    _, _, layers, metrics = compress_state_dict(update, rho=0.3, bits=8, use_error_feedback=True)
    enc = encode_update_jsonld(layers, round_num=57, dataset_size=2063, loss_value=0.0,
                               gateway_id="gateway_03", extra_metadata=EXTRA)
    retained = sum(layer.selected_params for layer in layers.values())
    # Per-layer scaling of the metadata document: re-encode with 1..4 layer groups.
    per_layer = []
    names = list(layers.keys())
    for n in range(1, len(names) + 1):
        sub = {k: layers[k] for k in names[:n]}
        e = encode_update_jsonld(sub, round_num=57, dataset_size=2063, loss_value=0.0,
                                 gateway_id="gateway_03", extra_metadata=EXTRA)
        per_layer.append({"layers": n, "metadata_document_bytes": e.metadata_bytes})
    out = {
        "parameters": d,
        "dense_bytes": 4 * d,
        "layer_groups": len(layers),
        "retained_coordinates": retained,
        "payload_bytes_indicative": enc.payload_bytes,
        "metadata_document_bytes": enc.metadata_bytes,
        "compact_metadata_frame_bytes": enc.compact_metadata_bytes,
        "full_json_document_bytes": len(enc.json_bytes),
        "binary_profile_bytes": enc.transport_bytes_binary,
        "json_profile_bytes": enc.transport_bytes_json,
        "trim_mask_bitmap_upper_bound_bytes": int(np.ceil(retained / 8)),
        "metadata_scaling": per_layer,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
