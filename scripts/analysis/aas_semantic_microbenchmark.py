#!/usr/bin/env python3
"""Measure semantic AAS envelope cost without retraining a model."""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aas_encoder import SEMANTIC_ID, encode_update_jsonld  # noqa: E402
from layerwise_compression import compress_state_dict, decompress_layer  # noqa: E402
from run_fl_cnn_lstm import build_model, flatten_state, vector_to_layer_groups  # noqa: E402


def timed(repeats: int, fn) -> dict[str, float]:
    samples = []
    for _ in range(repeats):
        start = time.perf_counter_ns()
        fn()
        samples.append((time.perf_counter_ns() - start) / 1e6)
    return {
        "median_ms": float(statistics.median(samples)),
        "p95_ms": float(np.quantile(samples, 0.95)),
        "mean_ms": float(statistics.mean(samples)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=500)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    rng = np.random.default_rng(42)
    model = build_model("cnnlstm", n_features=14, window=30)
    delta = rng.normal(0.0, 0.03, size=flatten_state(model).shape).astype(np.float32)
    groups = vector_to_layer_groups(model, delta)
    _, _, layers, metrics = compress_state_dict(groups, rho=0.3, bits=8, use_error_feedback=True)
    encoded = encode_update_jsonld(layers, 1, 1024, 0.125, "gateway_00")
    raw = encoded.json_bytes

    def parse_json():
        return json.loads(raw)

    def parse_and_validate():
        document = json.loads(raw)
        parameter_layers = document["submodelElements"]["ModelParameters"]["Layers"]
        digest = hashlib.sha256()
        for layer in parameter_layers:
            digest.update(base64.b64decode(layer["CompressedData"]["value"]))
        if digest.hexdigest() != encoded.parameter_hash:
            raise AssertionError("parameter hash mismatch")
        if document["semanticId"] != SEMANTIC_ID:
            raise AssertionError("semantic identifier mismatch")

    first_name = sorted(layers)[0]

    def partial_layer_retrieval():
        document = json.loads(raw)
        parameter_layers = document["submodelElements"]["ModelParameters"]["Layers"]
        selected = next(layer for layer in parameter_layers if layer["LayerName"] == first_name)
        decompress_layer({"compressed_payload_b64": selected["CompressedData"]["value"]})

    report = {
        "model": "1D-CNN-LSTM",
        "trainable_parameters": int(flatten_state(model).size),
        "layer_groups": sorted(layers),
        "semantic_id": SEMANTIC_ID,
        "raw_parameter_bytes": int(metrics["raw_bytes"]),
        "compressed_payload_bytes": encoded.payload_bytes,
        "metadata_bytes": encoded.metadata_bytes,
        "compact_metadata_bytes": encoded.compact_metadata_bytes,
        "binary_transport_bytes": encoded.transport_bytes_binary,
        "json_base64_transport_bytes": encoded.transport_bytes_json,
        "parse_json": timed(args.repeats, parse_json),
        "parse_and_validate_all_layers": timed(args.repeats, parse_and_validate),
        "partial_layer": first_name,
        "partial_layer_retrieval_and_decode": timed(args.repeats, partial_layer_retrieval),
        "compatibility_test": "scripts/selftest_aas_basyx_roundtrip.py",
        "repeats": args.repeats,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
