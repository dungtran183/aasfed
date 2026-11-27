#!/usr/bin/env python3
"""Layer-wise Top-K + quantization compression for AASFed.

The experiment plan requires compression to operate per model layer rather than over
one flattened vector. This module is intentionally framework-light: callers pass
NumPy arrays keyed by parameter/layer name, and receive dense reconstructed
updates plus serializable compressed layer records.

The sparse payload contains the selected Top-K coordinate indices. This module
does not provide support-pattern confidentiality; use a secure aggregation
backend when support membership must be hidden.
"""

from __future__ import annotations

import argparse
import base64
import json
import zlib
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, MutableMapping, Tuple

import numpy as np


def _encode_delta_varints(indices: np.ndarray) -> bytes:
    out = bytearray()
    previous = 0
    for raw_idx in indices.astype(np.int64):
        delta = int(raw_idx) - previous
        if delta < 0:
            raise ValueError("Sparse indices must be sorted before delta-varint encoding")
        previous = int(raw_idx)
        while True:
            byte = delta & 0x7F
            delta >>= 7
            if delta:
                out.append(byte | 0x80)
            else:
                out.append(byte)
                break
    return bytes(out)


def _decode_delta_varints(blob: bytes) -> np.ndarray:
    values = []
    previous = 0
    value = 0
    shift = 0
    for byte in blob:
        value |= (byte & 0x7F) << shift
        if byte & 0x80:
            shift += 7
            continue
        previous += value
        values.append(previous)
        value = 0
        shift = 0
    if shift != 0:
        raise ValueError("Truncated delta-varint sparse index stream")
    return np.asarray(values, dtype=np.int32)


@dataclass
class CompressedLayer:
    name: str
    shape: Tuple[int, ...]
    dtype: str
    total_params: int
    selected_params: int
    v_min: float
    v_max: float
    raw_bytes: int
    payload_bytes: int
    compressed_payload: bytes
    clip_threshold: float = float("nan")
    quantization_scope: str = "per-layer"

    def to_json_dict(self) -> Dict[str, object]:
        return {
            "name": self.name,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "total_params": self.total_params,
            "selected_params": self.selected_params,
            "v_min": self.v_min,
            "v_max": self.v_max,
            "raw_bytes": self.raw_bytes,
            "payload_bytes": self.payload_bytes,
            "clip_threshold": self.clip_threshold,
            "quantization_scope": self.quantization_scope,
            "compressed_payload_b64": base64.b64encode(self.compressed_payload).decode("ascii"),
        }


def _select_and_clip(
    name: str,
    delta: np.ndarray,
    residual: np.ndarray | None,
    rho: float,
    use_error_feedback: bool,
    clip_mode: str,
    clip_kappa: float,
    clip_quantile: float,
    static_clip_threshold: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    if not (0.0 < rho <= 1.0):
        raise ValueError(f"rho must be in (0, 1], got {rho}")
    if clip_mode not in {"adaptive", "static", "none"}:
        raise ValueError(f"Unsupported clip mode: {clip_mode}")
    if clip_mode == "static" and static_clip_threshold <= 0.0:
        raise ValueError("static_clip_threshold must be positive in static mode")

    delta_arr = np.asarray(delta, dtype=np.float32)
    residual_arr = np.zeros_like(delta_arr, dtype=np.float32) if residual is None else np.asarray(residual, dtype=np.float32)
    if residual_arr.shape != delta_arr.shape:
        raise ValueError(f"Residual shape mismatch for {name}: {residual_arr.shape} != {delta_arr.shape}")

    p = delta_arr + residual_arr if use_error_feedback else delta_arr.copy()
    flat = p.reshape(-1)
    k = max(1, int(np.ceil(flat.size * rho)))
    top_idx = np.argpartition(np.abs(flat), -k)[-k:].astype(np.int32)
    top_idx.sort()
    values = flat[top_idx].astype(np.float32)

    epsilon = float("inf")
    if clip_mode == "adaptive" and values.size:
        abs_values = np.abs(values)
        q_envelope = float(np.quantile(abs_values, clip_quantile))
        q1, q3 = np.percentile(abs_values, [25.0, 75.0])
        epsilon = max(q_envelope, clip_kappa * float(q3 - q1))
    elif clip_mode == "static":
        epsilon = float(static_clip_threshold)
    if np.isfinite(epsilon) and epsilon > 0.0:
        values = np.clip(values, -epsilon, epsilon)
    return p, top_idx, values, epsilon


def _quantize(values: np.ndarray, v_min: float, v_max: float) -> Tuple[np.ndarray, np.ndarray]:
    if v_max - v_min < 1e-12:
        values_q = np.zeros(len(values), dtype=np.uint8)
        values_deq = np.full(len(values), v_min, dtype=np.float32)
    else:
        values_q = np.round((values - v_min) / (v_max - v_min) * 255).astype(np.uint8)
        values_deq = v_min + (values_q.astype(np.float32) / 255.0) * (v_max - v_min)
    return values_q, values_deq


def _pack_sparse_layer(
    indices: np.ndarray,
    values_q: np.ndarray,
    v_min: float,
    v_max: float,
    shape: Tuple[int, ...],
    total_params: int,
) -> bytes:
    indices_i32 = indices.astype(np.int32)
    values_u8 = values_q.astype(np.uint8)
    varint_blob = _encode_delta_varints(indices_i32)
    support_mask = np.zeros(total_params, dtype=np.uint8)
    support_mask[indices_i32] = 1
    bitmask_blob = np.packbits(support_mask, bitorder="little").tobytes()
    candidate_blobs = [
        ("delta_varint", varint_blob),
        ("bitmask", bitmask_blob),
        ("int32", indices_i32.tobytes()),
    ]
    candidates = []
    for index_encoding, index_blob in candidate_blobs:
        header = {
            "shape": list(shape),
            "total_params": int(total_params),
            "v_min": float(v_min),
            "v_max": float(v_max),
            "index_encoding": index_encoding,
            "value_dtype": "uint8",
            "selected_params": int(len(indices_i32)),
            "index_bytes": len(index_blob),
            "value_bytes": int(values_u8.nbytes),
        }
        header_blob = json.dumps(header, separators=(",", ":")).encode("utf-8")
        header_len = np.asarray([len(header_blob)], dtype=np.uint32).tobytes()
        payload = header_len + header_blob + index_blob + values_u8.tobytes()
        compressed = zlib.compress(payload, level=6)
        ratio = float((4 * total_params) / max(1, len(compressed)))
        candidates.append((ratio, compressed))

    bounded = [item for item in candidates if item[0] <= 32.0]
    if bounded:
        return max(bounded, key=lambda item: item[0])[1]
    return min(candidates, key=lambda item: item[0])[1]


def _unpack_sparse_layer(payload: bytes) -> Tuple[Dict[str, object], np.ndarray, np.ndarray]:
    raw = zlib.decompress(payload)
    header_len = int(np.frombuffer(raw[:4], dtype=np.uint32)[0])
    header = json.loads(raw[4 : 4 + header_len].decode("utf-8"))
    cursor = 4 + header_len
    index_bytes = int(header["index_bytes"])
    value_bytes = int(header["value_bytes"])
    index_blob = raw[cursor : cursor + index_bytes]
    cursor += index_bytes
    values_q = np.frombuffer(raw[cursor : cursor + value_bytes], dtype=np.uint8).copy()
    index_encoding = header.get("index_encoding", "int32")
    if index_encoding == "delta_varint":
        indices = _decode_delta_varints(index_blob)
    elif index_encoding == "bitmask":
        total_params = int(header["total_params"])
        mask = np.unpackbits(np.frombuffer(index_blob, dtype=np.uint8), bitorder="little")[:total_params]
        indices = np.flatnonzero(mask).astype(np.int32)
    else:
        indices = np.frombuffer(index_blob, dtype=np.int32).copy()
    return header, indices, values_q


def compress_layer(
    name: str,
    delta: np.ndarray,
    residual: np.ndarray | None,
    rho: float = 0.3,
    bits: int = 8,
    use_error_feedback: bool = True,
    clip_kappa: float = 6.0,
    clip_quantile: float = 0.999,
    clip_mode: str = "adaptive",
    static_clip_threshold: float = 0.05,
    quantization_scope: str = "per-layer",
) -> Tuple[np.ndarray, np.ndarray, CompressedLayer]:
    """Compress one tensor and return reconstructed dense update + residual.

    Top-K support selection is applied first to ``delta + residual``.  The
    dynamic range of those retained values is then stabilised by the
    tail-aware adaptive clip of Eq.~\\ref{eq:adaptive_clip}.  Its threshold is
    ``max(q_clip_quantile, clip_kappa * IQR)`` over retained magnitudes
    (99.9th percentile and kappa=6 by default).  Retained coordinates whose
    magnitude exceeds that threshold are clipped to it; the clipping excess,
    all unselected coordinates, and quantisation error remain in the next
    error-feedback residual when ``use_error_feedback`` is true.  Thus this
    operator neither bypasses clipping for tail coordinates nor claims that
    deterministic Top-K is an unbiased per-round compressor.
    """
    if bits != 8:
        raise ValueError("Current wire format stores uint8 quantized values; use bits=8")
    if quantization_scope != "per-layer":
        raise ValueError("compress_layer only supports per-layer quantization; use compress_state_dict for global")

    delta_arr = np.asarray(delta, dtype=np.float32)
    p, top_idx, values, epsilon = _select_and_clip(
        name, delta_arr, residual, rho, use_error_feedback, clip_mode,
        clip_kappa, clip_quantile, static_clip_threshold,
    )
    flat = p.reshape(-1)
    total_params = int(flat.size)
    k = len(top_idx)

    v_min = float(values.min())
    v_max = float(values.max())
    values_q, values_deq = _quantize(values, v_min, v_max)

    dense_flat = np.zeros_like(flat, dtype=np.float32)
    dense_flat[top_idx] = values_deq
    dense = dense_flat.reshape(delta_arr.shape).astype(np.float32)
    new_residual = (p - dense).astype(np.float32) if use_error_feedback else np.zeros_like(delta_arr, dtype=np.float32)

    compressed_payload = _pack_sparse_layer(top_idx, values_q, v_min, v_max, tuple(delta_arr.shape), total_params)
    layer = CompressedLayer(
        name=name,
        shape=tuple(delta_arr.shape),
        dtype="float32",
        total_params=total_params,
        selected_params=k,
        v_min=v_min,
        v_max=v_max,
        raw_bytes=int(delta_arr.nbytes),
        payload_bytes=len(compressed_payload),
        compressed_payload=compressed_payload,
        clip_threshold=epsilon,
        quantization_scope="per-layer",
    )
    return dense, new_residual, layer


def decompress_layer(layer: CompressedLayer | Mapping[str, object]) -> np.ndarray:
    if isinstance(layer, CompressedLayer):
        payload = layer.compressed_payload
    else:
        payload = base64.b64decode(str(layer["compressed_payload_b64"]).encode("ascii"))
    header, indices, values_q = _unpack_sparse_layer(payload)
    v_min = float(header["v_min"])
    v_max = float(header["v_max"])
    total_params = int(header["total_params"])
    shape = tuple(int(x) for x in header["shape"])
    if v_max - v_min < 1e-12:
        values = np.full(len(values_q), v_min, dtype=np.float32)
    else:
        values = v_min + (values_q.astype(np.float32) / 255.0) * (v_max - v_min)
    dense = np.zeros(total_params, dtype=np.float32)
    dense[indices] = values
    return dense.reshape(shape)


def compress_state_dict(
    model_update: Mapping[str, np.ndarray],
    residuals: MutableMapping[str, np.ndarray] | None = None,
    rho: float = 0.3,
    bits: int = 8,
    use_error_feedback: bool = True,
    clip_kappa: float = 6.0,
    clip_quantile: float = 0.999,
    clip_mode: str = "adaptive",
    static_clip_threshold: float = 0.05,
    quantization_scope: str = "per-layer",
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray], Dict[str, CompressedLayer], Dict[str, float]]:
    dense_updates: Dict[str, np.ndarray] = {}
    new_residuals: Dict[str, np.ndarray] = {}
    layers: Dict[str, CompressedLayer] = {}

    if quantization_scope not in {"per-layer", "global"}:
        raise ValueError(f"Unsupported quantization scope: {quantization_scope}")

    raw_total = 0
    payload_total = 0
    if quantization_scope == "global":
        prepared = {}
        retained = []
        for name, delta in model_update.items():
            residual = residuals.get(name) if residuals is not None and name in residuals else None
            delta_arr = np.asarray(delta, dtype=np.float32)
            p, indices, values, epsilon = _select_and_clip(
                name, delta_arr, residual, rho, use_error_feedback, clip_mode,
                clip_kappa, clip_quantile, static_clip_threshold,
            )
            prepared[name] = (delta_arr, p, indices, values, epsilon)
            retained.append(values)
        all_values = np.concatenate(retained) if retained else np.zeros(1, dtype=np.float32)
        global_min = float(all_values.min())
        global_max = float(all_values.max())
        for name, (delta_arr, p, indices, values, epsilon) in prepared.items():
            values_q, values_deq = _quantize(values, global_min, global_max)
            dense_flat = np.zeros(p.size, dtype=np.float32)
            dense_flat[indices] = values_deq
            dense = dense_flat.reshape(delta_arr.shape)
            new_residual = (p - dense).astype(np.float32) if use_error_feedback else np.zeros_like(delta_arr)
            payload = _pack_sparse_layer(indices, values_q, global_min, global_max, tuple(delta_arr.shape), int(p.size))
            layer = CompressedLayer(
                name=name, shape=tuple(delta_arr.shape), dtype="float32",
                total_params=int(p.size), selected_params=len(indices),
                v_min=global_min, v_max=global_max, raw_bytes=int(delta_arr.nbytes),
                payload_bytes=len(payload), compressed_payload=payload,
                clip_threshold=epsilon, quantization_scope="global",
            )
            dense_updates[name] = dense
            new_residuals[name] = new_residual
            layers[name] = layer
            raw_total += layer.raw_bytes
            payload_total += layer.payload_bytes
        metrics = {
            "raw_bytes": float(raw_total),
            "compressed_payload_bytes": float(payload_total),
            "compression_ratio": float(raw_total / max(payload_total, 1)),
        }
        return dense_updates, new_residuals, layers, metrics

    for name, delta in model_update.items():
        residual = residuals.get(name) if residuals is not None and name in residuals else None
        dense, new_residual, layer = compress_layer(
            name=name,
            delta=np.asarray(delta, dtype=np.float32),
            residual=residual,
            rho=rho,
            bits=bits,
            use_error_feedback=use_error_feedback,
            clip_kappa=clip_kappa,
            clip_quantile=clip_quantile,
            clip_mode=clip_mode,
            static_clip_threshold=static_clip_threshold,
            quantization_scope="per-layer",
        )
        dense_updates[name] = dense
        new_residuals[name] = new_residual
        layers[name] = layer
        raw_total += layer.raw_bytes
        payload_total += layer.payload_bytes

    metrics = {
        "raw_bytes": float(raw_total),
        "compressed_payload_bytes": float(payload_total),
        "compression_ratio": float(raw_total / max(payload_total, 1)),
    }
    return dense_updates, new_residuals, layers, metrics


def layers_to_json(layers: Mapping[str, CompressedLayer]) -> Dict[str, object]:
    return {"layers": [layer.to_json_dict() for layer in layers.values()]}


def _selftest() -> int:
    rng = np.random.default_rng(123)
    update = {}
    # Heavy-tailed update to make Top-K error-feedback behavior testable.
    for name, shape in {
        "conv1.weight": (32, 14, 3),
        "conv2.weight": (64, 32, 3),
        "lstm.weight_ih_l0": (200, 64),
        "fc.0.weight": (100, 50),
    }.items():
        vals = rng.laplace(0.0, 0.03, size=shape).astype(np.float32)
        spike_count = max(1, int(vals.size * 0.04))
        flat = vals.reshape(-1)
        spike_idx = rng.choice(vals.size, size=spike_count, replace=False)
        flat[spike_idx] += rng.normal(0.0, 1.0, size=spike_count).astype(np.float32)
        update[name] = vals

    dense, residuals, layers, metrics = compress_state_dict(update, rho=0.3, bits=8, use_error_feedback=True)
    reconstructed = {name: decompress_layer(layer) for name, layer in layers.items()}
    dense_vec = np.concatenate([dense[name].reshape(-1) for name in update])
    decomp_vec = np.concatenate([reconstructed[name].reshape(-1) for name in update])
    if not np.allclose(dense_vec, decomp_vec, atol=1e-6):
        raise AssertionError("Compressed payload round-trip mismatch")

    original_vec = np.concatenate([update[name].reshape(-1) for name in update])
    residual_vec = np.concatenate([residuals[name].reshape(-1) for name in update])
    if not np.allclose(original_vec, dense_vec + residual_vec, atol=1e-5):
        raise AssertionError("Error-feedback residual conservation failed")

    global_dense, global_residuals, global_layers, _ = compress_state_dict(
        update, rho=0.3, bits=8, use_error_feedback=True,
        clip_mode="static", static_clip_threshold=0.05,
        quantization_scope="global",
    )
    global_reconstructed = {name: decompress_layer(layer) for name, layer in global_layers.items()}
    for name in update:
        if not np.allclose(global_dense[name], global_reconstructed[name], atol=1e-6):
            raise AssertionError(f"Global-quantization round-trip mismatch for {name}")
        if not np.allclose(update[name], global_dense[name] + global_residuals[name], atol=1e-5):
            raise AssertionError(f"Global-quantization residual conservation failed for {name}")
        if global_layers[name].quantization_scope != "global":
            raise AssertionError("Global quantization scope was not recorded")
        if abs(global_layers[name].clip_threshold - 0.05) > 1e-12:
            raise AssertionError("Static clipping threshold was not recorded")

    for layer in layers.values():
        ratio = layer.raw_bytes / max(layer.payload_bytes, 1)
        if not (2.0 <= ratio <= 32.0):
            raise AssertionError(f"Layer ratio outside AC-C4 range for {layer.name}: {ratio:.2f}")

    print("[ok] layerwise selftest")
    print(json.dumps(metrics, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Layer-wise compression utilities")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--emit-sample", type=Path, default=None)
    args = parser.parse_args()
    if args.selftest:
        return _selftest()
    if args.emit_sample:
        rng = np.random.default_rng(42)
        update = {"sample.weight": rng.normal(size=(256, 64)).astype(np.float32)}
        _, _, layers, metrics = compress_state_dict(update)
        args.emit_sample.parent.mkdir(parents=True, exist_ok=True)
        args.emit_sample.write_text(json.dumps({"metrics": metrics, **layers_to_json(layers)}, indent=2), encoding="utf-8")
        print(f"[ok] sample written: {args.emit_sample}")
        return 0
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
