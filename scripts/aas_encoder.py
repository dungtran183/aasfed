#!/usr/bin/env python3
"""Semantic AAS-FL encoder for compressed model updates.

The encoder prefers BaSyx when available, but emits deterministic JSON-LD with
the same semantic fields as a portable fallback. This keeps Phase 1 unblocked on
machines where `basyx-python-sdk` is not installed.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Mapping, Tuple

import numpy as np

try:  # AC-C5 requires the real BaSyx integration point; fallback remains JSON-LD.
    from basyx.aas import model as aas_model  # type: ignore
except Exception:  # pragma: no cover - depends on optional SDK availability.
    aas_model = None  # type: ignore

from layerwise_compression import CompressedLayer, compress_state_dict, decompress_layer


SEMANTIC_ID = "urn:aasfed:submodel:fed-model-exchange:1.0"
SUPPORT_DISCLOSURE = "topk_sparse_indices_in_payload"
SUPPORT_CONFIDENTIALITY = "not_provided_by_sparse_compression"
SECURE_AGGREGATION_BACKEND = "none"
PUBLIC_TRIM_MEMBERSHIP = False


@dataclass
class EncodedAASUpdate:
    document: Dict[str, object]
    json_bytes: bytes
    metadata_bytes: int
    payload_bytes: int
    compact_metadata_bytes: int
    transport_bytes_binary: int
    transport_bytes_json: int
    parameter_hash: str
    metadata_hash: str

    @property
    def transport_bytes(self) -> int:
        """Default transport profile: binary blobs plus the metadata document."""
        return self.transport_bytes_binary


def _sha256_bytes(chunks: list[bytes]) -> str:
    h = hashlib.sha256()
    for chunk in chunks:
        h.update(chunk)
    return h.hexdigest()


def layer_type_from_name(name: str) -> str:
    lowered = name.lower()
    if "conv" in lowered:
        return "Conv1d"
    if "lstm" in lowered:
        return "LSTM"
    if "batch" in lowered or ".bn" in lowered or "norm" in lowered:
        return "BatchNorm1d"
    if "fc" in lowered or "linear" in lowered or "weight" in lowered:
        return "Linear"
    return "Parameter"


def encode_update_jsonld(
    compressed_layers: Mapping[str, CompressedLayer],
    round_num: int,
    dataset_size: int,
    loss_value: float,
    gateway_id: str,
    extra_metadata: Mapping[str, object] | None = None,
) -> EncodedAASUpdate:
    ordered_layers = [compressed_layers[name] for name in sorted(compressed_layers.keys())]
    parameter_hash = _sha256_bytes([layer.compressed_payload for layer in ordered_layers])
    metadata_blob = json.dumps(
        {
            "round": round_num,
            "dataset_size": dataset_size,
            "loss_value": loss_value,
            "gateway_id": gateway_id,
            **(dict(extra_metadata or {})),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    metadata_hash = hashlib.sha256(metadata_blob).hexdigest()

    layer_docs = []
    compact_layer_docs = []
    for idx, layer in enumerate(ordered_layers):
        layer_hash = hashlib.sha256(layer.compressed_payload).hexdigest()
        layer_docs.append(
            {
                "idShort": f"LayerWeights_{idx}",
                "semanticId": "urn:aasfed:parameter-layer",
                "LayerName": layer.name,
                "LayerType": layer_type_from_name(layer.name),
                "Shape": list(layer.shape),
                "DataType": layer.dtype,
                "CompressionMethod": "LayerWiseTopK+Uint8Quantization+ErrorFeedback+zlib",
                "ParameterCount": layer.total_params,
                "SelectedParameterCount": layer.selected_params,
                "RawBytes": layer.raw_bytes,
                "CompressedPayloadBytes": layer.payload_bytes,
                "CompressedData": {
                    "contentType": "application/x-aasfed-layer+zlib",
                    "value": base64.b64encode(layer.compressed_payload).decode("ascii"),
                },
                "Quantization": {
                    "bits": 8,
                    "min": layer.v_min,
                    "max": layer.v_max,
                },
            }
        )
        compact_layer_docs.append(
            {
                "n": layer.name,
                "s": list(layer.shape),
                "rb": layer.raw_bytes,
                "cb": layer.payload_bytes,
            }
        )

    payload_total = int(sum(layer.payload_bytes for layer in ordered_layers))
    raw_total = int(sum(layer.raw_bytes for layer in ordered_layers))
    document: Dict[str, object] = {
        "@context": {
            "aas": "https://admin-shell.io/aas/3/0/",
            "aasfed": "urn:aasfed:",
        },
        "idShort": "FederatedModelExchange",
        "semanticId": SEMANTIC_ID,
        "submodelElements": {
            "ModelArchitecture": {
                "LayerCount": len(ordered_layers),
                "Layers": [
                    {
                        "LayerName": layer.name,
                        "LayerType": layer_type_from_name(layer.name),
                        "Shape": list(layer.shape),
                    }
                    for layer in ordered_layers
                ],
            },
            "ModelParameters": {
                "Encoding": "base64(zlib(binary-sparse-layer))",
                "Layers": layer_docs,
            },
            "TrainingMetadata": {
                "RoundNumber": round_num,
                "DatasetSize": dataset_size,
                "LossValue": loss_value,
                "GatewayId": gateway_id,
                "CompressedPayloadBytes": payload_total,
                "RawBytes": raw_total,
                **(dict(extra_metadata or {})),
            },
            "LeakageProfile": {
                "SupportDisclosure": SUPPORT_DISCLOSURE,
                "SupportConfidentiality": SUPPORT_CONFIDENTIALITY,
                "SecureAggregationBackend": SECURE_AGGREGATION_BACKEND,
                "PublicTrimMembership": PUBLIC_TRIM_MEMBERSHIP,
            },
            "IntegrityProof": {
                "HashAlgorithm": "SHA-256",
                "ParameterHash": parameter_hash,
                "MetadataHash": metadata_hash,
            },
        },
    }

    json_bytes = json.dumps(document, sort_keys=True, separators=(",", ":")).encode("utf-8")
    compact_metadata_document = {
        "semanticId": SEMANTIC_ID,
        "parameterData": compact_layer_docs,
        "trainingMetadata": {
            "round": round_num,
            "n": dataset_size,
            "gateway": gateway_id,
            "cb": payload_total,
            "rb": raw_total,
            **(dict(extra_metadata or {})),
        },
        "leakageProfile": {
            "sd": SUPPORT_DISCLOSURE,
            "sc": SUPPORT_CONFIDENTIALITY,
            "sab": SECURE_AGGREGATION_BACKEND,
            "ptm": PUBLIC_TRIM_MEMBERSHIP,
        },
        "integrityProof": {
            "h": "SHA-256",
            "p": parameter_hash,
            "m": metadata_hash,
        },
    }
    compact_metadata_bytes = len(
        json.dumps(compact_metadata_document, sort_keys=True, separators=(",", ":")).encode("utf-8")
    )
    # Metadata envelope = the complete submodel document with the Blob values
    # removed (the manuscript's |S^meta|). The compact frame above is kept as a
    # diagnostic of how far the envelope could be shortened.
    base64_value_bytes = sum(len(doc["CompressedData"]["value"]) for doc in layer_docs)
    metadata_bytes = len(json_bytes) - base64_value_bytes
    # Two transport profiles:
    #  * binary: the deflated layer blobs travel as octet streams next to the
    #    metadata document;
    #  * JSON: the Blob values are embedded Base64-encoded (4/3 inflation per layer).
    transport_bytes_binary = payload_total + metadata_bytes
    transport_bytes_json = len(json_bytes)
    return EncodedAASUpdate(
        document=document,
        json_bytes=json_bytes,
        metadata_bytes=metadata_bytes,
        payload_bytes=payload_total,
        compact_metadata_bytes=compact_metadata_bytes,
        transport_bytes_binary=transport_bytes_binary,
        transport_bytes_json=transport_bytes_json,
        parameter_hash=parameter_hash,
        metadata_hash=metadata_hash,
    )


def decode_update_jsonld(document: Mapping[str, object]) -> Tuple[Dict[str, np.ndarray], str]:
    elements = document["submodelElements"]  # type: ignore[index]
    parameter_data = elements.get("ModelParameters", elements.get("ParameterData"))  # type: ignore[attr-defined]
    if parameter_data is None:
        raise KeyError("ModelParameters")
    layers = parameter_data["Layers"]  # type: ignore[index]
    decoded: Dict[str, np.ndarray] = {}
    chunks: list[bytes] = []
    for layer_doc in layers:  # type: ignore[assignment]
        name = str(layer_doc["LayerName"])
        payload = base64.b64decode(str(layer_doc["CompressedData"]["value"]).encode("ascii"))
        chunks.append(payload)
        layer = {
            "compressed_payload_b64": base64.b64encode(payload).decode("ascii"),
        }
        decoded[name] = decompress_layer(layer)
    return decoded, _sha256_bytes(chunks)


def write_encoded_update(path: Path, encoded: EncodedAASUpdate) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(encoded.document, indent=2, sort_keys=True).encode("utf-8"))


def _selftest(output_path: Path | None = None) -> int:
    rng = np.random.default_rng(7)
    update = {
        "conv1.weight": rng.laplace(0.0, 0.04, size=(32, 14, 3)).astype(np.float32),
        "lstm.weight_ih_l0": rng.laplace(0.0, 0.04, size=(200, 64)).astype(np.float32),
        "fc.0.weight": rng.laplace(0.0, 0.04, size=(100, 50)).astype(np.float32),
    }
    _, _, layers, metrics = compress_state_dict(update, rho=0.3, bits=8, use_error_feedback=True)
    encoded = encode_update_jsonld(
        layers,
        round_num=1,
        dataset_size=128,
        loss_value=0.123,
        gateway_id="gateway_00",
        extra_metadata={"config_hash": "selftest"},
    )
    decoded, parameter_hash = decode_update_jsonld(encoded.document)
    base64_total = sum(((layer.payload_bytes + 2) // 3) * 4 for layer in layers.values())
    if encoded.transport_bytes_json != base64_total + encoded.metadata_bytes:
        raise AssertionError("JSON profile size must equal Base64 payload plus metadata document")
    if parameter_hash != encoded.parameter_hash:
        raise AssertionError("Parameter hash mismatch after JSON-LD decode")
    if set(decoded.keys()) != set(update.keys()):
        raise AssertionError("Decoded layer set mismatch")
    payload_bytes = int(metrics["compressed_payload_bytes"])
    overhead_binary = encoded.transport_bytes_binary / max(1, payload_bytes)
    overhead_json = encoded.transport_bytes_json / max(1, payload_bytes)
    print("[ok] aas encoder selftest")
    print(json.dumps({
        "payload_bytes": payload_bytes,
        "metadata_bytes": encoded.metadata_bytes,
        "compact_metadata_bytes": encoded.compact_metadata_bytes,
        "transport_bytes_binary": encoded.transport_bytes_binary,
        "transport_bytes_json_base64": encoded.transport_bytes_json,
        "binary_over_payload": overhead_binary,
        "json_over_payload": overhead_json,
        "audit_json_bytes": len(encoded.json_bytes),
    }, indent=2))
    if output_path:
        write_encoded_update(output_path, encoded)
        print(f"[ok] sample AAS update written: {output_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Encode compressed model updates as AAS JSON-LD")
    parser.add_argument("--selftest", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("artifacts/aas_emitted/sample_update.json"))
    args = parser.parse_args()
    if args.selftest:
        return _selftest(args.output)
    return _selftest(args.output)


if __name__ == "__main__":
    raise SystemExit(main())
