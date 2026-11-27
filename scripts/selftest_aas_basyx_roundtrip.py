#!/usr/bin/env python3
"""Independent BaSyx round-trip test for the AASFed exchange submodel."""

from __future__ import annotations

import base64
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
from basyx.aas import model
from basyx.aas.adapter import json as basyx_json

from aas_encoder import SEMANTIC_ID, encode_update_jsonld
from layerwise_compression import compress_state_dict


def _semantic_reference(value: str) -> model.ExternalReference:
    return model.ExternalReference((model.Key(model.KeyTypes.GLOBAL_REFERENCE, value),))


def _property(id_short: str, value: object) -> model.Property:
    if isinstance(value, bool):
        value_type = bool
    elif isinstance(value, int):
        value_type = int
    elif isinstance(value, float):
        value_type = float
    else:
        value_type = str
        if not isinstance(value, str):
            value = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return model.Property(id_short, value_type, value)


def to_basyx_submodel(document: dict[str, object]) -> model.Submodel:
    elements = document["submodelElements"]
    architecture = elements["ModelArchitecture"]
    parameters = elements["ModelParameters"]
    training = elements["TrainingMetadata"]

    architecture_elements = [_property("LayerCount", architecture["LayerCount"])]
    for index, layer in enumerate(architecture["Layers"]):
        architecture_elements.append(
            model.SubmodelElementCollection(
                f"LayerDescription_{index}",
                (
                    _property("LayerName", layer["LayerName"]),
                    _property("LayerType", layer["LayerType"]),
                    _property("Shape", layer["Shape"]),
                ),
            )
        )

    parameter_elements = [_property("Encoding", parameters["Encoding"])]
    for index, layer in enumerate(parameters["Layers"]):
        payload = base64.b64decode(layer["CompressedData"]["value"])
        parameter_elements.append(
            model.SubmodelElementCollection(
                f"LayerParameters_{index}",
                (
                    _property("LayerName", layer["LayerName"]),
                    _property("Shape", layer["Shape"]),
                    _property("DataType", layer["DataType"]),
                    model.Blob("CompressedData", layer["CompressedData"]["contentType"], payload),
                ),
                semantic_id=_semantic_reference("urn:aasfed:parameter-layer"),
            )
        )

    training_elements = tuple(_property(str(key), value) for key, value in training.items())
    return model.Submodel(
        id_="urn:aasfed:submodel-instance:roundtrip-selftest",
        id_short=str(document["idShort"]),
        semantic_id=_semantic_reference(str(document["semanticId"])),
        submodel_element=(
            model.SubmodelElementCollection("ModelArchitecture", architecture_elements),
            model.SubmodelElementCollection("ModelParameters", parameter_elements),
            model.SubmodelElementCollection("TrainingMetadata", training_elements),
        ),
    )


def main() -> int:
    rng = np.random.default_rng(17)
    update = {
        "conv1.weight": rng.normal(0.0, 0.05, size=(32, 14, 3)).astype(np.float32),
        "lstm.weight_ih_l0": rng.normal(0.0, 0.05, size=(200, 64)).astype(np.float32),
    }
    _, _, layers, _ = compress_state_dict(update, rho=0.3, bits=8, use_error_feedback=True)
    encoded = encode_update_jsonld(layers, 7, 256, 0.125, "gateway_00")
    if encoded.document["semanticId"] != SEMANTIC_ID or not SEMANTIC_ID.startswith("urn:aasfed:"):
        raise AssertionError("project semantic identifier must use the urn:aasfed namespace")

    submodel = to_basyx_submodel(encoded.document)
    store = model.DictObjectStore((submodel,))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "aasfed-submodel.json"
        basyx_json.write_aas_json_file(path, store)
        restored = basyx_json.read_aas_json_file(path, failsafe=False)

    restored_submodels = [item for item in restored if isinstance(item, model.Submodel)]
    if len(restored_submodels) != 1:
        raise AssertionError("BaSyx round-trip did not preserve exactly one Submodel")
    restored_submodel = restored_submodels[0]
    collections = {element.id_short: element for element in restored_submodel.submodel_element}
    if set(collections) != {"ModelArchitecture", "ModelParameters", "TrainingMetadata"}:
        raise AssertionError("BaSyx round-trip changed the top-level collection structure")

    parameter_collection = collections["ModelParameters"]
    payloads: list[bytes] = []
    for element in parameter_collection.value:
        if isinstance(element, model.SubmodelElementCollection) and element.id_short.startswith("LayerParameters_"):
            blobs = [child for child in element.value if isinstance(child, model.Blob)]
            if len(blobs) != 1 or blobs[0].value is None:
                raise AssertionError("BaSyx layer collection lost its compressed Blob")
            payloads.append(blobs[0].value)
    digest = hashlib.sha256(b"".join(payloads)).hexdigest()
    if digest != encoded.parameter_hash:
        raise AssertionError("BaSyx serialization changed the compressed parameter payload")

    print(f"[ok] BaSyx strict JSON round-trip: {len(payloads)} layers, semanticId={SEMANTIC_ID}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
