#!/usr/bin/env python3
"""Prepare N-CMAPSS DS02 data for AASFed cross-dataset generalisation experiments.

The manuscript (Section "Cross-Dataset Generalisation on N-CMAPSS") evaluates the
1D-CNN-LSTM backbone on the N-CMAPSS DS02 subset of the NASA turbofan run-to-failure
benchmark released by Arias Chao et al. (2021). DS02 combines high- and low-pressure
turbine efficiency and flow degradation. It ships as a single HDF5 file
(``N-CMAPSS_DS02-006.h5``) containing six development engine units and three test
engine units.

Pipeline (matching the paper):
1. Load the development and test partitions directly from the HDF5 groups
   (``*_dev`` and ``*_test``), so the 6/3 development/test split is taken from the
   dataset itself rather than hard-coded.
2. Build the feature matrix from the operating-condition descriptors ``W`` and the
   physical sensor measurements ``X_s`` (the standard N-CMAPSS RUL feature set).
3. Apply per-flight-segment min-max normalisation, where a flight segment is one
   flight cycle of one engine unit (the ``(unit, cycle)`` group).
4. Build sliding windows of length 50 within each engine unit (windows never cross a
   unit boundary). The remaining useful life target ``Y`` at the window's last step is
   the regression label.
5. Assign one development engine unit per gateway (``K=6``); the three test units form
   the held-out global evaluation set.

This module produces the same ``WindowData``-style bundle the federated runner
(:mod:`run_fl_cnn_lstm`) consumes.

The raw N-CMAPSS signals are recorded at 1 Hz, which yields hundreds of millions of
window samples at stride one. To keep the bundle tractable on a workstation we expose
an explicit, documented decimation factor (``subsample``, default 10, i.e. ~0.1 Hz)
and a window stride. These are disclosed preprocessing knobs, not fabricated data;
set ``subsample=1`` and ``window_stride=1`` to reproduce the full-rate signal.

The dataset is NOT redistributed with this artifact. Download N-CMAPSS DS02 from the
NASA Prognostics Data Repository and pass the path to ``--ncmapss-file``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

# DS02 development/test windowing defaults (paper Section "N-CMAPSS").
NCMAPSS_WINDOW_SIZE = 50
NCMAPSS_DEFAULT_SUBSAMPLE = 10
NCMAPSS_DEFAULT_WINDOW_STRIDE = 1
NCMAPSS_EXPECTED_DEV_UNITS = 6
NCMAPSS_EXPECTED_TEST_UNITS = 3

_DOWNLOAD_HINT = (
    "N-CMAPSS DS02 HDF5 file not found: {path}\n"
    "This artifact does not redistribute N-CMAPSS. Download 'N-CMAPSS_DS02-006.h5' "
    "from the NASA Prognostics Data Repository "
    "(https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) "
    "and pass its path with --ncmapss-file."
)


@dataclass
class WindowData:
    X: np.ndarray
    y: np.ndarray
    unit: np.ndarray
    cycle_end: np.ndarray


def _require_h5py():
    try:
        import h5py  # type: ignore
    except Exception as exc:  # pragma: no cover - exercised only without h5py.
        raise ImportError(
            "h5py is required to read N-CMAPSS DS02 HDF5 files. Install it with "
            "'python -m pip install h5py' (it is pinned in requirements.txt)."
        ) from exc
    return h5py


def _decode_var_names(raw: np.ndarray) -> List[str]:
    names: List[str] = []
    for item in np.asarray(raw).reshape(-1):
        if isinstance(item, bytes):
            names.append(item.decode("utf-8").strip())
        else:
            names.append(str(item).strip())
    return names


def _read_matrix(h5_file, key: str) -> np.ndarray:
    """Read an N-CMAPSS dataset as a 2D float32 matrix with shape [n_rows, n_vars]."""
    arr = np.asarray(h5_file[key], dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    # N-CMAPSS stores some matrices transposed ([n_vars, n_rows]); orient so the
    # longer axis is the sample axis.
    if arr.shape[0] < arr.shape[1]:
        arr = arr.T
    return arr


def load_ds02_partition(h5_path: Path, partition: str) -> Dict[str, np.ndarray]:
    """Load one DS02 partition ('dev' or 'test') from the HDF5 file.

    Returns a dict with feature descriptor matrices and the auxiliary/target arrays:
    ``W`` (operating conditions), ``X_s`` (physical sensors), ``Y`` (RUL), and the
    per-row ``unit`` and ``cycle`` identifiers parsed from the auxiliary matrix ``A``.
    """
    if partition not in {"dev", "test"}:
        raise ValueError(f"partition must be 'dev' or 'test', got {partition!r}")
    h5py = _require_h5py()

    with h5py.File(str(h5_path), "r") as f:
        W = _read_matrix(f, f"W_{partition}")
        X_s = _read_matrix(f, f"X_s_{partition}")
        Y = _read_matrix(f, f"Y_{partition}").reshape(-1)
        A = _read_matrix(f, f"A_{partition}")
        a_var_key = "A_var"
        a_names = _decode_var_names(f[a_var_key][()]) if a_var_key in f else []

    unit_idx = a_names.index("unit") if "unit" in a_names else 0
    cycle_idx = a_names.index("cycle") if "cycle" in a_names else 1
    unit = A[:, unit_idx].astype(np.int64)
    cycle = A[:, cycle_idx].astype(np.int64)

    return {"W": W, "X_s": X_s, "Y": Y, "unit": unit, "cycle": cycle}


def _per_segment_minmax(features: np.ndarray, unit: np.ndarray, cycle: np.ndarray) -> np.ndarray:
    """Min-max scale features within each (unit, cycle) flight segment.

    Columns that are constant within a segment map to zero (denominator guarded),
    keeping the transform deterministic and leakage-free (each segment is scaled by
    its own statistics).
    """
    scaled = np.empty_like(features, dtype=np.float32)
    segment_keys = unit.astype(np.int64) * (int(cycle.max()) + 1) + cycle.astype(np.int64)
    for key in np.unique(segment_keys):
        mask = segment_keys == key
        block = features[mask]
        min_vals = block.min(axis=0)
        max_vals = block.max(axis=0)
        denom = max_vals - min_vals
        denom[denom < 1e-12] = 1.0
        scaled[mask] = ((block - min_vals) / denom).astype(np.float32)
    return scaled


def _build_unit_windows(
    features: np.ndarray,
    targets: np.ndarray,
    unit: np.ndarray,
    cycle: np.ndarray,
    window_size: int,
    window_stride: int,
) -> WindowData:
    X_parts: List[np.ndarray] = []
    y_parts: List[float] = []
    unit_parts: List[int] = []
    cycle_parts: List[int] = []

    for u in np.unique(unit):
        mask = unit == u
        feats = features[mask]
        tgt = targets[mask]
        cyc = cycle[mask]
        n = feats.shape[0]
        if n < window_size:
            continue
        for end in range(window_size - 1, n, max(1, window_stride)):
            start = end - window_size + 1
            X_parts.append(feats[start : end + 1])
            y_parts.append(float(tgt[end]))
            unit_parts.append(int(u))
            cycle_parts.append(int(cyc[end]))

    n_features = features.shape[1]
    if not X_parts:
        return WindowData(
            X=np.zeros((0, window_size, n_features), dtype=np.float32),
            y=np.zeros((0,), dtype=np.float32),
            unit=np.zeros((0,), dtype=np.int32),
            cycle_end=np.zeros((0,), dtype=np.int32),
        )
    return WindowData(
        X=np.stack(X_parts, axis=0).astype(np.float32),
        y=np.asarray(y_parts, dtype=np.float32),
        unit=np.asarray(unit_parts, dtype=np.int32),
        cycle_end=np.asarray(cycle_parts, dtype=np.int32),
    )


def _subsample(partition: Dict[str, np.ndarray], factor: int) -> Dict[str, np.ndarray]:
    if factor <= 1:
        return partition
    step = int(factor)
    return {key: value[::step] for key, value in partition.items()}


def _stack_features(partition: Dict[str, np.ndarray]) -> np.ndarray:
    # Standard N-CMAPSS RUL feature set: operating-condition descriptors W
    # concatenated with the physical sensor measurements X_s.
    return np.concatenate([partition["W"], partition["X_s"]], axis=1).astype(np.float32)


def prepare_ncmapss_bundle(
    h5_path: Path | str | None,
    window_size: int = NCMAPSS_WINDOW_SIZE,
    subsample: int = NCMAPSS_DEFAULT_SUBSAMPLE,
    window_stride: int = NCMAPSS_DEFAULT_WINDOW_STRIDE,
) -> Dict[str, object]:
    """Build the federated-runner bundle for N-CMAPSS DS02.

    Returns a dict with the same keys as :func:`run_fl_cnn_lstm.load_dataset_bundle`:
    ``X_train``, ``y_train``, ``unit_train``, ``X_test``, ``y_test``, ``n_features``.
    The development units form the per-gateway training partition (K=6) and the test
    units form the held-out global evaluation set.
    """
    if h5_path is None:
        raise FileNotFoundError(
            "No N-CMAPSS DS02 file was provided. Pass --ncmapss-file PATH pointing to "
            "'N-CMAPSS_DS02-006.h5' downloaded from the NASA Prognostics Data Repository."
        )
    path = Path(h5_path)
    if not path.exists():
        raise FileNotFoundError(_DOWNLOAD_HINT.format(path=path))

    dev = _subsample(load_ds02_partition(path, "dev"), subsample)
    test = _subsample(load_ds02_partition(path, "test"), subsample)

    dev_units = np.unique(dev["unit"])
    test_units = np.unique(test["unit"])
    if len(dev_units) != NCMAPSS_EXPECTED_DEV_UNITS:
        raise ValueError(
            f"Expected {NCMAPSS_EXPECTED_DEV_UNITS} N-CMAPSS DS02 development units, "
            f"found {len(dev_units)}: {dev_units.tolist()}"
        )
    if len(test_units) != NCMAPSS_EXPECTED_TEST_UNITS:
        raise ValueError(
            f"Expected {NCMAPSS_EXPECTED_TEST_UNITS} N-CMAPSS DS02 test units, "
            f"found {len(test_units)}: {test_units.tolist()}"
        )

    dev_features = _per_segment_minmax(_stack_features(dev), dev["unit"], dev["cycle"])
    test_features = _per_segment_minmax(_stack_features(test), test["unit"], test["cycle"])

    train_windows = _build_unit_windows(
        dev_features, dev["Y"], dev["unit"], dev["cycle"], window_size, window_stride
    )
    test_windows = _build_unit_windows(
        test_features, test["Y"], test["unit"], test["cycle"], window_size, window_stride
    )

    return {
        "X_train": train_windows.X.astype(np.float32),
        "y_train": train_windows.y.astype(np.float32),
        "unit_train": train_windows.unit.astype(np.int32),
        "X_test": test_windows.X.astype(np.float32),
        "y_test": test_windows.y.astype(np.float32),
        "n_features": int(train_windows.X.shape[2]),
    }


def ncmapss_engine_partition(unit_train: Sequence[int]) -> Dict[int, List[int]]:
    """Assign one development engine unit to each gateway (K = number of dev units).

    The gateway count is the number of distinct development units (6 for DS02), so
    heterogeneity arises from divergent per-engine flight profiles, not a synthetic
    label split.
    """
    units = sorted(int(u) for u in set(int(x) for x in unit_train))
    return {gateway_id: [unit] for gateway_id, unit in enumerate(units)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare N-CMAPSS DS02 for federated experiments")
    parser.add_argument("--ncmapss-file", type=Path, required=True, help="Path to N-CMAPSS_DS02-006.h5")
    parser.add_argument("--window-size", type=int, default=NCMAPSS_WINDOW_SIZE)
    parser.add_argument("--subsample", type=int, default=NCMAPSS_DEFAULT_SUBSAMPLE)
    parser.add_argument("--window-stride", type=int, default=NCMAPSS_DEFAULT_WINDOW_STRIDE)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    bundle = prepare_ncmapss_bundle(
        args.ncmapss_file,
        window_size=args.window_size,
        subsample=args.subsample,
        window_stride=args.window_stride,
    )
    partition = ncmapss_engine_partition(bundle["unit_train"].tolist())
    print("[ok] N-CMAPSS DS02 bundle prepared")
    print("[ok] n_features:", bundle["n_features"])
    print("[ok] train windows:", bundle["X_train"].shape)
    print("[ok] test windows:", bundle["X_test"].shape)
    print("[ok] gateways (K):", len(partition))
    print("[ok] partition (gateway -> unit):", partition)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
