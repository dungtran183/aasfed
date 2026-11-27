#!/usr/bin/env python3
"""Torch-free integration test of the federated round loop in run_fl_cnn_lstm.py.

The CNN-LSTM/TFT backbones need PyTorch, which is not available on every
review host. This test installs a minimal import-time stand-in for ``torch``,
replaces the model-specific helpers with a small numpy linear regressor, and
drives ``run_single_training`` end to end on synthetic windows. It checks the
aggregation path only (attacks, compression, AAS encoding, trimmed mean with
the trim-acknowledgement mask, adaptive residual decay, quarantine verdicts,
trim logs, checkpoints); it says nothing about RUL accuracy.
"""

from __future__ import annotations

import sys
import tempfile
import types
from pathlib import Path

import numpy as np


def _install_fake_torch() -> None:
    if "torch" in sys.modules:
        return
    torch = types.ModuleType("torch")
    nn = types.ModuleType("torch.nn")
    utils = types.ModuleType("torch.nn.utils")

    class _Module:  # used only as a base class at import time
        pass

    nn.Module = _Module
    utils.parameters_to_vector = lambda *a, **k: None
    utils.vector_to_parameters = lambda *a, **k: None
    nn.utils = utils
    torch.nn = nn
    torch.Tensor = object

    import pickle

    def _save(obj, path):
        with open(path, "wb") as fh:
            pickle.dump(obj, fh)

    def _load(path, **_kwargs):
        with open(path, "rb") as fh:
            return pickle.load(fh)

    torch.save = _save
    torch.load = _load
    sys.modules["torch"] = torch
    sys.modules["torch.nn"] = nn
    sys.modules["torch.nn.utils"] = utils


_install_fake_torch()
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd  # noqa: E402

import run_fl_cnn_lstm as runner  # noqa: E402

GROUPS = {"conv1": 60, "lstm": 90, "fc": 15}  # fc = 14 weights + 1 bias


class _FakeModel:
    pass


def _flatten(_model) -> np.ndarray:
    rng = np.random.default_rng(7)
    return (0.01 * rng.normal(size=sum(GROUPS.values()))).astype(np.float32)


def _to_groups(_model, vec):
    out, off = {}, 0
    for name, n in GROUPS.items():
        out[name] = np.asarray(vec[off: off + n], dtype=np.float32)
        off += n
    return out


def _from_groups(_model, groups):
    return np.concatenate([np.asarray(groups[n], dtype=np.float32).reshape(-1) for n in GROUPS]).astype(np.float32)


def _features(X):
    return X.mean(axis=1)


def _train(base_model, global_vec, X, y, rng, cfg, prox_mu, c_server, c_client):
    w = np.array(global_vec, dtype=np.float64)
    fc0 = GROUPS["conv1"] + GROUPS["lstm"]
    F = _features(X)
    steps = 0
    for _ in range(cfg.local_epochs):
        pred = F @ w[fc0: fc0 + 14] + w[fc0 + 14]
        err = pred - y
        g = np.zeros_like(w)
        g[fc0: fc0 + 14] = F.T @ err / len(y)
        g[fc0 + 14] = err.mean()
        g[:fc0] = 0.1 * w[:fc0] + 0.01 * rng.normal(size=fc0)
        if prox_mu > 0:
            g += prox_mu * (w - global_vec)
        w -= cfg.lr * g
        steps += 1
    return w.astype(np.float32), steps


def _predict(vec, n_features, X_test, cfg):
    fc0 = GROUPS["conv1"] + GROUPS["lstm"]
    return np.clip(_features(X_test) @ vec[fc0: fc0 + 14] + vec[fc0 + 14], 0.0, cfg.max_prediction).astype(np.float32)


runner.build_model = lambda *a, **k: _FakeModel()
runner.flatten_state = _flatten
runner.vector_to_layer_groups = _to_groups
runner.layer_groups_to_vector = _from_groups
runner.zero_residual_state = lambda m: _to_groups(m, np.zeros(sum(GROUPS.values()), dtype=np.float32))
runner.train_local_torch = _train
runner.predict_torch = _predict


def _bundle(num_clients: int = 10):
    rng = np.random.default_rng(0)
    n = 2000
    X = rng.random((n, 30, 14)).astype(np.float32)
    w_true = rng.normal(size=14)
    y = (3 + 2 * (_features(X) @ w_true)).astype(np.float32)
    unit = (np.arange(n) % 50).astype(np.int32)
    Xt = rng.random((100, 30, 14)).astype(np.float32)
    yt = (3 + 2 * (_features(Xt) @ w_true)).astype(np.float32)
    data = {"X_train": X, "y_train": y, "unit_train": unit, "X_test": Xt, "y_test": yt, "n_features": 14}
    parts = {c: [u for u in range(50) if u % num_clients == c] for c in range(num_clients)}
    return data, runner.build_client_indices(unit, parts)


def _cfg(tmp: Path, **over):
    base = dict(
        rounds=12, local_epochs=5, batch_size=256, lr=0.3, fedprox_mu=0.01, rho=0.3, bits=8, beta=1,
        participation_rate=0.8, aas_metadata_bytes=3482, use_aas_encoder=True, emit_aas_dir=None,
        blockchain_hash_rounds=1, track_round_metrics=True, grad_clip=5.0, grad_accum_steps=1, use_amp=False,
        max_prediction=125.0, max_client_samples=0, checkpoint_every=5, checkpoint_dir=tmp / "ckpt",
        resume_checkpoints=False, stop_after_round=0, size_audit_path=None, device="cpu",
        trim_log_dir=tmp / "trim", quarantine_threshold="0.5",
    )
    base.update(over)
    return runner.TrainConfig(**base)


def _row(run_id, method, attack="none", f=0, beta=1):
    return pd.Series({"run_id": run_id, "experiment_family": "robustness_byzantine", "dataset": "SYN",
                      "alpha": "1.0", "seed": 42, "method": method, "attack_mode": attack,
                      "attack_clients": f, "beta": beta})


def main() -> int:
    data, idx = _bundle()
    with tempfile.TemporaryDirectory() as t:
        tmp = Path(t)
        cfg = _cfg(tmp)
        results = {}
        cases = [
            ("A", "AASFed", "none", 0, 1),
            ("B", "AASFed-NoMask", "none", 0, 1),
            ("C", "AASFed-NoEMA", "none", 0, 1),
            ("D", "AASFed", "scaled", 1, 1),
            ("E", "AASFed", "fang_trmean", 1, 1),
            ("F", "AASFed", "fang_trmean", 2, 2),
            ("G", "AASFed", "alie", 2, 2),
            ("H", "FedAvg", "fang_trmean", 1, 1),
            ("I", "AASFed-NoEF", "sign_flip", 1, 1),
            ("J", "AASFed", "none", 0, 3),
            ("K", "AASFed", "scaled", 1, 1),
            ("L", "AASFed", "fang_trmean", 2, 2),
        ]
        for rid, method, attack, f, beta in cases:
            run_cfg = cfg
            if rid == "K":
                run_cfg = _cfg(tmp, quarantine_threshold="auto")
            if rid == "L":
                run_cfg = _cfg(tmp, quarantine_threshold="auto", quarantine_action="exclude")
            res = runner.run_single_training(_row(rid, method, attack, f, beta), run_cfg, data, idx, 42, 10,
                                             tmp / "rounds", "test", "hash")
            results[rid] = res
            print(f"[ok] {rid} {method:14s} {attack:12s} f={f} beta={beta} rmse={res['rmse']:.3f} "
                  f"mask={res['trim_mask_enabled']} ema={res['residual_ema_enabled']} "
                  f"theta={res['quarantine_threshold']} honestQ={res['quarantine_honest_flag_rate']:.3f} "
                  f"attQ={res['quarantine_attacker_flag_rate']} maskB={res['trim_mask_bytes']} tau={res['trim_tau_mix']:.2f}")
        assert results["A"]["trim_mask_enabled"] == 1 and results["A"]["residual_ema_enabled"] == 1
        assert results["B"]["trim_mask_enabled"] == 0 and results["B"]["residual_ema_enabled"] == 1
        assert results["C"]["trim_mask_enabled"] == 1 and results["C"]["residual_ema_enabled"] == 0
        assert results["A"]["trim_mask_bytes"] > 0 and results["B"]["trim_mask_bytes"] == 0
        assert results["A"]["rmse"] != results["B"]["rmse"], "mask must change the trajectory"
        assert results["D"]["quarantine_attacker_flag_rate"] == 1.0, "scaled attacker (f<=beta) must be quarantined"
        assert results["E"]["quarantine_attacker_flag_rate"] == 1.0, "Fang attacker (f<=beta) must be quarantined"
        assert np.isnan(results["H"]["quarantine_attacker_flag_rate"]), "FedAvg has no trim verdicts"
        # With beta=3 and a fixed 0.5 threshold, honest records exceed the threshold far more often
        # than with beta=1 (honest base rate 2*beta/K = 0.6 > 0.5).
        assert results["J"]["quarantine_honest_flag_rate"] > results["A"]["quarantine_honest_flag_rate"]
        logs = sorted((tmp / "trim").glob("*.csv"))
        assert len(logs) == 11, logs
        assert results["L"]["quarantine_attacker_flag_rate"] > results["L"]["quarantine_honest_flag_rate"]
        assert results["K"]["quarantine_attacker_flag_rate"] == 1.0, "auto threshold must still flag the scaled attacker"
        assert results["K"]["quarantine_honest_flag_rate"] <= results["D"]["quarantine_honest_flag_rate"]
        # Resume path: stop after round 5, then resume from the checkpoint.
        cfg_stop = _cfg(tmp, stop_after_round=5)
        try:
            runner.run_single_training(_row("R", "AASFed", "none", 0, 1), cfg_stop, data, idx, 42, 10,
                                       tmp / "rounds", "test", "hash")
        except runner.CheckpointStop:
            pass
        cfg_res = _cfg(tmp, resume_checkpoints=True)
        resumed = runner.run_single_training(_row("R", "AASFed", "none", 0, 1), cfg_res, data, idx, 42, 10,
                                             tmp / "rounds", "test", "hash")
        full = runner.run_single_training(_row("R2", "AASFed", "none", 0, 1), cfg, data, idx, 42, 10,
                                          tmp / "rounds", "test", "hash")
        assert abs(resumed["rmse"] - full["rmse"]) < 1e-4, (resumed["rmse"], full["rmse"])
        print("[ok] checkpoint resume reproduces the uninterrupted run")
        runner.write_results(list(results.values()), tmp / "out.csv", append=False)
        print("[ok] results CSV written with the extended schema")
        # Resume into a result file created before the clipping/quantization
        # schema extension. The writer must migrate the header before append,
        # otherwise the new row would shift every field after clip_kappa.
        legacy = pd.read_csv(tmp / "out.csv").drop(
            columns=["clip_mode", "static_clip_threshold", "quantization_scope"]
        )
        legacy.to_csv(tmp / "legacy.csv", index=False)
        runner.write_results([results["A"]], tmp / "legacy.csv", append=True)
        migrated = pd.read_csv(tmp / "legacy.csv", keep_default_na=False)
        assert len(migrated) == len(results) + 1
        assert set(migrated["status"]) == {"ok"}
        assert set(migrated["clip_mode"]) == {"adaptive"}
        assert set(migrated["quantization_scope"]) == {"per-layer"}
        print("[ok] resumable result CSV schema migration")
        # Offline threshold sweep over the trim logs.
        import subprocess

        matrix = pd.DataFrame([
            {"run_id": rid, "experiment_family": "robustness_byzantine", "dataset": "SYN", "alpha": "1.0",
             "seed": 42, "method": m, "attack_mode": a, "attack_clients": f, "beta": b}
            for rid, m, a, f, b in cases
        ])
        matrix.to_csv(tmp / "matrix.csv", index=False)
        subprocess.run([sys.executable, str(Path(__file__).with_name("analyze_quarantine_sweep.py")),
                        "--trim-log-dir", str(tmp / "trim"), "--run-matrix", str(tmp / "matrix.csv"),
                        "--output", str(tmp / "sweep.csv")], check=True)
        sweep = pd.read_csv(tmp / "sweep.csv")
        assert set(sweep["threshold"].astype(str)) >= {"0.5", "auto"}
        print("[ok] offline quarantine sweep")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
