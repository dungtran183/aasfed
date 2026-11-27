#!/usr/bin/env python3
"""Calibration of the tail-aware clip epsilon = max(q_p(|v|), kappa * IQR(|v|)).

``v`` are the values that survive Top-K at retention ``rho`` (this is what
``layerwise_compression.compress_layer`` clips). The script reports

1. the tail index r = q_p / IQR of the retained magnitudes for Gaussian,
   Laplace and Student-t(3) cores (closed form where available, Monte Carlo
   otherwise): the IQR branch is active only when kappa > r;
2. for a Gaussian core with a small fraction of isolated high-magnitude
   "fault" coordinates, the share of fault mass transmitted in the current
   round as a function of kappa (the remainder enters the error-feedback
   buffer and is replayed in later rounds).

No training data is used; the numbers characterise the clipping rule itself.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy import stats

P = 0.999


def retained_quantile_gauss(p: float, rho: float) -> float:
    # P(|Z| >= x) = rho * (1 - p)  ->  x = Phi^{-1}(1 - rho (1 - p) / 2)
    return float(stats.norm.ppf(1.0 - rho * (1.0 - p) / 2.0))


def retained_quantile_laplace(p: float, rho: float) -> float:
    return float(np.log(1.0 / (rho * (1.0 - p))))


def retained_quantile_t(p: float, rho: float, df: float = 3.0) -> float:
    return float(stats.t.ppf(1.0 - rho * (1.0 - p) / 2.0, df))


def tail_index(qfun, rho: float) -> dict:
    q1, q3, qp = qfun(0.25, rho), qfun(0.75, rho), qfun(P, rho)
    return {"q25": q1, "q75": q3, "iqr": q3 - q1, "q999": qp, "r": qp / (q3 - q1)}


def clip_threshold(values: np.ndarray, kappa: float, p: float = P) -> float:
    a = np.abs(values)
    q1, q3 = np.percentile(a, [25.0, 75.0])
    return float(max(np.quantile(a, p), kappa * (q3 - q1)))


def spike_study(d: int, rho: float, kappas, spike_fracs, amplitude: float, trials: int, seed: int):
    rng = np.random.default_rng(seed)
    rows = []
    k = int(np.ceil(rho * d))
    for s in spike_fracs:
        for kappa in kappas:
            kept, total, eps_sigma, iqr_branch = [], [], [], 0
            for _ in range(trials):
                v = rng.normal(size=d)
                n_spk = max(1, int(round(s * d)))
                idx = rng.choice(d, size=n_spk, replace=False)
                v[idx] = amplitude * np.sign(rng.normal(size=n_spk))
                top = np.argpartition(np.abs(v), -k)[-k:]
                vals = v[top]
                a = np.abs(vals)
                q1, q3 = np.percentile(a, [25.0, 75.0])
                qp = float(np.quantile(a, P))
                eps = max(qp, kappa * (q3 - q1))
                iqr_branch += int(kappa * (q3 - q1) > qp)
                spikes_in_top = np.isin(top, idx)
                sv = np.abs(vals[spikes_in_top])
                kept.append(np.minimum(sv, eps).sum())
                total.append(np.abs(v[idx]).sum())
                eps_sigma.append(eps)
            rows.append(
                {
                    "spike_fraction": s,
                    "spike_amplitude_sigma": amplitude,
                    "kappa": kappa,
                    "epsilon_sigma_mean": float(np.mean(eps_sigma)),
                    "iqr_branch_active_share": iqr_branch / trials,
                    "fault_mass_sent_this_round": float(np.sum(kept) / np.sum(total)),
                }
            )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rho", type=float, default=0.3)
    ap.add_argument("--d", type=int, default=89097)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--output", type=Path, default=Path("artifacts/analysis/clip_calibration.json"))
    args = ap.parse_args()

    families = {
        "gaussian": tail_index(retained_quantile_gauss, args.rho),
        "laplace": tail_index(retained_quantile_laplace, args.rho),
        "student_t3": tail_index(retained_quantile_t, args.rho),
    }
    # Monte Carlo cross-check of the Gaussian closed form on a model-sized vector.
    rng = np.random.default_rng(args.seed)
    v = rng.normal(size=args.d)
    k = int(np.ceil(args.rho * args.d))
    top = np.abs(v[np.argpartition(np.abs(v), -k)[-k:]])
    q1, q3 = np.percentile(top, [25.0, 75.0])
    families["gaussian"]["r_monte_carlo"] = float(np.quantile(top, P) / (q3 - q1))

    spikes = spike_study(
        args.d, args.rho, kappas=[4, 6, 8, 12, 16, 20], spike_fracs=[1e-4, 5e-4, 2e-3],
        amplitude=10.0, trials=args.trials, seed=args.seed,
    )
    out = {"rho": args.rho, "p": P, "d": args.d, "tail_index": families, "spike_study": spikes}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2))
    for name, fam in families.items():
        print(f"{name:11s} IQR={fam['iqr']:.3f} q999={fam['q999']:.3f} r={fam['r']:.2f}")
    print(f"gaussian r (Monte Carlo, d={args.d}) = {families['gaussian']['r_monte_carlo']:.2f}")
    for row in spikes:
        print(row)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
