#!/usr/bin/env python3
"""Aggregator-level study on a synthetic update model (no training data).

Each round, K gateways submit updates u_k = g + h_k + n_k over d coordinates,
where g ~ N(0, s_g^2) is the shared descent direction, h_k ~ N(0, s_h^2) is a
gateway-specific (non-IID) drift and n_k ~ N(0, 1) is sampling noise. Every
record is Top-K sparsified at retention rho (optionally) before aggregation.
Byzantine gateways replace their update according to the attack. The study
reports, per configuration:

* trim rates of honest and Byzantine records over their transmitted
  coordinates, and the share of records a quarantine threshold theta_q would
  flag (fixed values and the automatic midpoint rule);
* the aggregate's progress along the honest direction,
  P = <a, g_hat> / <g_hat, g_hat>, where g_hat is the mean honest record
  (P = 1: unaffected, P <= 0: stalled or reversed).

The model isolates the behaviour of the aggregation rule; it is not a
substitute for end-to-end training on C-MAPSS.
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import robust_aggregation as ra  # noqa: E402

THRESHOLDS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, "auto"]
REGIMES = {
    # name: (s_g, s_h)
    "shared": (1.0, 0.25),
    "heterogeneous": (0.5, 1.0),
}


def topk(v: np.ndarray, rho: float) -> np.ndarray:
    k = max(1, int(np.ceil(rho * v.size)))
    out = np.zeros_like(v)
    idx = np.argpartition(np.abs(v), -k)[-k:]
    out[idx] = v[idx]
    return out


def craft(attack: str, honest_raw: list, own_raw: list, f: int, rng: np.random.Generator) -> list:
    if f == 0:
        return []
    stacked = np.stack(honest_raw)
    mu, sd = stacked.mean(axis=0), stacked.std(axis=0)
    if attack == "sign_flip":
        return [-u for u in own_raw]
    if attack == "scaled":
        return [10.0 * u for u in own_raw]
    if attack == "alie":
        return [(mu - 0.5 * sd) for _ in range(f)]
    if attack == "ipm":
        return [(-0.5 * mu) for _ in range(f)]
    if attack == "fang_trmean":
        return ra.fang_trimmed_mean_attack(honest_raw, f, rng, b=2.0)
    raise ValueError(attack)


def median_agg(vecs):
    return np.median(np.stack(vecs), axis=0)


def run(args) -> dict:
    rng = np.random.default_rng(args.seed)
    K, d = args.K, args.d
    attacks = ["none", "sign_flip", "scaled", "alie", "ipm", "fang_trmean"]
    rows = []
    for regime, sparse, beta, f, attack in itertools.product(
        REGIMES, [True, False], [1, 2, 3], [0, 1, 2, 3], attacks
    ):
        if (attack == "none") != (f == 0):
            continue
        s_g, s_h = REGIMES[regime]
        h_rates, a_rates = [], []
        flags_h = {str(t): 0 for t in THRESHOLDS}
        flags_a = {str(t): 0 for t in THRESHOLDS}
        prog = {"fedavg": [], "median": [], "trimmed": [], "trimmed_two_pass": []}
        for _ in range(args.trials):
            g = s_g * rng.normal(size=d)
            raw = [g + s_h * rng.normal(size=d) + rng.normal(size=d) for _ in range(K)]
            honest_raw = raw[f:]
            bad_raw = craft(attack, honest_raw, raw[:f], f, rng)
            subs_raw = bad_raw + honest_raw
            subs = [topk(v, args.rho) if sparse else v for v in subs_raw]
            ghat = np.mean(subs[f:], axis=0)
            denom = float(ghat @ ghat)
            res = ra.trimmed_mean_with_mask(subs, beta)
            rates = [ra.trim_rate(res.trimmed[i], subs[i], sparse) for i in range(K)]
            for t in THRESHOLDS:
                theta = ra.quarantine_threshold(t if isinstance(t, str) else float(t), beta, K, rates)
                for i in range(K):
                    flagged = ra.quarantine_verdict(rates[i], theta)
                    if i < f:
                        flags_a[str(t)] += int(flagged)
                    else:
                        flags_h[str(t)] += int(flagged)
            h_rates.extend(rates[f:])
            a_rates.extend(rates[:f])
            prog["trimmed"].append(float(res.aggregate @ ghat) / denom)
            # Optional two-pass policy (analysis only): drop records flagged by the
            # automatic rule and re-aggregate the rest with the same beta when possible.
            theta_auto = ra.quarantine_threshold("auto", beta, K, rates)
            keep = [i for i in range(K) if not ra.quarantine_verdict(rates[i], theta_auto)]
            if len(keep) > 2 * beta:
                agg2 = ra.trimmed_mean_with_mask([subs[i] for i in keep], beta).aggregate
            else:
                agg2 = res.aggregate
            prog["trimmed_two_pass"].append(float(agg2 @ ghat) / denom)
            prog["fedavg"].append(float(np.mean(subs, axis=0) @ ghat) / denom)
            prog["median"].append(float(median_agg(subs) @ ghat) / denom)
        n_h = args.trials * (K - f)
        n_a = args.trials * f
        rows.append(
            {
                "regime": regime,
                "sparse": sparse,
                "beta": beta,
                "f": f,
                "attack": attack,
                "in_bound": f <= beta,
                "honest_trim_rate_median": float(np.median(h_rates)),
                "honest_trim_rate_p95": float(np.quantile(h_rates, 0.95)),
                "attacker_trim_rate_median": float(np.median(a_rates)) if a_rates else None,
                "honest_flag_rate": {k: v / n_h for k, v in flags_h.items()},
                "attacker_flag_rate": {k: (v / n_a if n_a else None) for k, v in flags_a.items()},
                "progress_trimmed": float(np.mean(prog["trimmed"])),
                "progress_fedavg": float(np.mean(prog["fedavg"])),
                "progress_median": float(np.mean(prog["median"])),
                "progress_trimmed_two_pass": float(np.mean(prog["trimmed_two_pass"])),
            }
        )
    return {"K": K, "d": d, "rho": args.rho, "trials": args.trials, "regimes": REGIMES, "rows": rows}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--d", type=int, default=5000)
    ap.add_argument("--rho", type=float, default=0.3)
    ap.add_argument("--trials", type=int, default=200)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--output", type=Path, default=Path("artifacts/analysis/aggregator_model_study.json"))
    args = ap.parse_args()
    out = run(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2))
    print(f"[ok] wrote {len(out['rows'])} configurations to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
