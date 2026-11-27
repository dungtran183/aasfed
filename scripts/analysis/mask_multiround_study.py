#!/usr/bin/env python3
"""Multi-round study of error feedback under trimmed mean (synthetic model).

Gateways hold fixed drifts around a shared direction and add fresh noise every
round (see aggregator_model_study.py for the update model). Each round they
Top-K sparsify u_k + e_k with error feedback; the server aggregates with
coordinate-wise trimmed mean. Four gateway-side variants are compared:

* ``ef``          : error feedback only (trimmed mass is lost);
* ``ef+mask``     : trim-acknowledgement mask, e <- e + m (c - a);
* ``ef+mask+ema`` : mask plus adaptive residual decay and a flush every
                    ``flush`` rounds (the AASFed configuration);
* ``ef+ema``      : decay and flush without the mask.

Reported per variant: the cumulative progress along the shared direction,
P_R = sum_r <a_r, g> / (R <g, g>), relative to the progress of the dense honest
mean (1.0), the progress in the last quarter of the schedule, and the mean
residual norm relative to the update norm. No training data is used.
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

REGIMES = {"shared": (1.0, 0.25), "heterogeneous": (0.5, 1.0)}
VARIANTS = ["ef", "ef+mask", "ef+mask+ema", "ef+ema"]


def topk(v: np.ndarray, rho: float) -> np.ndarray:
    k = max(1, int(np.ceil(rho * v.size)))
    out = np.zeros_like(v)
    idx = np.argpartition(np.abs(v), -k)[-k:]
    out[idx] = v[idx]
    return out


def simulate(regime, beta, variant, args, seed):
    rng = np.random.default_rng(seed)
    s_g, s_h = REGIMES[regime]
    K, d = args.K, args.d
    g = s_g * rng.normal(size=d)
    drifts = [s_h * rng.normal(size=d) for _ in range(K)]
    e = [np.zeros(d) for _ in range(K)]
    use_mask = "mask" in variant
    use_ema = "ema" in variant
    prog, prog_tail, res_ratio = [], [], []
    gg = float(g @ g)
    for r in range(1, args.rounds + 1):
        u = [g + drifts[k] + rng.normal(size=d) for k in range(K)]
        c = []
        for k in range(K):
            p = u[k] + e[k]
            ck = topk(p, args.rho)
            e[k] = p - ck
            c.append(ck)
        res = ra.trimmed_mean_with_mask(c, beta)
        a = res.aggregate.astype(np.float64)
        for k in range(K):
            m = ra.ack_mask(res.trimmed[k], c[k], sparse=True)
            if use_mask:
                e[k] = e[k] + np.where(m, c[k] - a, 0.0)
            if use_ema:
                rate = ra.trim_rate(res.trimmed[k], c[k], sparse=True)
                lam = ra.adaptive_ema_lambda(rate)
                if args.flush > 0 and r % args.flush == 0:
                    lam = 0.0
                e[k] = lam * e[k]
        p_r = float(a @ g) / gg
        prog.append(p_r)
        if r > 0.75 * args.rounds:
            prog_tail.append(p_r)
        un = float(np.mean([np.linalg.norm(x) for x in u]))
        res_ratio.append(float(np.mean([np.linalg.norm(x) for x in e])) / un)
    return float(np.mean(prog)), float(np.mean(prog_tail)), float(np.mean(res_ratio)), float(res_ratio[-1])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--K", type=int, default=10)
    ap.add_argument("--d", type=int, default=5000)
    ap.add_argument("--rho", type=float, default=0.3)
    ap.add_argument("--rounds", type=int, default=100)
    ap.add_argument("--flush", type=int, default=10)
    ap.add_argument("--trials", type=int, default=20)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--output", type=Path, default=Path("artifacts/analysis/mask_multiround_study.json"))
    args = ap.parse_args()
    rows = []
    for regime, beta, variant in itertools.product(REGIMES, [1, 2, 3], VARIANTS):
        vals = np.array([simulate(regime, beta, variant, args, args.seed + t) for t in range(args.trials)])
        mean, sd = vals.mean(axis=0), vals.std(axis=0, ddof=1)
        rows.append({
            "regime": regime, "beta": beta, "variant": variant,
            "progress_mean": mean[0], "progress_sd": sd[0],
            "progress_last_quarter": mean[1], "progress_last_quarter_sd": sd[1],
            "residual_ratio_mean": mean[2], "residual_ratio_final": mean[3],
        })
        print(f"{regime:13s} beta={beta} {variant:12s} P={mean[0]:.3f}±{sd[0]:.3f} "
              f"P_tail={mean[1]:.3f}±{sd[1]:.3f} |e|/|u|={mean[2]:.2f} final={mean[3]:.2f}", flush=True)
    out = {"K": args.K, "d": args.d, "rho": args.rho, "rounds": args.rounds, "flush": args.flush,
           "trials": args.trials, "regimes": REGIMES, "rows": rows}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
