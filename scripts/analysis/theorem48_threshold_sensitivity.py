#!/usr/bin/env python3
"""Recompute the numerical threshold in manuscript Theorem 4.8.

The stated increment is
sqrt(2*tau*pi*(1-pi)*log(1/delta)/W), with pi=2*beta/(K-f).
This script exposes every substituted value and clips no result. If the
envelope exceeds one, the bound is vacuous for a probability-valued mask rate.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--K", type=int, default=10)
    parser.add_argument("--beta", type=int, default=1)
    parser.add_argument("--f", type=int, default=0)
    parser.add_argument("--windows", default="20,50,100")
    parser.add_argument("--deltas", default="0.01,0.001")
    parser.add_argument("--taus", default="1,3,5")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if args.K <= args.f:
        raise ValueError("K must exceed f")
    pi = 2.0 * args.beta / float(args.K - args.f)
    rows = []
    for W in [int(x) for x in args.windows.split(",")]:
        for delta in [float(x) for x in args.deltas.split(",")]:
            for tau in [float(x) for x in args.taus.split(",")]:
                increment = math.sqrt(
                    2.0 * tau * pi * (1.0 - pi) * math.log(1.0 / delta) / W
                )
                envelope = pi + increment
                rows.append(
                    {
                        "K": args.K,
                        "beta": args.beta,
                        "f": args.f,
                        "pi": pi,
                        "W": W,
                        "delta": delta,
                        "tau_mix": tau,
                        "increment": increment,
                        "envelope": envelope,
                        "vacuous_probability_bound": int(envelope >= 1.0),
                    }
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    stated = next(
        row for row in rows
        if row["W"] == 20 and row["delta"] == 0.001 and row["tau_mix"] == 5.0
    )
    print(
        "[ok] Theorem 4.8 substitution: "
        f"pi={pi:.6f}, increment={stated['increment']:.6f}, "
        f"envelope={stated['envelope']:.6f}, "
        f"vacuous={bool(stated['vacuous_probability_bound'])}"
    )
    print(f"[ok] wrote {len(rows)} sensitivity rows to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
