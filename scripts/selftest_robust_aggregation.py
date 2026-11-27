#!/usr/bin/env python3
"""Data-free self-test for robust_aggregation.py (no torch, no C-MAPSS)."""

from __future__ import annotations

import numpy as np

import robust_aggregation as ra


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_trimmed_mean_matches_sort() -> None:
    rng = np.random.default_rng(0)
    vecs = [rng.normal(size=257).astype(np.float32) for _ in range(10)]
    for beta in (0, 1, 2, 3, 4):
        res = ra.trimmed_mean_with_mask(vecs, beta)
        s = np.sort(np.stack(vecs), axis=0)
        ref = s[beta: 10 - beta].mean(axis=0)
        _check(np.allclose(res.aggregate, ref, atol=1e-5), f"aggregate mismatch beta={beta}")
        _check(np.all(res.trimmed.sum(axis=0) == 2 * beta), f"trim count per coordinate != 2*beta (beta={beta})")


def test_ties_are_deterministic() -> None:
    vecs = [np.zeros(50, dtype=np.float32) for _ in range(7)]
    a = ra.trimmed_mean_with_mask(vecs, 2).trimmed
    b = ra.trimmed_mean_with_mask(vecs, 2).trimmed
    _check(np.array_equal(a, b), "tie breaking must be deterministic")


def test_mass_conservation_with_mask() -> None:
    # One-round telescoping: residual_after + transmitted_used == residual_before + update
    rng = np.random.default_rng(1)
    d, m, beta = 400, 9, 2
    subs = []
    for _ in range(m):
        v = rng.normal(size=d).astype(np.float32)
        v[rng.random(d) > 0.3] = 0.0  # sparse support
        subs.append(v)
    res = ra.trimmed_mean_with_mask(subs, beta)
    for k in range(m):
        mask = ra.ack_mask(res.trimmed[k], subs[k], sparse=True)
        e0 = np.zeros(d, dtype=np.float32)
        e1 = ra.restore_trimmed_mass(e0, subs[k], res.aggregate, mask)
        # On masked coordinates the gateway re-queues w_hat - w_bar; elsewhere nothing.
        _check(np.allclose(e1[~mask], 0.0), "restoration touched unmasked coordinates")
        _check(np.allclose(e1[mask], subs[k][mask] - res.aggregate[mask], atol=1e-6), "restoration value mismatch")
        _check(not np.any(mask & (subs[k] == 0)), "mask must lie inside the transmitted support")


def test_quarantine_threshold() -> None:
    _check(abs(ra.honest_trim_base_rate(1, 10) - 0.2) < 1e-12, "pi1")
    _check(abs(ra.quarantine_threshold("auto", 1, 10) - 0.6) < 1e-12, "auto theta beta=1")
    _check(abs(ra.quarantine_threshold("auto", 3, 10) - 0.8) < 1e-12, "auto theta beta=3")
    _check(abs(ra.quarantine_threshold(0.5, 3, 10) - 0.5) < 1e-12, "numeric theta")
    _check(ra.quarantine_verdict(0.51, 0.5) and not ra.quarantine_verdict(0.5, 0.5), "strict inequality")


def test_scaled_attacker_is_trimmed_everywhere() -> None:
    rng = np.random.default_rng(2)
    d, beta = 1000, 1
    honest = [rng.normal(size=d).astype(np.float32) for _ in range(9)]
    attacker = 10.0 * rng.normal(size=d).astype(np.float32) + 50.0
    res = ra.trimmed_mean_with_mask(honest + [attacker], beta)
    rate = ra.trim_rate(res.trimmed[-1], attacker, sparse=False)
    _check(rate == 1.0, f"magnitude attacker should be trimmed at every coordinate, got {rate}")


def test_fang_attack_outside_range_and_opposite() -> None:
    rng = np.random.default_rng(3)
    d = 2000
    honest = [(0.1 + rng.normal(scale=0.05, size=d)).astype(np.float32) for _ in range(8)]
    crafted = ra.fang_trimmed_mean_attack(honest, 2, rng, b=2.0)
    stacked = np.stack(honest)
    s = np.sign(stacked.mean(axis=0))
    for c in crafted:
        down = s > 0
        _check(np.all(c[down] <= stacked.min(axis=0)[down] + 1e-6), "crafted values must lie below w_min when s>0")
        _check(np.all(c[~down] >= stacked.max(axis=0)[~down] - 1e-6), "crafted values must lie above w_max when s<=0")
    # f <= beta: attackers are trimmed at (almost) every coordinate, the aggregate is still biased downward.
    res2 = ra.trimmed_mean_with_mask(honest + crafted, 2)
    res_clean = ra.trimmed_mean_with_mask(honest, 2)
    _check(float(np.mean(res2.aggregate)) < float(np.mean(res_clean.aggregate)), "Fang attack should bias the aggregate against s")
    for i in (8, 9):
        _check(ra.trim_rate(res2.trimmed[i], crafted[i - 8], sparse=False) > 0.99, "Fang values should be trimmed when f<=beta")


def test_ema_and_tau() -> None:
    _check(abs(ra.adaptive_ema_lambda(0.0) - 0.99) < 1e-12, "lambda at zero trim")
    _check(abs(ra.adaptive_ema_lambda(1.0) - 0.95) < 1e-12, "lambda at full trim")
    rng = np.random.default_rng(4)
    iid = (rng.random(20000) < 0.2).astype(float)
    tau_iid = ra.integrated_autocorrelation_time(iid)
    _check(0.8 < tau_iid < 1.3, f"iid tau should be ~1, got {tau_iid}")
    # Markov chain with q = 0.8, pi1 = 0.2 -> tau = 1 + 2*0.6/0.2 = 7
    q, pi1 = 0.8, 0.2
    p01 = pi1 * (1 - q) / (1 - pi1)
    z = np.zeros(200000)
    state = 0
    for t in range(z.size):
        state = int(rng.random() < (q if state else p01))
        z[t] = state
    tau_hat = ra.integrated_autocorrelation_time(z, max_lag=400)
    tau_ref = ra.two_state_markov_tau(q, pi1)
    _check(abs(tau_ref - 7.0) < 1e-12, "closed form tau")
    _check(abs(tau_hat - tau_ref) / tau_ref < 0.15, f"estimated tau {tau_hat:.2f} vs closed form {tau_ref:.2f}")


def test_rle_bytes() -> None:
    mask = np.zeros(1000, dtype=bool)
    _check(ra.mask_rle_bytes(mask) == 3, "single run of 1000 needs 1 lead byte + 2 varint bytes")


def main() -> int:
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"[ok] {t.__name__}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
