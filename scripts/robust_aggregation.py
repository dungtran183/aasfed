#!/usr/bin/env python3
"""Numpy-only building blocks for the AASFed robust aggregation path.

This module implements the server-side and gateway-side mechanisms described
in the manuscript that the original release runner did not contain:

* coordinate-wise trimmed mean that also returns *which* submissions were
  trimmed at each coordinate (the trim-acknowledgement mask, Eq. tamr);
* the trim-acknowledgement residual restoration applied by each gateway;
* the statistical quarantine verdict of Definition 2.3, computed over the
  coordinates a record actually transmitted (its Top-K support);
* the adaptive residual-decay coefficient lambda_k^r (Eq. adaptive_ema);
* the full-knowledge trimmed-mean attack of Fang et al. (USENIX Security 2020);
* an integrated-autocorrelation-time estimator for binary trim indicators.

Everything here is deterministic given its inputs (and the supplied RNG), has
no torch dependency, and is exercised by ``selftest_robust_aggregation.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Trimmed mean with trim-acknowledgement mask
# ---------------------------------------------------------------------------


@dataclass
class TrimmedMeanResult:
    aggregate: np.ndarray        # shape (d,)
    trimmed: np.ndarray          # bool, shape (m, d): True where row i was trimmed at coordinate j
    beta: int


def trimmed_mean_with_mask(vectors: Sequence[np.ndarray], beta: int) -> TrimmedMeanResult:
    """Coordinate-wise trimmed mean that also reports trim membership.

    For every coordinate the ``beta`` smallest and ``beta`` largest submitted
    values are removed and the remaining ``m - 2*beta`` values are averaged.
    Ties are broken by submission order (stable sort), so the membership mask
    is deterministic. Requires ``m > 2*beta`` (the chaincode K_min rule).
    """
    stacked = np.stack([np.asarray(v, dtype=np.float32) for v in vectors], axis=0)
    m, d = stacked.shape
    if beta < 0:
        raise ValueError(f"beta must be non-negative, got {beta}")
    if m <= 2 * beta:
        raise ValueError(f"trimmed mean requires m > 2*beta; got m={m}, beta={beta}")
    trimmed = np.zeros((m, d), dtype=bool)
    if beta == 0:
        return TrimmedMeanResult(stacked.mean(axis=0), trimmed, beta)
    order = np.argsort(stacked, axis=0, kind="stable")          # (m, d) row indices
    cols = np.arange(d)
    for rank in list(range(beta)) + list(range(m - beta, m)):
        trimmed[order[rank], cols] = True
    kept_sum = np.where(trimmed, 0.0, stacked).sum(axis=0, dtype=np.float64)
    aggregate = (kept_sum / float(m - 2 * beta)).astype(np.float32)
    return TrimmedMeanResult(aggregate, trimmed, beta)


def support_mask(vector: np.ndarray) -> np.ndarray:
    """Coordinates a (sparse) record actually transmitted."""
    return np.asarray(vector) != 0.0


def ack_mask(trimmed_row: np.ndarray, submitted: np.ndarray, sparse: bool) -> np.ndarray:
    """Trim-acknowledgement mask m_k^r for one gateway.

    Under Top-K sparsification only coordinates in the gateway's transmitted
    support carry mass that the gateway can re-queue, so the mask is the
    intersection of the trim membership with that support. Dense records use
    the trim membership as is.
    """
    row = np.asarray(trimmed_row, dtype=bool)
    if sparse:
        return row & support_mask(submitted)
    return row.copy()


def restore_trimmed_mass(
    residual: np.ndarray,
    submitted: np.ndarray,
    aggregate: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    """Gateway-side update e <- e + m * (w_hat - w_bar) (manuscript Eq. tamr)."""
    residual = np.asarray(residual, dtype=np.float32)
    delta = (np.asarray(submitted, dtype=np.float32) - np.asarray(aggregate, dtype=np.float32))
    return (residual + np.where(mask, delta, 0.0)).astype(np.float32)


def mask_rle_bytes(mask: np.ndarray, support: Optional[np.ndarray] = None) -> int:
    """Size of the run-length-encoded mask (varint run lengths).

    When ``support`` is given the mask is encoded over the gateway's own
    transmitted support only, because the gateway already knows that support.
    """
    bits = np.asarray(mask, dtype=bool)
    if support is not None:
        bits = bits[np.asarray(support, dtype=bool)]
    if bits.size == 0:
        return 1
    change = np.flatnonzero(np.diff(bits.astype(np.int8))) + 1
    boundaries = np.concatenate(([0], change, [bits.size]))
    runs = np.diff(boundaries)
    total = 1  # leading bit value
    for run in runs.tolist():
        run = int(run)
        while True:
            total += 1
            run >>= 7
            if run == 0:
                break
    return total


# ---------------------------------------------------------------------------
# Quarantine verdict (Definition 2.3)
# ---------------------------------------------------------------------------


def honest_trim_base_rate(beta: int, participants: int) -> float:
    """pi_1 = 2*beta / K': expected trim rate of an exchangeable honest record."""
    if participants <= 0:
        raise ValueError("participants must be positive")
    return min(1.0, 2.0 * beta / float(participants))


def quarantine_threshold(
    spec: str | float,
    beta: int,
    participants: int,
    round_rates: Optional[Sequence[float]] = None,
) -> float:
    """Resolve the quarantine threshold theta_q.

    ``spec`` may be a number in (0, 1] or ``"auto"``. The automatic rule places
    the threshold midway between the honest base rate and the rate 1 of a
    record that is trimmed at every coordinate it transmitted,
    theta_q = (1 + pi_hat) / 2. The base rate pi_hat is the median trim rate of
    the round when ``round_rates`` is supplied (an honest-majority estimate
    that also absorbs the extra trimming that Top-K sparsity induces on
    transmitted coordinates), and the exchangeable dense value 2*beta/K'
    otherwise.
    """
    if isinstance(spec, str):
        if spec.strip().lower() == "auto":
            if round_rates is not None and len(round_rates) > 0:
                pi_hat = float(np.median(np.asarray(round_rates, dtype=np.float64)))
            else:
                pi_hat = honest_trim_base_rate(beta, participants)
            return 0.5 * (1.0 + min(1.0, max(0.0, pi_hat)))
        spec = float(spec)
    value = float(spec)
    if not (0.0 < value <= 1.0):
        raise ValueError(f"quarantine threshold must lie in (0, 1], got {value}")
    return value


def trim_rate(trimmed_row: np.ndarray, submitted: np.ndarray, sparse: bool) -> float:
    """Fraction of a record's transmitted coordinates that were trimmed."""
    row = np.asarray(trimmed_row, dtype=bool)
    if sparse:
        supp = support_mask(submitted)
        n = int(supp.sum())
        if n == 0:
            return 0.0
        return float((row & supp).sum()) / n
    return float(row.mean())


def quarantine_verdict(rate: float, threshold: float) -> bool:
    """A record is quarantined when its trim rate strictly exceeds theta_q."""
    return bool(rate > threshold)


# ---------------------------------------------------------------------------
# Adaptive residual decay
# ---------------------------------------------------------------------------


def adaptive_ema_lambda(trim_rate_value: float, lambda_min: float = 0.95, lambda_max: float = 0.99) -> float:
    """lambda_k^r = lambda_min + (1 - rho_trim) * (lambda_max - lambda_min)."""
    rate = float(np.clip(trim_rate_value, 0.0, 1.0))
    return float(lambda_min + (1.0 - rate) * (lambda_max - lambda_min))


# ---------------------------------------------------------------------------
# Fang et al. (USENIX Security 2020) full-knowledge trimmed-mean attack
# ---------------------------------------------------------------------------


def fang_trimmed_mean_attack(
    benign_updates: Sequence[np.ndarray],
    num_attackers: int,
    rng: np.random.Generator,
    b: float = 2.0,
    direction: Optional[np.ndarray] = None,
) -> List[np.ndarray]:
    """Local model poisoning attack against trimmed mean (full knowledge).

    Following Fang et al., the attackers estimate the direction ``s_j`` in which
    each coordinate would change without attack (here: the sign of the benign
    mean update, unless ``direction`` is supplied) and submit values that pull
    the aggregate the opposite way while sitting just outside the benign range:

    * if s_j > 0, crafted values are drawn from [w_min/b, w_min] when
      w_min > 0 and from [b*w_min, w_min] otherwise;
    * if s_j <= 0, crafted values are drawn from [w_max, b*w_max] when
      w_max > 0 and from [w_max/b, w_max] otherwise.

    ``b > 1`` controls how far outside the benign range the values fall; the
    original paper uses b = 2. Each attacker draws its own values.
    """
    if num_attackers <= 0:
        return []
    if b <= 1.0:
        raise ValueError("b must exceed 1")
    stacked = np.stack([np.asarray(v, dtype=np.float64) for v in benign_updates], axis=0)
    w_max = stacked.max(axis=0)
    w_min = stacked.min(axis=0)
    s = np.sign(stacked.mean(axis=0)) if direction is None else np.sign(np.asarray(direction, dtype=np.float64))

    # Interval for s > 0 (push down, below w_min).
    lo_down = np.where(w_min > 0, w_min / b, b * w_min)
    hi_down = w_min
    # Interval for s <= 0 (push up, above w_max).
    lo_up = w_max
    hi_up = np.where(w_max > 0, b * w_max, w_max / b)

    lo = np.where(s > 0, lo_down, lo_up)
    hi = np.where(s > 0, hi_down, hi_up)
    crafted = []
    for _ in range(num_attackers):
        u = rng.random(lo.shape)
        crafted.append((lo + u * (hi - lo)).astype(np.float32))
    return crafted


# ---------------------------------------------------------------------------
# Integrated autocorrelation time of binary trim indicators
# ---------------------------------------------------------------------------


def integrated_autocorrelation_time(series: np.ndarray, max_lag: Optional[int] = None) -> float:
    """tau = 1 + 2 * sum_k rho_k with Geyer's initial-positive-sequence cut-off.

    ``series`` is a 1-D array of observations over rounds. Returns 1.0 for a
    constant series (no information about correlation).
    """
    x = np.asarray(series, dtype=np.float64)
    n = x.size
    if n < 3:
        return 1.0
    x = x - x.mean()
    var = float(np.dot(x, x)) / n
    if var <= 0.0:
        return 1.0
    max_lag = min(n - 1, max_lag if max_lag is not None else n // 2)
    rhos = [float(np.dot(x[: n - k], x[k:])) / (n * var) for k in range(1, max_lag + 1)]
    tau = 1.0
    # Geyer: sum consecutive pairs while the pair sum stays positive.
    k = 0
    while k + 1 < len(rhos):
        pair = rhos[k] + rhos[k + 1]
        if pair <= 0.0:
            break
        tau += 2.0 * pair
        k += 2
    return float(max(1.0, tau))


def mean_integrated_autocorrelation(indicators: np.ndarray) -> float:
    """Average tau over the columns of a (rounds, coordinates) 0/1 matrix,
    skipping constant columns."""
    z = np.asarray(indicators, dtype=np.float64)
    if z.ndim != 2 or z.shape[0] < 3:
        return float("nan")
    taus = [integrated_autocorrelation_time(z[:, j]) for j in range(z.shape[1]) if z[:, j].std() > 0]
    return float(np.mean(taus)) if taus else float("nan")


def two_state_markov_tau(q: float, pi1: float) -> float:
    """Closed form for a stationary two-state chain with P(1->1)=q, P(Z=1)=pi1:
    tau = 1 + 2 (q - pi1) / (1 - q)."""
    if not (0.0 <= pi1 < 1.0) or not (0.0 <= q < 1.0):
        raise ValueError("require 0 <= pi1 < 1 and 0 <= q < 1")
    return 1.0 + 2.0 * (q - pi1) / (1.0 - q)
