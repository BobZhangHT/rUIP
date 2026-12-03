"""Fast Gaussian kernels for the preregistered rUIP-V0--V7 candidates.

The histories determine the local center and information before ``y`` is
used.  The current Gaussian likelihood is then combined exactly, conditional
on each global-transport state.  Continuous Student-t transports are
represented by deterministic Gamma-mixture quadrature; posterior intervals
are quantiles of the resulting Normal mixture, not Wald intervals.

``PoolG2`` is ordinary precision pooling with G2.  ``PoolS0G2`` and
``PoolS1G2`` use the precision-pooled center but match total local information
``S`` to L0 and L1, respectively.  The latter two controls separate center
composition from realized information amount.
"""

from __future__ import annotations

from functools import cache

import numpy as np
from scipy.special import logsumexp, ndtr, roots_legendre

__all__ = ["evaluate"]

_METHODS = {
    "V0": ("L0", "G0"),
    "V1": ("L0", "G1"),
    "V2": ("L0", "G2"),
    "V3": ("L0", "G3"),
    "V4": ("L1", "G0"),
    "V5": ("L1", "G1"),
    "V6": ("L1", "G2"),
    "V7": ("L1", "G3"),
    "PoolG2": ("POOL", "G2"),
    "PoolS0G2": ("POOLS0", "G2"),
    "PoolS1G2": ("POOLS1", "G2"),
}
_TINY = np.finfo(np.float64).tiny
_LOG_GAMMA_1P5 = 0.5 * np.log(np.pi) - np.log(2.0)


def _as_rows(value: object, n: int, name: str) -> np.ndarray:
    array = np.asarray(value, dtype=np.float64)
    if array.ndim == 0:
        array = np.full(n, float(array), dtype=np.float64)
    elif array.shape != (n,):
        raise ValueError(f"{name} must be scalar or have shape ({n},)")
    if not np.all(np.isfinite(array)) or np.any(array <= 0.0):
        raise ValueError(f"{name} must be positive and finite")
    return array


def _validate(
    h: object,
    info: object,
    units: object,
    y: object,
    J: object,
    Jplan: object,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    histories = np.asarray(h, dtype=np.float64)
    if histories.ndim != 2 or histories.shape[0] < 1 or histories.shape[1] < 1:
        raise ValueError("h must have shape (n, K) with n,K >= 1")
    n, k = histories.shape
    information = np.asarray(info, dtype=np.float64)
    unit_information = np.asarray(units, dtype=np.float64)
    current = np.asarray(y, dtype=np.float64)
    if information.shape != (k,) or unit_information.shape != (k,):
        raise ValueError(f"info and units must each have shape ({k},)")
    if current.shape != (n,):
        raise ValueError(f"y must have shape ({n},)")
    for name, value in (
        ("h", histories),
        ("info", information),
        ("units", unit_information),
        ("y", current),
    ):
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must be finite")
    if np.any(information <= 0.0) or np.any(unit_information <= 0.0):
        raise ValueError("info and units must be positive")
    return (
        histories,
        information,
        unit_information,
        current,
        _as_rows(J, n, "J"),
        _as_rows(Jplan, n, "Jplan"),
    )


def _local_l0(h: np.ndarray, info: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Frozen count-medoid rule, with input order as the fixed-ID tiebreak."""

    n, k = h.shape
    ordered = np.sort(h, axis=1)
    lower = ordered[:, (k - 1) // 2]
    upper = ordered[:, k // 2]
    candidates = (h >= lower[:, None]) & (h <= upper[:, None])
    # argmax returns the first input index when information also ties.
    anchor = np.argmax(np.where(candidates, info[None, :], -np.inf), axis=1)
    anchor_h = h[np.arange(n), anchor]
    anchor_j = info[anchor]
    difference = h - anchor_h[:, None]
    scale = np.sqrt(1.0 / info[None, :] + 1.0 / anchor_j[:, None])
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        standardized = np.abs(difference) / scale
        log_c = -0.5 * standardized * standardized
    log_c[np.arange(n), anchor] = 0.0
    retained = np.minimum(info[None, :], anchor_j[:, None]) * np.exp(log_c)
    retained[np.arange(n), anchor] = anchor_j
    return retained, retained / info[None, :]


def _local_l1(h: np.ndarray, info: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Majority-supported pairwise information, evaluated in log space."""

    _, k = h.shape
    majority = k // 2 + 1
    difference = h[:, :, None] - h[:, None, :]
    scale2 = 1.0 / info[:, None] + 1.0 / info[None, :]
    standardized = np.abs(difference) / np.sqrt(scale2)[None, :, :]
    # Keep logarithms finite even when a finite difference cannot be squared
    # in float64. This affects only representationally zero compatibilities.
    standardized = np.minimum(standardized, np.sqrt(np.finfo(np.float64).max))
    log_pair = -0.5 * standardized * standardized
    diagonal = np.arange(k)
    log_pair[:, diagonal, diagonal] = 0.0
    # Ascending partition index corresponding to the majority-th largest.
    log_c = np.partition(log_pair, k - majority, axis=2)[:, :, k - majority]
    cap = float(np.sum(np.partition(info, majority - 1)[:majority]))
    log_r = np.log(np.minimum(info, cap))[None, :] + log_c
    log_s = logsumexp(log_r, axis=1)
    q = np.exp(log_r - log_s[:, None])
    # An explicitly representable weak-borrowing limit. q is retained from
    # log space; it is never reset to equal weights after score underflow.
    s = np.maximum(np.exp(np.maximum(log_s, np.log(_TINY))), _TINY)
    retained = q * s[:, None]
    return retained, retained / info[None, :]


def _local(
    h: np.ndarray, info: np.ndarray, rule: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if rule == "L0":
        retained, retention = _local_l0(h, info)
    elif rule == "L1":
        retained, retention = _local_l1(h, info)
    elif rule == "POOL":
        retained = np.broadcast_to(info, h.shape).copy()
        retention = np.ones_like(h)
    else:
        base_rule = "L0" if rule == "POOLS0" else "L1"
        base, _ = _local_l0(h, info) if base_rule == "L0" else _local_l1(h, info)
        target_s = np.sum(base, axis=1)
        q_pool = info / np.sum(info)
        retained = target_s[:, None] * q_pool[None, :]
        retention = retained / info[None, :]
    s = np.sum(retained, axis=1)
    if np.any(~np.isfinite(s)) or np.any(s <= 0.0):
        raise FloatingPointError("local retained information is not positive finite")
    q = retained / s[:, None]
    mu = np.sum(q * h, axis=1)
    return retained, retention, q, mu


@cache
def _gamma_nodes(number: int) -> tuple[np.ndarray, np.ndarray]:
    """Composite log-lambda quadrature for Gamma(3/2, rate=3/2).

    The fixed subintervals resolve both ordinary prior mass and the small
    lambda modes created by severe conflict.  Bounds [-40, 8] omit less than
    float-level relevant Gamma mass for this audit range.  The returned
    log weights include the log-scale Jacobian and are not renormalized.
    """

    edges = np.array([-40.0, -15.0, -10.0, -6.0, -3.0, 0.0, 3.0, 8.0])
    segments = edges.size - 1
    if number < 6 * segments:
        raise ValueError(f"quadrature_nodes must be at least {6 * segments}")
    per_segment = int(np.ceil(number / segments))
    base_x, base_w = roots_legendre(per_segment)
    node_parts = []
    weight_parts = []
    log_constant = 1.5 * np.log(1.5) - _LOG_GAMMA_1P5
    for lower, upper in zip(edges[:-1], edges[1:], strict=True):
        u = 0.5 * (upper - lower) * base_x + 0.5 * (upper + lower)
        du_weight = 0.5 * (upper - lower) * base_w
        lam = np.exp(u)
        log_gamma_jacobian = log_constant + 1.5 * u - 1.5 * lam
        node_parts.append(lam)
        weight_parts.append(np.log(du_weight) + log_gamma_jacobian)
    nodes = np.concatenate(node_parts)
    log_weights = np.concatenate(weight_parts)
    nodes.setflags(write=False)
    log_weights.setflags(write=False)
    return nodes, log_weights
def _components(
    global_rule: str,
    s: np.ndarray,
    iu: np.ndarray,
    jplan: np.ndarray,
    delta: float,
    quadrature_nodes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return conditional B, log prior masses, and concentrated-state tags."""

    n = s.size
    if global_rule == "G0":
        b = 1.0 / (1.0 / s + delta * delta)
        return b[:, None], np.zeros((n, 1)), np.ones(1)

    lam, gamma_log_weight = _gamma_nodes(quadrature_nodes)
    scale = jplan if global_rule == "G1" else iu
    broad_precision = scale[:, None] * lam[None, :]
    smaller = np.minimum(s[:, None], broad_precision)
    larger = np.maximum(s[:, None], broad_precision)
    broad_b = smaller / (1.0 + smaller / larger)
    broad_log_weight = np.broadcast_to(gamma_log_weight, broad_b.shape)
    if global_rule == "G1":
        return broad_b, broad_log_weight, np.zeros(quadrature_nodes)

    if global_rule == "G2":
        smaller = np.minimum(s, jplan)
        concentrated = smaller / (1.0 + smaller / np.maximum(s, jplan))
    else:  # G3: the spike is on G, so B_T=S.
        concentrated = s
    b = np.concatenate((concentrated[:, None], broad_b), axis=1)
    log_prior = np.concatenate(
        (
            np.full((n, 1), np.log(0.5)),
            broad_log_weight + np.log(0.5),
        ),
        axis=1,
    )
    state_tag = np.concatenate((np.ones(1), np.zeros(quadrature_nodes)))
    return b, log_prior, state_tag


def _mixture_quantile(
    probability: float,
    weight: np.ndarray,
    component_mean: np.ndarray,
    component_sd: np.ndarray,
    j: np.ndarray,
) -> np.ndarray:
    # Every component SD is at most 1/sqrt(J).  Bracketing the realized
    # component means avoids a needlessly enormous interval when the local
    # information is negligible but the local center is far from the current
    # estimate.
    radius = 12.0 / np.sqrt(j)
    lower = np.min(component_mean, axis=1) - radius
    upper = np.max(component_mean, axis=1) + radius
    for _ in range(42):
        middle = 0.5 * lower + 0.5 * upper
        cdf = np.sum(
            weight * ndtr((middle[:, None] - component_mean) / component_sd),
            axis=1,
        )
        move_lower = cdf < probability
        lower = np.where(move_lower, middle, lower)
        upper = np.where(move_lower, upper, middle)
    return 0.5 * lower + 0.5 * upper


def _convex_combine(
    left: np.ndarray, right: np.ndarray, weight_right: np.ndarray
) -> np.ndarray:
    """Stable ``(1-w) * left + w * right`` for finite endpoints."""

    same_sign = np.signbit(left) == np.signbit(right)
    with np.errstate(over="ignore", invalid="ignore"):
        nearby = left + weight_right * (right - left)
        opposed = (1.0 - weight_right) * left + weight_right * right
    return np.where(same_sign, nearby, opposed)


def _log_abs_difference(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Return ``log(abs(left-right))`` without overflowing the subtraction."""

    scale = np.maximum(np.abs(left), np.abs(right))
    safe_scale = np.where(scale > 0.0, scale, 1.0)
    normalized = np.abs(left / safe_scale - right / safe_scale)
    with np.errstate(divide="ignore"):
        return np.log(safe_scale) + np.log(normalized)


def evaluate(
    h: object,
    info: object,
    units: object,
    y: object,
    J: object,
    Jplan: object,
    method: str,
    *,
    delta: float = 0.25,
    quadrature_nodes: int = 84,
    batch_size: int = 8192,
) -> dict[str, np.ndarray]:
    """Evaluate one Gaussian candidate on a vectorized batch.

    Parameters follow the protocol: ``h`` is ``(n,K)``; ``info`` and
    per-subject ``units`` are ``(K,)``; ``y`` is ``(n,)``; and ``J`` and
    ``Jplan`` may be positive scalars or ``(n,)`` arrays.  Diagnostics ``B``,
    ``M``, ``rhoG``, ``alpha``, and ``state`` are posterior expectations.
    ``state`` is the concentrated-state probability (one for G0, zero for G1).
    ``retention`` is the local factor ``R_k/J_k``.
    """

    if method not in _METHODS:
        raise ValueError(
            f"unknown method {method!r}; expected one of {sorted(_METHODS)}"
        )
    if not np.isfinite(delta) or delta < 0.0:
        raise ValueError("delta must be finite and nonnegative")
    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    h, info, units, y, j, jplan = _validate(h, info, units, y, J, Jplan)
    n = h.shape[0]
    local_rule, global_rule = _METHODS[method]
    retained, retention, q, mu = _local(h, info, local_rule)
    s = np.sum(retained, axis=1)
    iu = np.sum(q * units[None, :], axis=1)

    result = {
        name: np.empty(n, dtype=np.float64)
        for name in (
            "mean",
            "sd",
            "lo",
            "hi",
            "alpha",
            "varalpha",
            "B",
            "M",
            "rhoG",
            "state",
        )
    }
    result.update({"S": s, "mu": mu, "q": q, "retention": retention})

    for start in range(0, n, batch_size):
        stop = min(start + batch_size, n)
        sl = slice(start, stop)
        b, log_prior, state_tag = _components(
            global_rule,
            s[sl],
            iu[sl],
            jplan[sl],
            float(delta),
            quadrature_nodes,
        )
        alpha = b / (j[sl, None] + b)

        # The common likelihood penalty at min(alpha) cancels during
        # normalization.  Subtract it before forming d^2, so finite inputs
        # with huge |y-mu| do not turn every component score into -inf.
        alpha_min = np.min(alpha, axis=1, keepdims=True)
        alpha_gap = np.maximum(alpha - alpha_min, 0.0)
        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            discrepancy = y[sl] - mu[sl]
            scaled_discrepancy = (
                np.abs(discrepancy)[:, None]
                * np.sqrt(0.5 * j[sl, None] * alpha_gap)
            )
            relative_penalty = scaled_discrepancy * scaled_discrepancy
        indeterminate = np.isnan(relative_penalty)
        if np.any(indeterminate):
            log_abs_discrepancy = _log_abs_difference(y[sl], mu[sl])[:, None]
            with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
                fallback = np.exp(
                    np.log(0.5)
                    + np.log(j[sl, None])
                    + np.log(alpha_gap)
                    + 2.0 * log_abs_discrepancy
                )
            relative_penalty = np.where(indeterminate, fallback, relative_penalty)
        with np.errstate(divide="ignore", invalid="ignore"):
            log_posterior_weight = (
                log_prior + 0.5 * np.log(alpha) - relative_penalty
            )
        log_posterior_weight -= logsumexp(log_posterior_weight, axis=1)[:, None]
        weight = np.exp(log_posterior_weight)

        component_variance = 1.0 / (j[sl, None] + b)
        component_mean = _convex_combine(
            y[sl, None], mu[sl, None], alpha
        )
        mean = np.sum(weight * component_mean, axis=1)
        variance = np.sum(
            weight * (component_variance + (component_mean - mean[:, None]) ** 2),
            axis=1,
        )
        component_sd = np.sqrt(component_variance)
        result["mean"][sl] = mean
        result["sd"][sl] = np.sqrt(np.maximum(variance, 0.0))
        result["lo"][sl] = _mixture_quantile(
            0.025,
            weight,
            component_mean,
            component_sd,
            j[sl],
        )
        result["hi"][sl] = _mixture_quantile(
            0.975,
            weight,
            component_mean,
            component_sd,
            j[sl],
        )
        alpha_mean = np.sum(weight * alpha, axis=1)
        result["alpha"][sl] = alpha_mean
        result["varalpha"][sl] = np.maximum(
            np.sum(weight * alpha * alpha, axis=1) - alpha_mean * alpha_mean, 0.0
        )
        b_mean = np.sum(weight * b, axis=1)
        result["B"][sl] = b_mean
        result["M"][sl] = b_mean / iu[sl]
        result["rhoG"][sl] = b_mean / s[sl]
        result["state"][sl] = np.sum(weight * state_tag[None, :], axis=1)

    return result
