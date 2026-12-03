"""Gaussian benchmark calculations."""
from __future__ import annotations

import math

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import erfinv, logsumexp, ndtr
from scipy.stats import gamma as gamma_distribution
from scipy.stats import norm, qmc

METHODS = ("NIP", "PP", "rMAP", "CP", "UIP")
Z975 = float(norm.ppf(0.975))

# Frozen Main3 comparator constants.
PP_BASE_PRECISION = 0.1
PP_GL_ORDER = 12
PP_QMC_POWER = 15
RMAP_TAU_ORDER = 256
RMAP_ROBUST_WEIGHT = 0.20
CP_ORDER = 80
CP_UNIFORM_WEIGHT = 0.99
CP_SPIKE_WEIGHT = 0.01
CP_LOWER = 0.005
CP_UPPER = 2.0
CP_SPIKE = 200.0
UIP_QMC_POWER = 12
QMC_SEED = 20260927


def _validate_inputs(h, info, units, y, J, Jplan):
    h = np.asarray(h, dtype=float)
    info = np.asarray(info, dtype=float)
    units = np.asarray(units, dtype=float)
    y = np.asarray(y, dtype=float)
    if h.ndim != 2 or not h.shape[0] or not h.shape[1]:
        raise ValueError("h must have shape (n, K) with n,K > 0")
    n, k = h.shape
    if info.shape != (k,) or units.shape != (k,):
        raise ValueError("info and units must each have shape (K,)")
    if y.shape != (n,):
        raise ValueError("y must have shape (n,)")
    if not np.all(np.isfinite(h)) or not np.all(np.isfinite(y)):
        raise ValueError("h and y must be finite")
    if not np.all(np.isfinite(info)) or np.any(info <= 0):
        raise ValueError("info must be finite and positive")
    if not np.all(np.isfinite(units)) or np.any(units <= 0):
        raise ValueError("units must be finite and positive")
    j = np.asarray(J, dtype=float)
    if j.ndim == 0:
        j = np.full(n, float(j))
    if j.shape != (n,) or not np.all(np.isfinite(j)) or np.any(j <= 0):
        raise ValueError("J must be a positive scalar or shape-(n,) array")
    jp = float(Jplan)
    if not math.isfinite(jp) or jp <= 0:
        raise ValueError("Jplan must be finite and positive")
    return h, info, units, y, j, jp


def _power_nodes(k: int):
    if k <= 3:
        x, w = leggauss(PP_GL_ORDER)
        x, w = (x + 1.0) / 2.0, w / 2.0
        nodes = np.stack(np.meshgrid(*([x] * k), indexing="ij"), -1).reshape(-1, k)
        mass = np.prod(
            np.stack(np.meshgrid(*([w] * k), indexing="ij"), -1), axis=-1
        ).ravel()
        return nodes, np.log(mass)
    nodes = qmc.Sobol(k, scramble=True, seed=QMC_SEED).random_base2(PP_QMC_POWER)
    return nodes, np.full(len(nodes), -math.log(len(nodes)))


def _uip_nodes(info: np.ndarray, units: np.ndarray, jplan: float):
    subjects = info / units
    gamma = np.minimum(1.0, subjects / jplan)
    k = len(info)
    raw = qmc.Sobol(k + 1, scramble=True, seed=QMC_SEED + 1).random_base2(UIP_QMC_POWER)
    # Inverse-Gamma construction gives an exact Dirichlet transform of uniforms.
    g = gamma_distribution.ppf(raw[:, :k], a=gamma[None, :])
    weights = g / g.sum(axis=1, keepdims=True)
    mmax = min(jplan, float(subjects.sum()))
    borrowing = mmax * raw[:, k]
    precision = borrowing * (weights @ units)
    return weights, precision, np.full(len(raw), -math.log(len(raw)))


def _posterior_summary(
    prior_mean: np.ndarray,
    prior_precision: np.ndarray,
    prior_log_weight: np.ndarray,
    y: np.ndarray,
    J: np.ndarray,
):
    """Summarize a row-wise Normal-mixture prior after a Normal likelihood."""
    n, m = prior_mean.shape
    if prior_precision.ndim == 1:
        prior_precision = np.broadcast_to(prior_precision, (n, m))
    if prior_log_weight.ndim == 1:
        prior_log_weight = np.broadcast_to(prior_log_weight, (n, m))
    post_precision = prior_precision + J[:, None]
    post_var = 1.0 / post_precision
    post_mean = (prior_precision * prior_mean + J[:, None] * y[:, None]) * post_var
    pred_var = 1.0 / prior_precision + 1.0 / J[:, None]
    logw = prior_log_weight - 0.5 * (
        math.log(2.0 * math.pi)
        + np.log(pred_var)
        + (y[:, None] - prior_mean) ** 2 / pred_var
    )
    logw -= logsumexp(logw, axis=1, keepdims=True)
    w = np.exp(logw)
    mean = np.sum(w * post_mean, axis=1)
    variance = np.sum(w * (post_var + (post_mean - mean[:, None]) ** 2), axis=1)
    sd = np.sqrt(np.maximum(variance, 0.0))

    component_sd = np.sqrt(post_var)
    lo_bound = np.min(post_mean - 9.0 * component_sd, axis=1)
    hi_bound = np.max(post_mean + 9.0 * component_sd, axis=1)

    def quantile(probability: float):
        lo, hi = lo_bound.copy(), hi_bound.copy()
        # Moment-Normal initialization is close for these posteriors. A
        # bracketed Newton solve cuts the mixture-CDF sweeps from 34 to 10.
        x = np.clip(mean + float(norm.ppf(probability)) * sd, lo, hi)
        for _ in range(10):
            z = (x[:, None] - post_mean) / component_sd
            cdf = np.sum(w * ndtr(z), axis=1)
            pdf = np.sum(
                w * np.exp(-0.5 * z * z) / (math.sqrt(2.0 * math.pi) * component_sd),
                axis=1,
            )
            move = cdf < probability
            lo = np.where(move, x, lo)
            hi = np.where(move, hi, x)
            candidate = x - (cdf - probability) / np.maximum(pdf, np.finfo(float).tiny)
            candidate = np.where(np.isfinite(candidate), candidate, (lo + hi) / 2.0)
            # Limit an early tail-Newton jump without throwing it away for a
            # midpoint of the deliberately wide nine-sigma safety bracket.
            lower_step = np.maximum(lo, x - 2.0 * sd)
            upper_step = np.minimum(hi, x + 2.0 * sd)
            x = np.clip(candidate, lower_step, upper_step)
        return x

    return mean, sd, quantile(0.025), quantile(0.975)


def _chunk_size(component_count: int) -> int:
    if component_count >= 4096:
        return 32
    if component_count >= 1000:
        return 96
    return 512


def evaluate(h, info, units, y, J, Jplan, method):
    """Evaluate one frozen Gaussian comparator for a batch of datasets.

    Parameters follow the protocol notation: ``h`` is ``(n,K)``, ``info`` is
    total historical information ``J_k``, ``units`` is per-subject information
    ``I_Uk``, ``y`` is the current sufficient statistic, ``J`` is realized
    current information, and ``Jplan`` is planned current information (and the
    planned current subject count on the unit-information Gaussian scale).

    Returns a dict with shape-``(n,)`` arrays ``mean``, ``sd``, ``lo``, ``hi``.
    """
    h, info, units, y, J, Jplan = _validate_inputs(h, info, units, y, J, Jplan)
    name = str(method).strip().upper()
    aliases = {"RMAP": "rMAP", "CP": "CP", "UIP": "UIP", "PP": "PP", "NIP": "NIP"}
    if name not in aliases:
        raise ValueError(f"method must be one of {METHODS}")
    method = aliases[name]
    if method == "NIP":
        sd = 1.0 / np.sqrt(J)
        return {"mean": y.copy(), "sd": sd, "lo": y - Z975 * sd, "hi": y + Z975 * sd}

    k = h.shape[1]
    if method == "PP":
        nodes, base_logw = _power_nodes(k)
        precision = PP_BASE_PRECISION + nodes @ info
        components = len(nodes)
    elif method == "rMAP":
        x, qw = leggauss(RMAP_TAU_ORDER)
        p = 0.5 * (x + 1.0)
        scale = 0.5 * math.sqrt(float(np.sum(info / units) / np.sum(info)))
        tau = scale * math.sqrt(2.0) * erfinv(p)
        marginal_variance = 1.0 / info[None, :] + tau[:, None] ** 2
        tau_precision = 1.0 / marginal_variance
        tau_precision_sum = tau_precision.sum(axis=1)
        tau_variance = tau**2 + 1.0 / tau_precision_sum
        tau_constant = -0.5 * (
            (k - 1) * math.log(2.0 * math.pi)
            + np.log(marginal_variance).sum(axis=1)
            + np.log(tau_precision_sum)
        )
        base_logw = np.log(0.5 * qw)
        components = RMAP_TAU_ORDER + 1
    elif method == "CP":
        x, qw = leggauss(CP_ORDER)
        kstar = 0.5 * (CP_UPPER - CP_LOWER) * x + 0.5 * (CP_UPPER + CP_LOWER)
        reference_variance = float(np.sum(info / units) / np.sum(info))
        variance = 1.0 / np.sum(info) + reference_variance / kstar
        variance = np.r_[variance, 1.0 / np.sum(info) + reference_variance / CP_SPIKE]
        precision = 1.0 / variance
        base_logw = np.log(np.r_[CP_UNIFORM_WEIGHT * 0.5 * qw, CP_SPIKE_WEIGHT])
        components = CP_ORDER + 1
    else:
        uip_weights, precision, base_logw = _uip_nodes(info, units, Jplan)
        components = len(precision)

    output = {key: np.empty(h.shape[0]) for key in ("mean", "sd", "lo", "hi")}
    step = _chunk_size(components)
    for start in range(0, h.shape[0], step):
        stop = min(start + step, h.shape[0])
        part = h[start:stop]
        if method == "PP":
            prior_mean = (part * info) @ nodes.T / precision[None, :]
            prior_precision = precision
            logw = base_logw
        elif method == "rMAP":
            weighted = part @ tau_precision.T
            prior_mean = weighted / tau_precision_sum[None, :]
            quadratic = (part * part) @ tau_precision.T
            residual = quadratic - weighted * weighted / tau_precision_sum[None, :]
            map_logw = base_logw[None, :] + tau_constant[None, :] - 0.5 * residual
            map_logw -= logsumexp(map_logw, axis=1, keepdims=True)
            pooled = (part @ info) / np.sum(info)
            prior_mean = np.c_[prior_mean, pooled]
            prior_precision = np.r_[
                1.0 / tau_variance, 1.0 / (np.sum(info / units) / np.sum(info))
            ]
            logw = np.c_[
                map_logw + math.log(1.0 - RMAP_ROBUST_WEIGHT),
                np.full(stop - start, math.log(RMAP_ROBUST_WEIGHT)),
            ]
        elif method == "CP":
            pooled = (part @ info) / np.sum(info)
            prior_mean = np.broadcast_to(pooled[:, None], (stop - start, components))
            prior_precision = precision
            logw = base_logw
        else:
            prior_mean = part @ uip_weights.T
            prior_precision = precision
            logw = base_logw
        values = _posterior_summary(
            prior_mean,
            np.asarray(prior_precision),
            np.asarray(logw),
            y[start:stop],
            J[start:stop],
        )
        for key, value in zip(output, values, strict=True):
            output[key][start:stop] = value
    return output
