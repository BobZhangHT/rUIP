"""Frozen Gaussian comparator surface for the resolution diagnostic.

The public :func:`evaluate` function is deliberately narrow.  It exposes the
archived NIP, V0, and rMAP laws, the historical canonical MEM implementation,
and a Gaussian-summary adaptation of Ohigashi et al.'s (2022) potential-bias
horseshoe model.  Numerical resolution changes approximation error only; it
is not a scientific tuning parameter.
"""

from __future__ import annotations

import math
import sys
from functools import cache
from pathlib import Path

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import erfinv, logsumexp, ndtr
from scipy.stats import norm, qmc

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from development.gatea import kernels as _v0_engine
from development.gatea import mem as _mem_engine

METHODS = ("NIP", "V0", "rMAP", "MEM", "HorseshoePB")
V0_DELTA = 0.25
RMAP_TAU_ORDER = 256
RMAP_ROBUST_WEIGHT = 0.20
HORSESHOE_QMC_POWER = 12
HORSESHOE_QMC_SEED = 2026113007
HORSESHOE_GLOBAL_SCALE = 1.0
HORSESHOE_LOCAL_SCALE = 1.0
MEM_PRIOR_INCLUSION = 0.5
COMPARATOR_PROVENANCE = {
    "NIP": "current Gaussian likelihood; flat Lebesgue prior",
    "V0": f"archived rUIP V0; delta={V0_DELTA:g}",
    "rMAP": (
        "archived canonical rMAP; HN(s_ref/2), robust_weight="
        f"{RMAP_ROBUST_WEIGHT:g}, tau_nodes={RMAP_TAU_ORDER}"
    ),
    "MEM": (
        "Kaizer et al. 2018, doi:10.1093/biostatistics/kxx031; "
        f"flat Lebesgue reference measure; inclusion={MEM_PRIOR_INCLUSION:g}"
    ),
    "HorseshoePB": (
        "Gaussian-summary adaptation of Ohigashi et al. 2022, "
        "doi:10.1177/09622802221090752; flat Lebesgue theta measure; "
        f"global/local half-Cauchy scales={HORSESHOE_GLOBAL_SCALE:g}/"
        f"{HORSESHOE_LOCAL_SCALE:g}; Sobol power={HORSESHOE_QMC_POWER}, "
        f"seed={HORSESHOE_QMC_SEED}"
    ),
}
_Z975 = float(norm.ppf(0.975))


def _validate(h, info, units, y, J, Jplan):
    h = np.asarray(h, dtype=np.float64)
    info = np.asarray(info, dtype=np.float64)
    units = np.asarray(units, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if h.ndim != 2 or h.shape[0] < 1 or h.shape[1] < 1:
        raise ValueError("h must have shape (n, K), with n,K >= 1")
    n, k = h.shape
    if info.shape != (k,) or units.shape != (k,):
        raise ValueError(f"info and units must each have shape ({k},)")
    if y.shape != (n,):
        raise ValueError(f"y must have shape ({n},)")
    for name, value in (("h", h), ("info", info), ("units", units), ("y", y)):
        if not np.all(np.isfinite(value)):
            raise ValueError(f"{name} must be finite")
    if np.any(info <= 0.0) or np.any(units <= 0.0):
        raise ValueError("info and units must be positive")

    current_info = np.asarray(J, dtype=np.float64)
    if current_info.ndim == 0:
        current_info = np.full(n, float(current_info))
    if (
        current_info.shape != (n,)
        or np.any(current_info <= 0.0)
        or not np.all(np.isfinite(current_info))
    ):
        raise ValueError("J must be a positive finite scalar or shape-(n,) array")

    planned_info = np.asarray(Jplan, dtype=np.float64)
    if planned_info.ndim == 0:
        planned_info = np.full(n, float(planned_info))
    if (
        planned_info.shape != (n,)
        or np.any(planned_info <= 0.0)
        or not np.all(np.isfinite(planned_info))
    ):
        raise ValueError("Jplan must be a positive finite scalar or shape-(n,) array")
    return h, info, units, y, current_info, planned_info


def _mixture_summary(log_weight, component_mean, component_variance):
    """Return moments and equal-tail quantiles of row-wise Normal mixtures."""

    log_weight = log_weight - logsumexp(log_weight, axis=1, keepdims=True)
    weight = np.exp(log_weight)
    component_sd = np.sqrt(component_variance)
    mean = np.sum(weight * component_mean, axis=1)
    variance = np.sum(
        weight * (component_variance + (component_mean - mean[:, None]) ** 2),
        axis=1,
    )
    sd = np.sqrt(np.maximum(variance, 0.0))

    def quantile(probability):
        # This bracket and bisection are the stable-CDF rule used by
        # development/gatea_framework/rmap_reference.py.  Unlike the archived
        # Newton approximation, every update preserves a valid CDF bracket.
        lower = np.min(component_mean - 12.0 * component_sd, axis=1)
        upper = np.max(component_mean + 12.0 * component_sd, axis=1)
        estimate = np.clip(mean + norm.ppf(probability) * sd, lower, upper)
        for _ in range(12):
            z = (estimate[:, None] - component_mean) / component_sd
            cdf = np.sum(weight * ndtr(z), axis=1)
            density = np.sum(
                weight
                * np.exp(-0.5 * z * z)
                / (math.sqrt(2.0 * math.pi) * component_sd),
                axis=1,
            )
            move = cdf < probability
            lower = np.where(move, estimate, lower)
            upper = np.where(move, upper, estimate)
            proposal = estimate - (cdf - probability) / np.maximum(
                density, np.finfo(np.float64).tiny
            )
            unsafe = (
                (~np.isfinite(proposal)) | (proposal <= lower) | (proposal >= upper)
            )
            estimate = np.where(unsafe, 0.5 * (lower + upper), proposal)
        # Fixed bisection cleanup makes the endpoint deterministic even when a
        # Newton proposal repeatedly falls back in an extreme mixture tail.
        for _ in range(24):
            middle = 0.5 * (lower + upper)
            cdf = np.sum(
                weight * ndtr((middle[:, None] - component_mean) / component_sd),
                axis=1,
            )
            move = cdf < probability
            lower = np.where(move, middle, lower)
            upper = np.where(move, upper, middle)
        return 0.5 * (lower + upper)

    return {"mean": mean, "sd": sd, "lo": quantile(0.025), "hi": quantile(0.975)}


def _rmap(h, info, units, y, current_info, batch_size):
    """Archived canonical rMAP law with monotone mixture-CDF inversion."""

    x, quadrature_weight = leggauss(RMAP_TAU_ORDER)
    probability = 0.5 * (x + 1.0)
    unit_variance = float(np.sum(info / units) / np.sum(info))
    scale = 0.5 * math.sqrt(unit_variance)
    tau = scale * math.sqrt(2.0) * erfinv(probability)
    study_variance = 1.0 / info[None, :] + tau[:, None] ** 2
    study_precision = 1.0 / study_variance
    total_precision = study_precision.sum(axis=1)
    predictive_variance = tau**2 + 1.0 / total_precision
    log_constant = -0.5 * (np.log(study_variance).sum(axis=1) + np.log(total_precision))
    base_log_weight = np.log(0.5 * quadrature_weight)

    output = {key: np.empty(len(y)) for key in ("mean", "sd", "lo", "hi")}
    for start in range(0, len(y), batch_size):
        stop = min(start + batch_size, len(y))
        part = h[start:stop]
        weighted = part @ study_precision.T
        map_mean = weighted / total_precision[None, :]
        residual = (
            part * part
        ) @ study_precision.T - weighted * weighted / total_precision[None, :]
        map_log_weight = (
            base_log_weight[None, :] + log_constant[None, :] - 0.5 * residual
        )
        map_log_weight -= logsumexp(map_log_weight, axis=1, keepdims=True)

        prior_mean = np.c_[map_mean, part @ info / np.sum(info)]
        prior_variance = np.r_[predictive_variance, unit_variance]
        prior_log_weight = np.c_[
            map_log_weight + math.log1p(-RMAP_ROBUST_WEIGHT),
            np.full(stop - start, math.log(RMAP_ROBUST_WEIGHT)),
        ]
        j = current_info[start:stop, None]
        post_variance = 1.0 / (j + 1.0 / prior_variance[None, :])
        post_mean = post_variance * (
            j * y[start:stop, None] + prior_mean / prior_variance[None, :]
        )
        predictive = prior_variance[None, :] + 1.0 / j
        log_weight = prior_log_weight - 0.5 * (
            np.log(predictive) + (y[start:stop, None] - prior_mean) ** 2 / predictive
        )
        values = _mixture_summary(log_weight, post_mean, post_variance)
        for key in output:
            output[key][start:stop] = values[key]
    return output


@cache
def _horseshoe_nodes(k, power):
    """Fixed Sobol integration nodes for half-Cauchy(0,1) scale angles."""

    if power < 8 or power > 18:
        raise ValueError("horseshoe_qmc_power must be between 8 and 18")
    uniform = qmc.Sobol(k + 1, scramble=True, seed=HORSESHOE_QMC_SEED).random_base2(
        power
    )
    # If A is Uniform(0, pi/2), tan(A) is half-Cauchy(0,1).  Integrating in A
    # avoids explicit heavy-tail importance weights and endpoint singularities.
    scales = np.tan(0.5 * math.pi * uniform)
    scales.setflags(write=False)
    return scales


def _horseshoe_pb(h, info, y, current_info, batch_size, power):
    """Gaussian-summary adaptation of Ohigashi et al.'s potential-bias HS."""

    nodes = _horseshoe_nodes(h.shape[1], power)
    tau2 = nodes[:, 0] ** 2
    lambda2 = nodes[:, 1:] ** 2
    # h_k = theta + beta_k + noise_k, beta_k ~ N(0, tau^2 lambda_k^2).
    historical_variance = 1.0 / info[None, :] + tau2[:, None] * lambda2
    historical_precision = 1.0 / historical_variance
    historical_log_det = np.log(historical_variance).sum(axis=1)

    output = {key: np.empty(len(y)) for key in ("mean", "sd", "lo", "hi")}
    for start in range(0, len(y), batch_size):
        stop = min(start + batch_size, len(y))
        part = h[start:stop]
        j = current_info[start:stop, None]
        precision = j + historical_precision.sum(axis=1)[None, :]
        weighted = j * y[start:stop, None] + part @ historical_precision.T
        post_mean = weighted / precision
        post_variance = 1.0 / precision
        residual = (
            j * (y[start:stop, None] - post_mean) ** 2
            + (part * part) @ historical_precision.T
            - 2.0 * post_mean * (part @ historical_precision.T)
            + post_mean * post_mean * historical_precision.sum(axis=1)[None, :]
        )
        # Integrate theta with respect to a flat Lebesgue measure.  Terms
        # constant over the scale states cancel in posterior normalization.
        log_weight = -0.5 * (historical_log_det[None, :] + np.log(precision) + residual)
        values = _mixture_summary(log_weight, post_mean, post_variance)
        for key in output:
            output[key][start:stop] = values[key]
    return output


def evaluate(
    h,
    info,
    units,
    y,
    J,
    Jplan,
    method,
    *,
    batch_size=32,
    horseshoe_qmc_power=HORSESHOE_QMC_POWER,
):
    """Evaluate one fixed Gaussian comparator for a batch of observations.

    ``h`` has shape ``(n,K)``; ``info`` and ``units`` have shape ``(K,)``;
    ``y`` has shape ``(n,)``. ``J`` and ``Jplan`` may be positive scalars or
    shape-``(n,)`` arrays.  Every method returns shape-``(n,)`` arrays named
    ``mean``, ``sd``, ``lo``, and ``hi``.
    """

    if not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    h, info, units, y, current_info, planned_info = _validate(
        h, info, units, y, J, Jplan
    )
    aliases = {name.upper(): name for name in METHODS}
    key = str(method).strip().upper()
    if key not in aliases:
        raise ValueError(f"method must be one of {METHODS}")
    method = aliases[key]

    if method == "NIP":
        sd = 1.0 / np.sqrt(current_info)
        return {
            "mean": y.copy(),
            "sd": sd,
            "lo": y - _Z975 * sd,
            "hi": y + _Z975 * sd,
        }
    if method == "V0":
        result = _v0_engine.evaluate(
            h,
            info,
            units,
            y,
            current_info,
            planned_info,
            "V0",
            delta=V0_DELTA,
            batch_size=batch_size,
        )
        return {name: result[name] for name in ("mean", "sd", "lo", "hi")}
    if method == "rMAP":
        return _rmap(h, info, units, y, current_info, batch_size)
    if method == "MEM":
        # The unchanged historical function accepts scalar current information.
        # Grouping equal values adds batched-J support without changing its law.
        output = {name: np.empty(len(y)) for name in ("mean", "sd", "lo", "hi")}
        for value in np.unique(current_info):
            index = np.flatnonzero(current_info == value)
            part = _mem_engine.evaluate(
                h[index], info, units, y[index], float(value), float(value), "MEM"
            )
            for name in output:
                output[name][index] = part[name]
        return output
    return _horseshoe_pb(h, info, y, current_info, batch_size, int(horseshoe_qmc_power))
