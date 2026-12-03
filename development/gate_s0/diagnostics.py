"""Gaussian latent-source diagnostics for the locked SB-U0R prior."""

from itertools import combinations
from math import comb

import numpy as np
from scipy.special import gammaincinv
from scipy.stats import qmc


def _integrate(h, info, y, j, jref, s2, power, seed):
    # One common quadrature net per cardinality. Enumerate all configurations;
    # each cardinality has probability 1/(K+1) under Beta(1,1).
    k = len(h)
    evidence, alpha_mass, adjusted_mass = 0.0, 0.0, 0.0
    source = np.zeros(k)
    slab = np.zeros(k)
    inv_j = 1 / j
    for m in range(k + 1):
        net = qmc.Sobol(m + 2, scramble=True, seed=seed + m).random_base2(power).T
        lambdas = gammaincinv(1.5, np.maximum(net[: m + 1], np.finfo(float).tiny)) / 1.5
        tg = 1 / jref + s2 * net[-1] ** 2 / lambdas[m]
        for pattern in combinations(range(k), m):
            idx = np.asarray(pattern, dtype=int)
            r = np.broadcast_to(info, (len(tg), k)).copy()
            r[:, idx] = 1 / (1 / info[idx] + s2 / lambdas[:m].T)
            total = r.sum(axis=1)
            q = r / total[:, None]
            center = q @ h
            variation = 1 / total + tg
            forecast_var = inv_j + variation
            alpha = inv_j / forecast_var
            log_density = 0.5 * (
                np.log(r).sum(axis=1)
                - np.log(total)
                - (r * (h - center[:, None]) ** 2).sum(axis=1)
                - np.log(forecast_var)
                - (y - center) ** 2 / forecast_var
            )
            # The shared log offset is data-independent across configurations.
            mass = np.exp(log_density - 0.5 * np.log(info).sum()) / (
                (k + 1) * comb(k, m) * len(tg)
            )
            weighted_alpha = mass * alpha
            evidence += mass.sum()
            alpha_mass += weighted_alpha.sum()
            adjusted_mass += weighted_alpha @ (center - y)
            source += weighted_alpha @ q
            slab[idx] += mass.sum()
    if not np.isfinite(evidence) or evidence <= 0:
        raise ArithmeticError("Gaussian diagnostic evidence could not be integrated")
    return (
        source / evidence,
        alpha_mass / evidence,
        y + adjusted_mass / evidence,
        slab / evidence,
    )


def gaussian_weights(history, j, y, *, power=12, seed=35119):
    """Numerically evaluate E[alpha*q_k | H,D] with separate convergence checks.

    history is the outcome-independent bound Q1 fit input. The Gaussian y and
    actual precision only enter the predictive reweighting of the latent state.
    """
    h, info = np.asarray(history.h, float), np.asarray(history.J, float)
    if len(h) > 8:
        raise ValueError("explicit Gaussian diagnostic supports at most eight sources")
    if not (np.isfinite(j) and j > 0 and np.isfinite(y)):
        raise ValueError("positive finite current information and finite mean required")
    jref = history.design.reference_information
    s2 = history.s_star**2
    low = _integrate(h, info, y, j, jref, s2, power - 1, seed)
    high = _integrate(h, info, y, j, jref, s2, power, seed)
    check = _integrate(h, info, y, j, jref, s2, power, seed + 109)
    w, alpha, independent_mean, slab = high
    weight_change = max(np.max(np.abs(candidate[0] - w)) for candidate in (low, check))
    mean_change = max(
        abs(candidate[2] - independent_mean) * np.sqrt(j) for candidate in (low, check)
    )
    reconstructed = y + w @ (h - y)
    tol_round = 2e-12 * max(1.0, abs(y), np.max(np.abs(h)))
    if (
        np.any(w < 0)
        or not alpha < jref / (j + jref)
        or abs(w.sum() - alpha) > 2e-12
        or abs(reconstructed - independent_mean) > tol_round
    ):
        raise ArithmeticError(
            "Gaussian source diagnostic violates an analytic identity"
        )
    return dict(
        source_weights=w,
        aggregate_weight=float(alpha),
        slab_probabilities=slab,
        diagnostic_mean=float(independent_mean),
        reconstructed_mean=float(reconstructed),
        weight_refinement=float(weight_change),
        mean_refinement_se=float(mean_change),
        strict_upper_bound=float(jref / (j + jref)),
        power=power,
        qualified=bool(weight_change <= 0.001 and mean_change <= 0.005),
    )
