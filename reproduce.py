"""Reproduce the simulation and clinical analyses for the rUIP manuscript."""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import time
from dataclasses import dataclass
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import numpy as np
from scipy.integrate import cumulative_trapezoid, quad, trapezoid
from scipy.optimize import bisect
from scipy.signal import fftconvolve
from scipy.special import betaincinv, digamma, expit, logit, logsumexp, ndtr, ndtri
from scipy.stats import beta, binom
from scipy.stats import t as student_t

from methods import (
    RUIP,
    CurrentData,
    HistoricalData,
    calibrate_rmap_weight,
    commensurate_prior_density,
    cox_failure_risks,
    cox_history_summary,
    cox_loglik_batch,
    cox_mle_batch,
    elir_ess,
    gaussian_posterior_batch,
    gaussian_source_weights,
    hs_pb_prior_density,
    match_mem_prior_exch_by_elir_ess,
    match_rmap_weight_by_elir_ess,
    match_trmap_weight_by_elir_ess,
    mem_posterior_gaussian_enumerated,
    mem_prior_density,
    mem_two_arm_superiority_batch,
    posterior_batch,
    pp_prior_density,
    prior_density_on_grid,
    resolve_backend,
    rmap_prior_density,
    ruip_local_prior_density,
    sharp_elir_bound,
    t_rmap_prior_density,
    two_arm_superiority_batch,
    uip_prior_density,
    weighted_median_unit_information,
)

_Z975 = 1.959963984540054
_DEFAULT_PI0 = 0.5
_DEFAULT_NU = 3.0
_DEFAULT_KAPPA = 5.0
_DEFAULT_BORROWING = ("rMAP", "CP_cal", "MEM", "HS_PB", "UIP", "PP")
_DEFAULT_BENCHMARKS = ("NIP", "rUIP", *_DEFAULT_BORROWING)
_B6_ADDITIONS = ("CP_active", "MEM", "HS_PB")
_B8_RANDOM_ADDITIONS = ("CP_cal", "MEM", "HS_PB", "PP")
_RCT_DESIGNS = (
    ("Small control (n_C=10, n_A=20)", 10, 20, 0.90),
    ("Moderate control (n_C=20, n_A=40)", 20, 40, 0.65),
)
_RCT_DRIFTS = (
    -3,
    -2,
    -1.5,
    -1.2,
    -0.9,
    -0.6,
    -0.45,
    -0.3,
    -0.15,
    0,
    0.15,
    0.3,
    0.45,
    0.6,
    0.9,
    1.2,
    1.5,
    2,
    3,
)


def _canonical_grid(h, J, n, n_D=None, *, half_width_s_star=15.0, max_nodes=12001):
    h_arr = np.asarray(h, dtype=np.float64)
    J_arr = np.asarray(J, dtype=np.float64)
    n_arr = np.asarray(n, dtype=np.float64)
    I_star = weighted_median_unit_information(J_arr, n_arr)
    s_star = I_star**-0.5
    center = float(np.sum(J_arr * h_arr) / np.sum(J_arr))
    radius = half_width_s_star * s_star
    narrow_sd = float(np.sum(J_arr) ** -0.5)
    if n_D is not None:
        narrow_sd = min(narrow_sd, float((float(n_D) * I_star) ** -0.5))
    target_step = max(radius / (0.5 * max_nodes), min(narrow_sd / 5.0, s_star / 120.0))
    n_grid = int(np.clip(np.ceil(2.0 * radius / target_step) + 1, 3001, max_nodes))
    return np.linspace(center - radius, center + radius, n_grid)


def _ruip_density(
    h,
    J,
    n,
    n_D,
    grid,
    *,
    pi0=_DEFAULT_PI0,
    nu=_DEFAULT_NU,
    kappa=_DEFAULT_KAPPA,
    backend="auto",
):
    return prior_density_on_grid(
        h,
        J,
        n,
        n_D,
        grid,
        pi0=pi0,
        nu=nu,
        kappa=kappa,
        floor_mult=1.0,
        backend=backend,
    )


def _matched_values(h, J, n, n_D, grid, I_D, backend):
    target = elir_ess(
        grid, _ruip_density(h, J, n, n_D, grid, backend=backend), I_D, backend=backend
    )
    w_rmap = match_rmap_weight_by_elir_ess(h, J, n, grid, target, I_D, backend=backend)
    p_mem = match_mem_prior_exch_by_elir_ess(
        h, J, n, grid, target, I_D, backend=backend
    )
    return target, w_rmap, p_mem


def _base_prior_map(h, J, n, n_D, grid, I_D, backend):
    target, w_match, p_mem = _matched_values(h, J, n, n_D, grid, I_D, backend)
    priors = {
        "rUIP": _ruip_density(h, J, n, n_D, grid, backend=backend),
        "rMAP": rmap_prior_density(h, J, n, grid, w_map=0.8),
        "rMAP_matched": rmap_prior_density(h, J, n, grid, w_map=w_match),
        "CP_cal": commensurate_prior_density(h, J, n, grid, p_spike=0.5),
        "UIP": uip_prior_density(h, J, n, n_D, grid, n_draws=512),
        "MEM": mem_prior_density(h, J, n, grid, backend=backend),
        "MEM_matched": mem_prior_density(
            h, J, n, grid, prior_exch=p_mem, backend=backend
        ),
        "HS_PB": hs_pb_prior_density(h, J, n, grid, backend=backend),
        "rUIP_local": ruip_local_prior_density(h, J, n, grid, backend=backend),
    }
    return priors, target, w_match, p_mem


def _density_summary(grid, density, y, J_cur, nip_width, backend, *, ess):
    mu, _, lo, hi = gaussian_posterior_batch(
        grid, density, np.array([y]), J_cur, backend=backend
    )
    lp = np.log(np.maximum(density, 1e-300)) - 0.5 * J_cur * (y - grid) ** 2
    lp -= np.max(lp)
    post = np.exp(lp)
    post /= float(trapezoid(post, grid))
    cdf = cumulative_trapezoid(post, grid, initial=0.0)
    cdf /= cdf[-1]
    return {
        "mean": round(float(mu[0]), 3),
        "median": round(float(np.interp(0.5, cdf, grid)), 3),
        "lower": round(float(lo[0]), 3),
        "upper": round(float(hi[0]), 3),
        "width_ratio": round(float(hi[0] - lo[0]) / nip_width, 3),
        "elir_ess": round(ess, 2),
    }


def _borrowing_probabilities(fitted):
    return {
        "global_conflict_probability": round(float(fitted.global_conflict_prob_), 3),
        "slab_probabilities": [
            round(float(x), 3) for x in fitted.local_conflict_probs_
        ],
    }


# Planned enrollment, legacy ELIR denominator, realized enrollment and
# observed likelihood precision. The UC denominator uses the observed rate.
_UC_RATE = 7 / 174
_UC_UNIT = _UC_RATE * (1 - _UC_RATE)
_CLINICAL_DESIGNS = {
    "CCT-004": (320, 1.0 / 320, 294, 1.0),
    "U-ACCOMPLISH": (154, _UC_UNIT, 174, 174 * _UC_UNIT),
    "BCIRG006": (2100, 0.013733, 2147, 2100 * 0.013733),
}
_CLINICAL_ESS_KEYS = (
    "design_I_D",
    "design_ess_bound",
    "design_rUIP_ess",
    "realized_I_D",
    "realized_ess_bound",
    "realized_rUIP_ess",
    "realized_prior_ess",
)


def _clinical_ess_fields(trial, I_star, ess, *, ruip_key="rUIP"):
    """Express the same prior information against two per-participant denominators."""
    n_D, original_unit, n_obs, J0 = _CLINICAL_DESIGNS[trial]
    realized_unit = J0 / n_obs
    information = {method: value * original_unit for method, value in ess.items()}
    realized_ess = {
        method: value / realized_unit for method, value in information.items()
    }
    realized_ess["rUIP"] = realized_ess[ruip_key]
    return {
        "design_I_D": I_star,
        "design_ess_bound": sharp_elir_bound(I_star, I_star, n_D),
        "design_rUIP_ess": information[ruip_key] / I_star,
        "realized_I_D": realized_unit,
        "realized_ess_bound": sharp_elir_bound(I_star, realized_unit, n_D),
        "realized_rUIP_ess": information[ruip_key] / realized_unit,
        "realized_prior_ess": realized_ess,
    }


def _observed_clinical_histories():
    """Historical estimates, total information and sample sizes for each trial."""
    return {
        "CCT-004": (
            np.array([-7.09, -2.75, -3.64, -6.70, -2.40]),
            np.array([1.08, 1.21, 1.16, 0.88, 1.04]) ** -2,
            np.array([255.0, 241.0, 261.0, 346.0, 266.0]),
        ),
        "U-ACCOMPLISH": (
            np.array([math.log(7.5 / 147.5), math.log(0.5 / 46.5)]),
            np.array(
                [154 * (7.5 / 155) * (147.5 / 155), 46 * (0.5 / 47) * (46.5 / 47)]
            ),
            np.array([154.0, 46.0]),
        ),
        "BCIRG006": (
            np.log([0.67, 0.66]),
            np.array(
                [
                    (math.log(0.93 / 0.48) / 3.92) ** -2,
                    (math.log(0.91 / 0.47) / 3.92) ** -2,
                ]
            ),
            np.array([3676.0, 3401.0]),
        ),
    }


def evaluate_elir_ess_suite(*, backend="auto", clinical_only=False):
    """Block 1: exact marginal-prior ELIR ESS in eight canonical regimes."""
    active_backend = resolve_backend(backend)
    cases = [
        (
            "Gaussian standard (n_D=10)",
            [0, 0, 0],
            [120, 80, 50],
            [120, 80, 50],
            10,
            1.0,
        ),
        (
            "Gaussian standard (n_D=20)",
            [0, 0, 0],
            [120, 80, 50],
            [120, 80, 50],
            20,
            1.0,
        ),
        (
            "Gaussian standard (n_D=100)",
            [0, 0, 0],
            [120, 80, 50],
            [120, 80, 50],
            100,
            1.0,
        ),
        (
            "Gaussian high-prec (n_D=100)",
            [0, 0, 0],
            [300, 50, 80],
            [300, 50, 80],
            100,
            1.0,
        ),
        (
            "Gaussian local outlier (n_D=100)",
            [0.75, 0, 0],
            [120, 80, 50],
            [120, 80, 50],
            100,
            1.0,
        ),
    ]
    case_labels = {
        "CCT-004": "Depression CCT-004 (n_D=320)",
        "U-ACCOMPLISH": "Ulcerative colitis U-ACCOMPLISH (n_D=154)",
        "BCIRG006": "Breast cancer BCIRG 006 (n_D=2100)",
    }
    cases = [] if clinical_only else [(None, *case) for case in cases]
    for trial, (h, J, n) in _observed_clinical_histories().items():
        n_D, I_D, _, _ = _CLINICAL_DESIGNS[trial]
        cases.append((trial, case_labels[trial], h, J, n, n_D, I_D))

    rows = []
    for trial, label, h, J, n, n_D, I_D in cases:
        h, J, n = (np.asarray(x, dtype=np.float64) for x in (h, J, n))
        I_star = weighted_median_unit_information(J, n)
        grid = _canonical_grid(h, J, n, n_D)
        priors, target, w_match, p_mem = _base_prior_map(
            h, J, n, n_D, grid, I_D, active_backend
        )
        uniform_bound = float(n_D) * I_star / I_D
        sharp_bound = sharp_elir_bound(I_star, I_D, n_D)
        row = {
            "case": label,
            "n_D": n_D,
            "I_star": round(I_star, 6),
            "I_D": round(float(I_D), 6),
            "uniform_bound": uniform_bound,
            "sharp_bound": sharp_bound,
            "uniform_elir_upper_bound": round(uniform_bound, 2),
            "sharp_elir_upper_bound": round(sharp_bound, 2),
            "matched_rmap_w": round(w_match, 4),
            "matched_mem_prior_exch": round(p_mem, 4),
        }
        ess = {
            name: elir_ess(grid, density, I_D, backend=active_backend)
            for name, density in priors.items()
        }
        row.update({name: round(value, 2) for name, value in ess.items()})
        if trial is not None:
            row.update(_clinical_ess_fields(trial, I_star, ess))
        if not 0 < target < sharp_bound < uniform_bound:
            raise RuntimeError(f"sharp ELIR ESS bound violated: {row}")
        if abs(row["rUIP"] - round(target, 2)) > 1e-8:
            raise RuntimeError(f"rUIP target bookkeeping mismatch: {row}")
        rows.append(row)
    return rows


def _calibrated_t_weight(h, J, n, grid, target, I_D, backend):
    # The original study used a root tolerance of 0.0001. Keep those fitted
    # weights for paired comparisons and verify with the estimator calibrator.
    weight = match_trmap_weight_by_elir_ess(
        h, J, n, grid, target, I_D, df=3.0, backend=backend
    )
    check = calibrate_rmap_weight(
        h, J, n, grid, target, I_D, vague_df=3.0, backend=backend
    )
    if abs(weight - check) > 0.00005:
        raise RuntimeError(f"Student-t rMAP calibration disagreed: {weight} vs {check}")
    return weight


def evaluate_rct_operating_characteristics(
    *, n_sim=5000, seed=20261209, backend="auto", only_matched_t=False, only_pp=False
):
    """Block 2: two-arm RCT Type-I error and power under global and local drift."""
    active_backend = resolve_backend(backend)
    rng = np.random.default_rng(seed)
    h0 = np.zeros(3)
    n_hist = np.array([60.0, 40.0, 30.0])
    J_hist = n_hist.copy()
    methods = (
        "NIP",
        "rUIP",
        "rUIP_pi35",
        "rUIP_pi80",
        "rMAP",
        "rMAP_w50",
        "rMAP_matched",
        "t_rMAP_matched",
        "CP_cal",
        "UIP",
        "MEM",
        "MEM_matched",
        "HS_PB",
        "rUIP_local",
    )
    if only_matched_t:
        methods = ("t_rMAP_matched",)
    if only_pp:
        methods = ("PP",)
    full = not (only_matched_t or only_pp)
    results = {}
    for name, n_C, n_A, delta_alt in _RCT_DESIGNS:
        cfg = {"name": name, "n_C": n_C, "n_A": n_A, "delta_alt": delta_alt}
        grid = np.linspace(-9.0, 9.0, 1801)
        verify_grid = np.linspace(-9.0, 9.0, 3601)
        if only_pp:
            agree_priors = {"PP": pp_prior_density(h0, J_hist, n_hist, grid)}
        elif only_matched_t:
            target = elir_ess(
                grid,
                _ruip_density(h0, J_hist, n_hist, n_C, grid, backend=active_backend),
                1.0,
                backend=active_backend,
            )
        else:
            target, w_match, p_mem = _matched_values(
                h0, J_hist, n_hist, n_C, grid, 1.0, active_backend
            )

        def matched_t_prior(h_vec):
            return t_rmap_prior_density(h_vec, J_hist, n_hist, grid, w_map=w_t, df=3.0)

        if not only_pp:
            w_t = _calibrated_t_weight(
                h0, J_hist, n_hist, grid, target, 1.0, active_backend
            )
            agree_priors = {"t_rMAP_matched": matched_t_prior(h0)}

        if full:
            agree_priors.update(
                {
                    "rUIP": _ruip_density(
                        h0, J_hist, n_hist, n_C, grid, backend=active_backend
                    ),
                    "rUIP_pi35": _ruip_density(
                        h0, J_hist, n_hist, n_C, grid, pi0=0.35, backend=active_backend
                    ),
                    "rUIP_pi80": _ruip_density(
                        h0, J_hist, n_hist, n_C, grid, pi0=0.80, backend=active_backend
                    ),
                    "rMAP": rmap_prior_density(h0, J_hist, n_hist, grid, w_map=0.8),
                    "rMAP_w50": rmap_prior_density(h0, J_hist, n_hist, grid, w_map=0.5),
                    "rMAP_matched": rmap_prior_density(
                        h0, J_hist, n_hist, grid, w_map=w_match
                    ),
                    "CP_cal": commensurate_prior_density(
                        h0, J_hist, n_hist, grid, p_spike=0.5
                    ),
                    "UIP": uip_prior_density(
                        h0, J_hist, n_hist, n_C, grid, n_draws=512
                    ),
                    "MEM": mem_prior_density(
                        h0, J_hist, n_hist, grid, backend=active_backend
                    ),
                    "MEM_matched": mem_prior_density(
                        h0,
                        J_hist,
                        n_hist,
                        grid,
                        prior_exch=p_mem,
                        backend=active_backend,
                    ),
                    "HS_PB": hs_pb_prior_density(
                        h0, J_hist, n_hist, grid, backend=active_backend
                    ),
                    "rUIP_local": ruip_local_prior_density(
                        h0, J_hist, n_hist, grid, backend=active_backend
                    ),
                }
            )
        elir_at_0 = {"NIP": 0.0}
        elir_at_0.update(
            {
                name: round(elir_ess(grid, density, 1.0, backend=active_backend), 2)
                for name, density in agree_priors.items()
            }
        )
        z_C, z_A = rng.standard_normal((2, n_sim))
        y_C = z_C / math.sqrt(n_C)
        y_A_null = z_A / math.sqrt(n_A)
        y_A_alt = cfg["delta_alt"] + z_A / math.sqrt(n_A)
        se_diff = math.sqrt(1.0 / n_C + 1.0 / n_A)

        # The current likelihood and superiority integrand are common to all
        # priors. Integrate the signed difference from the decision threshold.
        control_mass = np.exp(-0.5 * n_C * (grid[:, None] - y_C) ** 2)
        control_mass[[0, -1], :] *= 0.5
        signed_null = ndtr(math.sqrt(n_A) * (y_A_null - grid[:, None])) - 0.975
        signed_alt = ndtr(math.sqrt(n_A) * (y_A_alt - grid[:, None])) - 0.975
        signed_null *= control_mass
        signed_alt *= control_mass
        del control_mass

        def evaluate_history(h_vec):
            priors = (
                {"PP": pp_prior_density(h_vec, J_hist, n_hist, grid)}
                if only_pp
                else {"t_rMAP_matched": matched_t_prior(h_vec)}
            )
            t1, power = {}, {}
            if full:
                priors.update(
                    {
                        "rUIP": _ruip_density(
                            h_vec, J_hist, n_hist, n_C, grid, backend=active_backend
                        ),
                        "rUIP_pi35": _ruip_density(
                            h_vec,
                            J_hist,
                            n_hist,
                            n_C,
                            grid,
                            pi0=0.35,
                            backend=active_backend,
                        ),
                        "rUIP_pi80": _ruip_density(
                            h_vec,
                            J_hist,
                            n_hist,
                            n_C,
                            grid,
                            pi0=0.80,
                            backend=active_backend,
                        ),
                        "rMAP": rmap_prior_density(
                            h_vec, J_hist, n_hist, grid, w_map=0.8
                        ),
                        "rMAP_w50": rmap_prior_density(
                            h_vec, J_hist, n_hist, grid, w_map=0.5
                        ),
                        "rMAP_matched": rmap_prior_density(
                            h_vec, J_hist, n_hist, grid, w_map=w_match
                        ),
                        "CP_cal": commensurate_prior_density(
                            h_vec, J_hist, n_hist, grid, p_spike=0.5
                        ),
                        "UIP": uip_prior_density(
                            h_vec, J_hist, n_hist, n_C, grid, n_draws=256
                        ),
                        "HS_PB": hs_pb_prior_density(
                            h_vec, J_hist, n_hist, grid, backend=active_backend
                        ),
                        "rUIP_local": ruip_local_prior_density(
                            h_vec, J_hist, n_hist, grid, backend=active_backend
                        ),
                    }
                )
            if full or only_pp:
                t1 = {
                    "NIP": round(
                        float(np.mean(ndtr((y_A_null - y_C) / se_diff) > 0.975)), 4
                    )
                }
                power = {
                    "NIP": round(
                        float(np.mean(ndtr((y_A_alt - y_C) / se_diff) > 0.975)), 4
                    )
                }
            densities = np.stack(list(priors.values()))
            null_rates = np.mean(densities @ signed_null > 0, axis=1)
            alt_rates = np.mean(densities @ signed_alt > 0, axis=1)
            t1.update(
                {
                    name: round(float(rate), 4)
                    for name, rate in zip(priors, null_rates, strict=True)
                }
            )
            power.update(
                {
                    name: round(float(rate), 4)
                    for name, rate in zip(priors, alt_rates, strict=True)
                }
            )
            if full:
                for name, prior_exch in (("MEM", 0.5), ("MEM_matched", p_mem)):
                    p0 = mem_two_arm_superiority_batch(
                        h_vec,
                        J_hist,
                        n_hist,
                        y_C,
                        n_C,
                        y_A_null,
                        n_A,
                        prior_exch=prior_exch,
                        backend=active_backend,
                    )
                    p1 = mem_two_arm_superiority_batch(
                        h_vec,
                        J_hist,
                        n_hist,
                        y_C,
                        n_C,
                        y_A_alt,
                        n_A,
                        prior_exch=prior_exch,
                        backend=active_backend,
                    )
                    t1[name] = round(float(np.mean(p0 > 0.975)), 4)
                    power[name] = round(float(np.mean(p1 > 0.975)), 4)
            return t1, power

        if full:
            fine_target = elir_ess(
                verify_grid,
                _ruip_density(
                    h0, J_hist, n_hist, n_C, verify_grid, backend=active_backend
                ),
                1.0,
                backend=active_backend,
            )
            verify_count = min(256, n_sim)
            probability_delta = 0.0
            decision_changes = 0
            for h_check in (h0, np.full(3, -2.0), np.array([1.0, 0.25, 0.25])):
                for build_prior in (
                    lambda g: _ruip_density(
                        h_check, J_hist, n_hist, n_C, g, backend=active_backend
                    ),
                    lambda g: hs_pb_prior_density(
                        h_check, J_hist, n_hist, g, backend=active_backend
                    ),
                ):
                    coarse, fine = build_prior(grid), build_prior(verify_grid)
                    for ya in (y_A_null, y_A_alt):
                        values = [
                            two_arm_superiority_batch(
                                g,
                                p,
                                y_C[:verify_count],
                                n_C,
                                ya[:verify_count],
                                n_A,
                                backend=active_backend,
                            )
                            for g, p in ((grid, coarse), (verify_grid, fine))
                        ]
                        probability_delta = max(
                            probability_delta,
                            float(np.max(np.abs(values[1] - values[0]))),
                        )
                        decision_changes += int(
                            np.count_nonzero((values[0] > 0.975) != (values[1] > 0.975))
                        )

        drift_rows = []
        for drift in _RCT_DRIFTS:
            t1, power = evaluate_history(np.full(3, drift, dtype=float))
            drift_rows.append({"delta_G": drift, "type1": t1, "power": power})
        extra_rows = []
        for label, h_vec in (
            ("Local conflict (h1=-0.75)", np.array([-0.75, 0, 0])),
            ("Local conflict (h1=+0.75)", np.array([0.75, 0, 0])),
            ("Joint same-sign (dg=-0.25, d1=-0.75)", np.array([-1, -0.25, -0.25])),
        ):
            t1, power = evaluate_history(h_vec)
            extra_rows.append({"scenario": label, "type1": t1, "power": power})
        summary = {}
        for method in methods:
            at_zero = next(row for row in drift_rows if row["delta_G"] == 0)
            peak = max(drift_rows, key=lambda row: row["type1"][method])
            trough = min(drift_rows, key=lambda row: row["power"][method])
            summary[method] = {
                "elir_ess_at_0": elir_at_0[method],
                "t1_at_0": at_zero["type1"][method],
                "peak_t1": peak["type1"][method],
                "peak_t1_drift": peak["delta_G"],
                "power_at_0": at_zero["power"][method],
                "min_power": trough["power"][method],
                "min_power_drift": trough["delta_G"],
            }
        results[cfg["name"]] = {
            "config": cfg,
            "n_sim": n_sim,
            "seed": seed,
            "elir_ess_at_0": {m: elir_at_0[m] for m in methods},
            "drift_grid": drift_rows,
            "extra_conflicts": extra_rows,
            "summary": summary,
        }
        if not only_pp:
            results[name].update(
                matched_trmap_w=round(w_t, 4), matched_trmap_weight=w_t
            )
        if full:
            results[name].update(
                {
                    "matched_rmap_w": round(w_match, 4),
                    "matched_mem_prior_exch": round(p_mem, 4),
                    "grid_verification": {
                        "nodes": [len(grid), len(verify_grid)],
                        "rUIP_elir_abs_diff": round(abs(target - fine_target), 5),
                        "replicates_per_check": verify_count,
                        "max_probability_abs_diff": probability_delta,
                        "decision_changes": decision_changes,
                    },
                }
            )
    return results


def evaluate_fair_comparators(
    *, n_rep=2000, seed=20261210, backend="auto", only_pp_uip=False
):
    """Block 3: matched-ESS single-parameter comparison at J=10 and J=100."""
    active_backend = resolve_backend(backend)
    rng = np.random.default_rng(seed)
    J_hist = np.array([120.0, 80.0, 50.0])
    n_hist = J_hist.copy()
    scenarios = [
        ("Agreement (0, 0, 0)", np.array([0.0, 0.0, 0.0])),
        ("Shared shift (+0.30)", np.full(3, 0.30)),
        ("Shared shift (+0.60)", np.full(3, 0.60)),
        ("Shared shift (+0.90)", np.full(3, 0.90)),
        ("Local conflict (+0.75, 0, 0)", np.array([0.75, 0.0, 0.0])),
        ("Joint same-sign (+1.00, +0.25, +0.25)", np.array([1.0, 0.25, 0.25])),
        ("Shifted majority (+0.60, +0.60, 0)", np.array([0.60, 0.60, 0.0])),
    ]
    methods = (
        "NIP",
        "rUIP",
        "rMAP",
        "rMAP_matched",
        "t_rMAP",
        "t_rMAP_matched",
        "CP_cal",
        "MEM",
        "MEM_matched",
        "HS_PB",
        "rUIP_local",
    )
    if only_pp_uip:
        methods = ("NIP", "PP", "UIP")
    out = {}
    for J_cur in (100, 10):
        grid = _canonical_grid(np.zeros(3), J_hist, n_hist, J_cur)
        if not only_pp_uip:
            target, w_match, p_mem = _matched_values(
                np.zeros(3), J_hist, n_hist, J_cur, grid, 1.0, active_backend
            )
            w_t = match_trmap_weight_by_elir_ess(
                np.zeros(3),
                J_hist,
                n_hist,
                grid,
                target,
                1.0,
                df=3.0,
                backend=active_backend,
            )
        rows = []
        for label, shifts in scenarios:
            y = rng.standard_normal(n_rep) / math.sqrt(J_cur)
            if only_pp_uip:
                priors = {
                    "PP": pp_prior_density(shifts, J_hist, n_hist, grid),
                    "UIP": uip_prior_density(
                        shifts, J_hist, n_hist, J_cur, grid, n_draws=512
                    ),
                }
            else:
                priors = {
                    "rUIP": _ruip_density(
                        shifts, J_hist, n_hist, J_cur, grid, backend=active_backend
                    ),
                    "rMAP": rmap_prior_density(shifts, J_hist, n_hist, grid, w_map=0.8),
                    "rMAP_matched": rmap_prior_density(
                        shifts, J_hist, n_hist, grid, w_map=w_match
                    ),
                    "t_rMAP": t_rmap_prior_density(
                        shifts, J_hist, n_hist, grid, w_map=0.8, df=3.0
                    ),
                    "t_rMAP_matched": t_rmap_prior_density(
                        shifts, J_hist, n_hist, grid, w_map=w_t, df=3.0
                    ),
                    "CP_cal": commensurate_prior_density(
                        shifts, J_hist, n_hist, grid, p_spike=0.5
                    ),
                    "MEM": mem_prior_density(
                        shifts, J_hist, n_hist, grid, backend=active_backend
                    ),
                    "MEM_matched": mem_prior_density(
                        shifts,
                        J_hist,
                        n_hist,
                        grid,
                        prior_exch=p_mem,
                        backend=active_backend,
                    ),
                    "HS_PB": hs_pb_prior_density(
                        shifts, J_hist, n_hist, grid, backend=active_backend
                    ),
                    "rUIP_local": ruip_local_prior_density(
                        shifts, J_hist, n_hist, grid, backend=active_backend
                    ),
                }
            sd_nip = J_cur**-0.5
            sq_err = {"NIP": y**2}
            coverage = {"NIP": (np.abs(y) <= _Z975 * sd_nip).astype(float)}
            width = {"NIP": np.full(n_rep, 2 * _Z975 * sd_nip)}
            for name, density in priors.items():
                mu, _, lo, hi = gaussian_posterior_batch(
                    grid, density, y, J_cur, backend=active_backend
                )
                sq_err[name] = mu**2
                coverage[name] = ((lo <= 0) & (0 <= hi)).astype(float)
                width[name] = hi - lo
            nip_mse = float(np.mean(sq_err["NIP"]))
            nip_width = float(np.mean(width["NIP"]))
            rows.append(
                {
                    "scenario": label,
                    "n_rep": n_rep,
                    "metrics": {
                        name: {
                            "mse_ratio": round(
                                float(np.mean(sq_err[name])) / nip_mse, 3
                            ),
                            "coverage_pct": round(
                                100 * float(np.mean(coverage[name])), 1
                            ),
                            "width_ratio": round(
                                float(np.mean(width[name])) / nip_width, 3
                            ),
                        }
                        for name in methods
                    },
                }
            )
        out[f"J_{J_cur}"] = {
            "J": J_cur,
            "canonical_grid_nodes": len(grid),
            "scenarios": rows,
        }
        if not only_pp_uip:
            out[f"J_{J_cur}"].update(
                rUIP_elir_ess=round(target, 2),
                matched_rmap_w=round(w_match, 4),
                matched_trmap_w=round(w_t, 4),
                matched_mem_prior_exch=round(p_mem, 4),
            )
    return out


def evaluate_sensitivity_and_runtime(
    *, n_rep=1000, seed=20261211, backend="auto", smoke=False
):
    """Block 4: rUIP sensitivity, exact sparse-binomial risk, and runtime scaling."""
    active_backend = resolve_backend(backend)
    rng = np.random.default_rng(seed)
    J_hist = np.array([120.0, 80.0, 50.0])
    n_hist = J_hist.copy()
    J_cur = 100.0
    y = rng.standard_normal(n_rep) / math.sqrt(J_cur)
    grid = np.linspace(-5.0, 5.0, 1201)
    variants = [
        (
            "Default (nu=3, Beta(1,1), pi0=0.50, kappa=5)",
            dict(nu=3.0, p_alpha=1.0, p_beta=1.0, pi0=0.5, kappa=5.0),
        ),
        ("Heavier tail (nu=2)", dict(nu=2.0, p_alpha=1.0, p_beta=1.0, pi0=0.5)),
        ("Moderate tail (nu=5)", dict(nu=5.0, p_alpha=1.0, p_beta=1.0, pi0=0.5)),
        ("Lighter tail (nu=10)", dict(nu=10.0, p_alpha=1.0, p_beta=1.0, pi0=0.5)),
        ("Local p_L ~ Beta(0.5,0.5)", dict(nu=3.0, p_alpha=0.5, p_beta=0.5, pi0=0.5)),
        ("Local p_L ~ Beta(1,2)", dict(nu=3.0, p_alpha=1.0, p_beta=2.0, pi0=0.5)),
        ("Global pi0=0.25", dict(nu=3.0, p_alpha=1.0, p_beta=1.0, pi0=0.25)),
        ("Global pi0=0.35", dict(nu=3.0, p_alpha=1.0, p_beta=1.0, pi0=0.35)),
        ("Global pi0=0.65", dict(nu=3.0, p_alpha=1.0, p_beta=1.0, pi0=0.65)),
        ("Global pi0=0.80", dict(nu=3.0, p_alpha=1.0, p_beta=1.0, pi0=0.80)),
        ("Global scale (kappa=3)", dict(kappa=3.0)),
        ("Global scale (kappa=8)", dict(kappa=8.0)),
    ]
    elir_grid = _canonical_grid(np.zeros(3), J_hist, n_hist, 100)
    nip_mse = float(np.mean(y**2))
    sensitivity = []
    for label, options in variants:
        density0 = prior_density_on_grid(
            [0, 0, 0],
            J_hist,
            n_hist,
            100,
            elir_grid,
            floor_mult=1.0,
            backend=active_backend,
            **options,
        )
        row = {
            "variant": label,
            "elir_ess_at_0": round(
                elir_ess(elir_grid, density0, 1.0, backend=active_backend), 2
            ),
        }
        for tag, h_vec in (
            ("agree", [0.0, 0.0, 0.0]),
            ("shift_045", [0.45, 0.45, 0.45]),
            ("shift_090", [0.90, 0.90, 0.90]),
            ("local_075", [0.75, 0.0, 0.0]),
        ):
            density = prior_density_on_grid(
                h_vec,
                J_hist,
                n_hist,
                100,
                grid,
                floor_mult=1.0,
                backend=active_backend,
                **options,
            )
            mu, _, lo, hi = gaussian_posterior_batch(
                grid, density, y, J_cur, backend=active_backend
            )
            row[tag] = {
                "mse_ratio": round(float(np.mean(mu**2)) / nip_mse, 3),
                "coverage_pct": round(100 * float(np.mean((lo <= 0) & (0 <= hi))), 1),
            }
        sensitivity.append(row)

    return {
        "backend": active_backend,
        "hyperparameter_sensitivity": sensitivity,
        **evaluate_uc_count_enumeration(backend=active_backend),
        **evaluate_runtime_scaling(backend=active_backend, smoke=smoke),
    }


def evaluate_runtime_scaling(*, backend="auto", smoke=False):
    """Time prior construction and one Gaussian update on this machine."""
    active_backend = resolve_backend(backend)
    runtime_rows = []
    runtime_grid = np.linspace(-5.0, 5.0, 1201)
    current = np.array([0.0])
    sizes = (1, 2, 3, 5) if smoke else (1, 2, 3, 5, 10, 15, 25, 50)
    for k in sizes:
        h_k = np.zeros(k)
        if k > 1:
            h_k[0] = 0.75
        n_k = np.full(k, 50, dtype=int)
        J_k = n_k.astype(float)
        reps = 1 if smoke else (3 if k <= 15 else 2)
        times = {"rUIP_dp_ms": [], "rMAP_ms": [], "MEM_ms": []}
        builders = {
            "rUIP_dp_ms": lambda: _ruip_density(
                h_k, J_k, n_k, 50, runtime_grid, backend=active_backend
            ),
            "rMAP_ms": lambda: rmap_prior_density(
                h_k, J_k, n_k, runtime_grid, w_map=0.8
            ),
            "MEM_ms": lambda: mem_prior_density(
                h_k, J_k, n_k, runtime_grid, backend=active_backend
            ),
        }
        enum_times = []
        for _ in range(reps):
            for name, build_density in builders.items():
                start = time.perf_counter()
                density = build_density()
                gaussian_posterior_batch(
                    runtime_grid, density, current, 50.0, backend=active_backend
                )
                times[name].append(1000 * (time.perf_counter() - start))
            if k <= 15:
                start = time.perf_counter()
                mem_posterior_gaussian_enumerated(
                    h_k,
                    J_k,
                    n_k,
                    runtime_grid,
                    current[0],
                    50.0,
                    backend=active_backend,
                )
                enum_times.append(1000 * (time.perf_counter() - start))
        runtime_rows.append(
            {
                "K": k,
                "backend": active_backend,
                "MEM_2powK_ms": float(np.median(enum_times)) if enum_times else None,
                "MEM_status": "exact factorized grid evaluation"
                if k > 3 or active_backend == "python"
                else "exact C configuration enumeration",
                **{
                    name: float(np.median(measurements))
                    for name, measurements in times.items()
                },
            }
        )
    return {
        "runtime_scaling": runtime_rows,
        "runtime_metadata": {
            "os": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor()
            or os.environ.get("PROCESSOR_IDENTIFIER", ""),
            "logical_cpus": os.cpu_count(),
            "python": platform.python_version(),
            "backend": active_backend,
        },
    }


def _uc_count_risks(*, active_backend, refinement, tail_limit):
    # Exact enumeration of all 175 possible current placebo counts.
    h_uc = np.array([math.log(7.5 / 147.5), math.log(0.5 / 46.5)])
    J_uc = np.array([154 * (7.5 / 155) * (147.5 / 155), 46 * (0.5 / 47) * (46.5 / 47)])
    n_uc = np.array([154.0, 46.0])
    n_cur = 174
    theta0 = float(np.sum(J_uc * h_uc) / np.sum(J_uc))
    p0 = float(expit(theta0))
    s_D = (n_cur * p0 * (1 - p0)) ** -0.5
    truths = np.array([theta0 + d * s_D for d in range(-3, 4)])
    x_all = np.arange(n_cur + 1)
    jeff_logit = digamma(x_all + 0.5) - digamma(n_cur - x_all + 0.5)
    jeff_prob = (x_all + 0.5) / (n_cur + 1.0)
    uc_grid = _clinical_uc_grid(refinement=refinement, tail_limit=tail_limit)
    log_lik = -x_all[:, None] * np.logaddexp(0, -uc_grid) - (n_cur - x_all)[
        :, None
    ] * np.logaddexp(0, uc_grid)
    p_grid = expit(uc_grid)

    def posterior_estimators(density):
        lp = log_lik + np.log(np.maximum(density, 1e-300))[None, :]
        lp -= np.max(lp, axis=1, keepdims=True)
        weights = np.exp(lp)
        weights /= trapezoid(weights, uc_grid, axis=1)[:, None]
        return (
            trapezoid(weights * uc_grid[None, :], uc_grid, axis=1),
            trapezoid(weights * p_grid[None, :], uc_grid, axis=1),
        )

    rmap_estimators = posterior_estimators(
        rmap_prior_density(h_uc, J_uc, n_uc, uc_grid, w_map=0.8)
    )

    def risk_summary(density):
        m_logit, m_prob = posterior_estimators(density)
        risks = {
            key: []
            for key in (
                "model_logit",
                "model_prob",
                "jeff_logit",
                "jeff_prob",
                "rmap_logit",
                "rmap_prob",
            )
        }
        biases = []
        for truth in truths:
            probability = float(expit(truth))
            pmf = binom.pmf(x_all, n_cur, probability)
            risks["model_logit"].append(float(np.sum(pmf * (m_logit - truth) ** 2)))
            risks["model_prob"].append(float(np.sum(pmf * (m_prob - probability) ** 2)))
            risks["jeff_logit"].append(float(np.sum(pmf * (jeff_logit - truth) ** 2)))
            risks["jeff_prob"].append(
                float(np.sum(pmf * (jeff_prob - probability) ** 2))
            )
            risks["rmap_logit"].append(
                float(np.sum(pmf * (rmap_estimators[0] - truth) ** 2))
            )
            risks["rmap_prob"].append(
                float(np.sum(pmf * (rmap_estimators[1] - probability) ** 2))
            )
            biases.append(float(np.sum(pmf * m_logit) - truth))
        lowest_pmf = binom.pmf(x_all, n_cur, float(expit(truths[0])))
        lowest_risk = risks["model_logit"][0]
        logit_jeff = float(np.mean(risks["model_logit"]) / np.mean(risks["jeff_logit"]))
        logit_rmap = float(np.mean(risks["model_logit"]) / np.mean(risks["rmap_logit"]))
        prob_jeff = float(np.mean(risks["model_prob"]) / np.mean(risks["jeff_prob"]))
        prob_rmap = float(np.mean(risks["model_prob"]) / np.mean(risks["rmap_prob"]))
        return {
            "m0_logit": round(float(m_logit[0]), 3),
            "m(0)": float(m_logit[0]),
            "mse_ratio_vs_jeffreys_logit": round(logit_jeff, 3),
            "mse_ratio_vs_jeffreys_probability": round(prob_jeff, 3),
            "mse_ratio_vs_rmap_logit": round(logit_rmap, 3),
            "mse_ratio_vs_rmap_probability": round(prob_rmap, 3),
            "logit_mse_vs_jeffreys": logit_jeff,
            "logit_mse_vs_rmap": logit_rmap,
            "prob_mse_vs_jeffreys": prob_jeff,
            "prob_mse_vs_rmap": prob_rmap,
            "truth_risk_ratios": [
                {
                    "log_odds_truth": float(truth),
                    "logit_mse_vs_jeffreys": risks["model_logit"][i]
                    / risks["jeff_logit"][i],
                    "logit_mse_vs_rmap": risks["model_logit"][i]
                    / risks["rmap_logit"][i],
                    "prob_mse_vs_jeffreys": risks["model_prob"][i]
                    / risks["jeff_prob"][i],
                    "prob_mse_vs_rmap": risks["model_prob"][i] / risks["rmap_prob"][i],
                }
                for i, truth in enumerate(truths)
            ],
            "max_abs_bias": round(max(abs(x) for x in biases), 3),
            "x0_share_pct": round(
                100
                * float(lowest_pmf[0] * (m_logit[0] - truths[0]) ** 2)
                / lowest_risk,
                1,
            ),
        }

    uc_rows = []
    for label, nu in (
        ("rUIP (nu=3)", 3.0),
        ("rUIP (nu=5)", 5.0),
        ("rUIP (nu=10)", 10.0),
        ("rUIP (nu=inf)", np.inf),
    ):
        row = risk_summary(
            _ruip_density(h_uc, J_uc, n_uc, 154, uc_grid, nu=nu, backend=active_backend)
        )
        row["spec"] = label
        uc_rows.append(row)
    row = risk_summary(rmap_prior_density(h_uc, J_uc, n_uc, uc_grid, w_map=0.8))
    row["spec"] = "rMAP (w=0.8)"
    uc_rows.append(row)
    return uc_rows, len(x_all), len(uc_grid)


def evaluate_uc_count_enumeration(*, backend="auto"):
    """Enumerate all UC counts and check the reported risks on a finer grid."""
    active = resolve_backend(backend)
    coarse, _, coarse_nodes = _uc_count_risks(
        active_backend=active, refinement=2, tail_limit=1e5
    )
    fine, n_counts, fine_nodes = _uc_count_risks(
        active_backend=active, refinement=4, tail_limit=1e6
    )
    max_m0_delta = max(
        abs(x["m(0)"] - y["m(0)"]) for x, y in zip(coarse, fine, strict=True)
    )
    ratio_keys = (
        "logit_mse_vs_jeffreys",
        "logit_mse_vs_rmap",
        "prob_mse_vs_jeffreys",
        "prob_mse_vs_rmap",
    )
    max_ratio_delta = max(
        abs(a[key] - b[key])
        for x, y in zip(coarse, fine, strict=True)
        for a, b in zip(x["truth_risk_ratios"], y["truth_risk_ratios"], strict=True)
        for key in ratio_keys
    )
    # Tolerance is finer than the three-decimal manuscript precision.
    tolerance = 5e-5
    if max(max_m0_delta, max_ratio_delta) > tolerance:
        raise RuntimeError(
            f"UC count enumeration failed grid refinement: {max_m0_delta=}, {max_ratio_delta=}"
        )
    return {
        "uc_sparse_mitigation": fine,
        "uc_enumerated_counts": n_counts,
        "uc_grid_verification": {
            "nodes": [coarse_nodes, fine_nodes],
            "tail_limits": [1e5, 1e6],
            "max_m0_abs_diff": max_m0_delta,
            "max_truth_risk_ratio_abs_diff": max_ratio_delta,
            "tolerance": tolerance,
        },
    }


def evaluate_observed_clinical_applications(
    *, seed=20261212, backend="auto", smoke=False
):
    """Block 5: observed Depression, UC, and BCIRG borrowing analyses."""
    active_backend = resolve_backend(backend)
    out = {}
    histories = _observed_clinical_histories()

    # Depression CCT-004.
    h_dep, J_dep, n_dep = histories["CCT-004"]
    y_dep = -3.07
    nD_dep, I_D_dep, n_dep_observed, J0_dep = _CLINICAL_DESIGNS["CCT-004"]
    ess_grid_dep = _canonical_grid(h_dep, J_dep, n_dep, nD_dep)
    target_dep, w_dep, p_mem_dep = _matched_values(
        h_dep, J_dep, n_dep, nD_dep, ess_grid_dep, I_D_dep, active_backend
    )
    post_grid_dep = np.linspace(-15.0, 5.0, 20001)

    def depression_priors(grid):
        return {
            "rUIP": _ruip_density(
                h_dep, J_dep, n_dep, nD_dep, grid, backend=active_backend
            ),
            "rUIP_pi35": _ruip_density(
                h_dep, J_dep, n_dep, nD_dep, grid, pi0=0.35, backend=active_backend
            ),
            "rMAP": rmap_prior_density(h_dep, J_dep, n_dep, grid, w_map=0.8),
            "rMAP_matched": rmap_prior_density(h_dep, J_dep, n_dep, grid, w_map=w_dep),
            "CP_cal": commensurate_prior_density(
                h_dep, J_dep, n_dep, grid, p_spike=0.5
            ),
            "CP": commensurate_prior_density(h_dep, J_dep, n_dep, grid, p_spike=0.01),
            "PP": pp_prior_density(h_dep, J_dep, n_dep, grid),
            "UIP": uip_prior_density(
                h_dep, J_dep, n_dep, nD_dep, grid, n_draws=128 if smoke else 512
            ),
            "MEM": mem_prior_density(h_dep, J_dep, n_dep, grid, backend=active_backend),
            "MEM_matched": mem_prior_density(
                h_dep, J_dep, n_dep, grid, prior_exch=p_mem_dep, backend=active_backend
            ),
            "HS_PB": hs_pb_prior_density(
                h_dep, J_dep, n_dep, grid, backend=active_backend
            ),
            "rUIP_local": ruip_local_prior_density(
                h_dep, J_dep, n_dep, grid, backend=active_backend
            ),
        }

    dep_width = 2 * _Z975 / math.sqrt(J0_dep)
    dep_methods = {
        "NIP": {
            "mean": round(y_dep, 3),
            "median": round(y_dep, 3),
            "lower": round(y_dep - dep_width / 2, 3),
            "upper": round(y_dep + dep_width / 2, 3),
            "width_ratio": 1.0,
            "elir_ess": 0.0,
        }
    }
    ess_dep = {
        name: elir_ess(ess_grid_dep, density, I_D_dep, backend=active_backend)
        for name, density in depression_priors(ess_grid_dep).items()
    }
    for name, density in depression_priors(post_grid_dep).items():
        dep_methods[name] = _density_summary(
            post_grid_dep,
            density,
            y_dep,
            J0_dep,
            dep_width,
            active_backend,
            ess=ess_dep[name],
        )
    dep_fit = RUIP(outcome="normal", backend=active_backend).fit(
        {"h": h_dep, "J": J_dep, "n": n_dep},
        {"y": y_dep, "J": J0_dep, "n": n_dep_observed},
        n_design=nD_dep,
    )
    out["depression_observed"] = {
        "matched_rmap_w": round(w_dep, 4),
        "matched_mem_prior_exch": round(p_mem_dep, 4),
        "rUIP_elir_ess": round(target_dep, 2),
        **_borrowing_probabilities(dep_fit),
        **_clinical_ess_fields(
            "CCT-004", dep_fit.unit_information_, {"NIP": 0.0, **ess_dep}
        ),
        "methods": dep_methods,
    }

    # U-ACCOMPLISH: active 114/341, placebo 7/174.
    rng = np.random.default_rng(seed)
    n_draws = 5_000 if smoke else 200_000
    x_act, n_act, x_plc = 114, 341, 7
    nD_uc, I_D_uc, n_plc, _ = _CLINICAL_DESIGNS["U-ACCOMPLISH"]
    p_act = rng.beta(x_act + 0.5, n_act - x_act + 0.5, size=n_draws)
    theta_act = np.log(p_act / (1 - p_act))

    def fit_uc(h_hist, J_hist, n_hist):
        grid = _canonical_grid(h_hist, J_hist, n_hist, nD_uc, max_nodes=4501)
        I_D = I_D_uc
        target, w_match, p_mem = _matched_values(
            h_hist, J_hist, n_hist, nD_uc, grid, I_D, active_backend
        )
        log_jeff = 0.5 * np.log(np.maximum(expit(grid), 1e-300)) + 0.5 * np.log(
            np.maximum(expit(-grid), 1e-300)
        )
        priors = {
            "NIP_Jeffreys": np.exp(log_jeff - np.max(log_jeff)),
            "rUIP_nu3": _ruip_density(
                h_hist, J_hist, n_hist, nD_uc, grid, backend=active_backend
            ),
            "rUIP_nu5": _ruip_density(
                h_hist, J_hist, n_hist, nD_uc, grid, nu=5.0, backend=active_backend
            ),
            "rMAP": rmap_prior_density(h_hist, J_hist, n_hist, grid, w_map=0.8),
            "rMAP_matched": rmap_prior_density(
                h_hist, J_hist, n_hist, grid, w_map=w_match
            ),
            "CP_cal": commensurate_prior_density(
                h_hist, J_hist, n_hist, grid, p_spike=0.5
            ),
            "MEM": mem_prior_density(
                h_hist, J_hist, n_hist, grid, backend=active_backend
            ),
            "HS_PB": hs_pb_prior_density(
                h_hist, J_hist, n_hist, grid, backend=active_backend
            ),
            "rUIP_local": ruip_local_prior_density(
                h_hist, J_hist, n_hist, grid, backend=active_backend
            ),
        }
        # Keep the original draw order in both observed UC fits. Pair the new
        # comparators with Jeffreys using its existing uniforms.
        legacy_uniforms = rng.random((len(priors), n_draws))
        u_plc = legacy_uniforms[0]
        priors.update(
            {
                "rUIP_pi35": _ruip_density(
                    h_hist,
                    J_hist,
                    n_hist,
                    nD_uc,
                    grid,
                    pi0=0.35,
                    backend=active_backend,
                ),
                "MEM_matched": mem_prior_density(
                    h_hist,
                    J_hist,
                    n_hist,
                    grid,
                    prior_exch=p_mem,
                    backend=active_backend,
                ),
                "UIP": uip_prior_density(
                    h_hist, J_hist, n_hist, nD_uc, grid, n_draws=128 if smoke else 512
                ),
                "PP": pp_prior_density(h_hist, J_hist, n_hist, grid),
                "CP": commensurate_prior_density(
                    h_hist, J_hist, n_hist, grid, p_spike=0.01
                ),
            }
        )
        log_lik = x_plc * np.log(np.maximum(expit(grid), 1e-300)) + (
            n_plc - x_plc
        ) * np.log(np.maximum(expit(-grid), 1e-300))
        methods, ess, nip_width = {}, {}, None
        for index, (name, density) in enumerate(priors.items()):
            lp = np.log(np.maximum(density, 1e-300)) + log_lik
            lp -= np.max(lp)
            posterior = np.exp(lp)
            posterior /= float(trapezoid(posterior, grid))
            cdf = cumulative_trapezoid(posterior, grid, initial=0.0)
            cdf /= cdf[-1]
            uniforms = legacy_uniforms[index] if index < len(legacy_uniforms) else u_plc
            theta_plc = np.interp(uniforms, cdf, grid)
            log_or = theta_act - theta_plc
            width = float(np.quantile(log_or, 0.975) - np.quantile(log_or, 0.025))
            if name == "NIP_Jeffreys":
                nip_width = width
            ess[name] = elir_ess(grid, density, I_D, backend=active_backend)
            methods[name] = {
                "placebo_p_mean_pct": round(
                    100 * float(trapezoid(posterior * expit(grid), grid)), 2
                ),
                "placebo_p_ci_pct": [
                    round(100 * float(expit(np.interp(q, cdf, grid))), 2)
                    for q in (0.025, 0.975)
                ],
                "or_median": round(float(np.exp(np.median(log_or))), 2),
                "or_ci": [
                    round(float(np.exp(np.quantile(log_or, q))), 2)
                    for q in (0.025, 0.975)
                ],
                "log_or_width_ratio": round(width / nip_width, 3),
                "prob_or_gt_1": round(float(np.mean(log_or > 0)), 6),
                "elir_ess": round(ess[name], 2),
            }
        fitted = RUIP(outcome="binomial", backend=active_backend).fit(
            {"h": h_hist, "J": J_hist, "n": n_hist},
            {"events": x_plc, "n": n_plc},
            n_design=nD_uc,
        )
        return {
            "matched_rmap_w": round(w_match, 4),
            "matched_mem_prior_exch": round(p_mem, 4),
            "rUIP_elir_ess": round(target, 2),
            **_borrowing_probabilities(fitted),
            **_clinical_ess_fields(
                "U-ACCOMPLISH", fitted.unit_information_, ess, ruip_key="rUIP_nu3"
            ),
            "methods": methods,
        }

    h_uc_int, J_uc_int, n_uc = histories["U-ACCOMPLISH"]
    h_uc_imp = np.array([math.log(0.048 / 0.952), math.log(0.5 / 46.5)])
    J_uc_imp = np.array([154 * 0.048 * 0.952, J_uc_int[1]])
    uc_primary = fit_uc(h_uc_int, J_uc_int, n_uc)
    out["ulcerative_colitis_observed"] = {
        **{key: uc_primary[key] for key in _CLINICAL_ESS_KEYS},
        "primary_integer_counts": uc_primary,
        "registry_imputed_sensitivity": fit_uc(h_uc_imp, J_uc_imp, n_uc),
    }

    # BCIRG 006 summary HR analysis.
    h_bc, J_bc, n_bc = histories["BCIRG006"]
    y_bc = math.log(0.58)
    nD_bc, I_D_bc, n_bc_observed, J0_bc = _CLINICAL_DESIGNS["BCIRG006"]
    se_bc = J0_bc**-0.5
    grid_bc = _canonical_grid(h_bc, J_bc, n_bc, nD_bc)
    target_bc, w_bc, p_mem_bc = _matched_values(
        h_bc, J_bc, n_bc, nD_bc, grid_bc, I_D_bc, active_backend
    )
    priors_bc = {
        "rUIP": _ruip_density(h_bc, J_bc, n_bc, nD_bc, grid_bc, backend=active_backend),
        "rUIP_pi35": _ruip_density(
            h_bc, J_bc, n_bc, nD_bc, grid_bc, pi0=0.35, backend=active_backend
        ),
        "rMAP": rmap_prior_density(h_bc, J_bc, n_bc, grid_bc, w_map=0.8),
        "rMAP_matched": rmap_prior_density(h_bc, J_bc, n_bc, grid_bc, w_map=w_bc),
        "CP_cal": commensurate_prior_density(h_bc, J_bc, n_bc, grid_bc, p_spike=0.5),
        "CP": commensurate_prior_density(h_bc, J_bc, n_bc, grid_bc, p_spike=0.01),
        "PP": pp_prior_density(h_bc, J_bc, n_bc, grid_bc),
        "UIP": uip_prior_density(
            h_bc, J_bc, n_bc, nD_bc, grid_bc, n_draws=128 if smoke else 512
        ),
        "MEM": mem_prior_density(h_bc, J_bc, n_bc, grid_bc, backend=active_backend),
        "MEM_matched": mem_prior_density(
            h_bc, J_bc, n_bc, grid_bc, prior_exch=p_mem_bc, backend=active_backend
        ),
        "HS_PB": hs_pb_prior_density(h_bc, J_bc, n_bc, grid_bc, backend=active_backend),
        "rUIP_local": ruip_local_prior_density(
            h_bc, J_bc, n_bc, grid_bc, backend=active_backend
        ),
    }
    bc_width = 2 * _Z975 * se_bc
    bc_methods = {
        "NIP": {
            "mean": round(y_bc, 3),
            "median": round(y_bc, 3),
            "lower": round(y_bc - bc_width / 2, 3),
            "upper": round(y_bc + bc_width / 2, 3),
            "width_ratio": 1.0,
            "elir_ess": 0.0,
        }
    }
    ess_bc = {
        name: elir_ess(grid_bc, density, I_D_bc, backend=active_backend)
        for name, density in priors_bc.items()
    }
    for name, density in priors_bc.items():
        bc_methods[name] = _density_summary(
            grid_bc,
            density,
            y_bc,
            J0_bc,
            bc_width,
            active_backend,
            ess=ess_bc[name],
        )
    for values in bc_methods.values():
        values["hr_median"] = round(math.exp(values["median"]), 3)
        values["hr_ci"] = [
            round(math.exp(values["lower"]), 3),
            round(math.exp(values["upper"]), 3),
        ]

    # Deterministic synthetic IPD with exact arm sizes and death counts (78/46).
    n_c, n_t, d_c, d_t = 1073, 1074, 78, 46
    rng_ipd = np.random.default_rng(1)
    control_latent = np.sort(rng_ipd.exponential(1 / 0.025, size=n_c))
    treatment_latent = np.sort(rng_ipd.exponential(1 / (0.025 * 0.58), size=n_t))
    max_event = max(control_latent[d_c - 1], treatment_latent[d_t - 1])
    censor_time = max_event + 1.0
    time_ipd = np.r_[
        np.minimum(control_latent, censor_time),
        np.minimum(treatment_latent, censor_time),
    ]
    event_ipd = np.r_[np.arange(n_c) < d_c, np.arange(n_t) < d_t].astype(int)
    z_ipd = np.r_[np.zeros(n_c), np.ones(n_t)]
    cox_mle, cox_J, _ = cox_history_summary(
        time_ipd, event_ipd, z_ipd, backend=active_backend
    )
    history = {"h": h_bc, "J": J_bc, "n": n_bc}
    cox_fit = RUIP(outcome="cox", backend=active_backend).fit(
        history,
        {"time": time_ipd, "event": event_ipd, "treatment": z_ipd},
        n_design=nD_bc,
    )
    gauss_fit = RUIP(outcome="cox", backend=active_backend).fit(
        history, {"y": cox_mle, "J": cox_J}, n_design=nD_bc
    )
    observed_fit = RUIP(outcome="cox", backend=active_backend).fit(
        history, {"y": y_bc, "J": J0_bc, "n": n_bc_observed}, n_design=nD_bc
    )
    cox_summary = cox_fit.summary()
    gauss_summary = gauss_fit.summary()
    out["breast_cancer_observed"] = {
        "matched_rmap_w": round(w_bc, 4),
        "matched_mem_prior_exch": round(p_mem_bc, 4),
        "rUIP_elir_ess": round(target_bc, 2),
        **_borrowing_probabilities(observed_fit),
        **_clinical_ess_fields(
            "BCIRG006", observed_fit.unit_information_, {"NIP": 0.0, **ess_bc}
        ),
        "methods": bc_methods,
        "cox_ipd_vs_gaussian_check": {
            **_borrowing_probabilities(cox_fit),
            "n_total": n_c + n_t,
            "n_events_control": int(event_ipd[:n_c].sum()),
            "n_events_treatment": int(event_ipd[n_c:].sum()),
            "cox_mle_log_hr": round(float(cox_mle), 4),
            "cox_mle_J": round(float(cox_J), 2),
            "ruip_cox_exact_mean": round(cox_summary["mean"], 4),
            "ruip_cox_exact_hr_ci": [round(math.exp(x), 3) for x in cox_fit.ci_],
            "ruip_gauss_working_mean": round(gauss_summary["mean"], 4),
            "ruip_gauss_working_hr_ci": [round(math.exp(x), 3) for x in gauss_fit.ci_],
            "mean_diff_abs": round(abs(cox_summary["mean"] - gauss_summary["mean"]), 5),
        },
    }
    out["sensitivities"] = evaluate_clinical_plan_b_sensitivities(
        histories=histories, seed=seed, backend=active_backend, smoke=smoke
    )
    return out


def evaluate_clinical_plan_b_sensitivities(
    *, histories, seed=20261212, backend="auto", smoke=False
):
    """Refit rUIP using the requested histories and the legacy likelihoods."""
    inputs = _CLINICAL_DESIGNS
    _, _, n_uc, _ = inputs["U-ACCOMPLISH"]
    _, _, n_bc, j_bc = inputs["BCIRG006"]
    current_uc = CurrentData(events=7, n=n_uc)
    current_bc = CurrentData(y=math.log(0.58), J=j_bc, n=n_bc)

    # Use the legacy Jeffreys active draws and the first placebo uniform
    # stream. Pair those draws across both K=1 modes and the Jeffreys fit.
    rng = np.random.default_rng(seed)
    draws = 5_000 if smoke else 200_000
    theta_active = logit(rng.beta(114.5, 227.5, size=draws))
    u_placebo = rng.random(draws)
    jeffreys_placebo = betaincinv(7.5, n_uc - 7 + 0.5, u_placebo)
    nip_low, nip_high = np.quantile(
        theta_active - logit(jeffreys_placebo), [0.025, 0.975]
    )
    nip_width = nip_high - nip_low

    def fit(trial, history, current, outcome, *, disable_local=False):
        n_design, ess_unit, _, _ = inputs[trial]
        h, J, n = history
        model = RUIP(outcome, k1_disable_local=disable_local, backend=backend).fit(
            HistoricalData(h=h, J=J, n=n),
            current,
            n_design=n_design,
            unit_information=ess_unit,
        )
        row = {
            "history_n": [int(value) for value in n],
            "I_star": float(model.unit_information_),
            "k1_disable_local": disable_local,
            "rUIP_elir_ess": float(model.prior_ess_),
            "global_conflict_probability": float(model.global_conflict_prob_),
            "slab_probabilities": model.local_conflict_probs_.tolist(),
        }
        row.update(
            _clinical_ess_fields(
                trial, model.unit_information_, {"rUIP": model.prior_ess_}
            )
        )
        if outcome == "binomial":
            posterior = model.posterior_
            probability_mean = quad(
                lambda u: posterior.quantile(u, transform=True),
                0,
                1,
                epsabs=1e-8,
            )[0]
            log_or = theta_active - posterior.quantile(u_placebo)
            lo, median, hi = np.quantile(log_or, [0.025, 0.5, 0.975])
            row.update(
                placebo_p_mean_pct=100 * probability_mean,
                placebo_p_ci_pct=(100 * expit(model.ci_)).tolist(),
                or_median=math.exp(median),
                or_ci=np.exp([lo, hi]).tolist(),
                log_or_median=float(median),
                log_or_ci=[float(lo), float(hi)],
                log_or_width_ratio=float((hi - lo) / nip_width),
                prob_or_gt_1=float(np.mean(log_or > 0)),
            )
        else:
            row.update(
                mean=model.mean_,
                median=model.median_,
                lower=model.ci_[0],
                upper=model.ci_[1],
                hr_median=math.exp(model.median_),
                hr_ci=np.exp(model.ci_).tolist(),
                width_ratio=float(
                    (model.ci_[1] - model.ci_[0]) / (2 * _Z975 / math.sqrt(current.J))
                ),
            )
        return row

    uc = tuple(values[:1] for values in histories["U-ACCOMPLISH"])
    bc = histories["BCIRG006"]
    bc_concurrent = tuple(values[:1] for values in bc)
    bc_n1_3351 = (bc[0], bc[1], np.array([3351, bc[2][1]]))
    modes = {"local_enabled": False, "local_disabled": True}
    return {
        "uc_phase3_only": {
            mode: fit(
                "U-ACCOMPLISH", uc, current_uc, "binomial", disable_local=disabled
            )
            for mode, disabled in modes.items()
        },
        "bcirg_concurrent_only": {
            mode: fit(
                "BCIRG006", bc_concurrent, current_bc, "cox", disable_local=disabled
            )
            for mode, disabled in modes.items()
        },
        "bcirg_n1_3351": fit("BCIRG006", bc_n1_3351, current_bc, "cox"),
    }


_CLINICAL_METHODS = (
    "NIP",
    "rUIP",
    "rUIP_pi35",
    "rMAP",
    "rMAP_matched",
    "CP_cal",
    "MEM",
    "MEM_matched",
    "HS_PB",
    "UIP",
    "PP",
)


def _clinical_plasmode_priors(h, J, n, n_D, grid, backend, weights, uip_draws):
    # The MEM normal base can underflow to zero on the far UC tail grid.
    with np.errstate(divide="ignore"):
        mem = mem_prior_density(h, J, n, grid, backend=backend)
        mem_matched = mem_prior_density(
            h, J, n, grid, prior_exch=weights["p_mem"], backend=backend
        )
    return {
        "rUIP": _ruip_density(h, J, n, n_D, grid, backend=backend),
        "rUIP_pi35": _ruip_density(h, J, n, n_D, grid, pi0=0.35, backend=backend),
        "rMAP": rmap_prior_density(h, J, n, grid, w_map=0.8),
        "rMAP_matched": rmap_prior_density(h, J, n, grid, w_map=weights["w_rmap"]),
        "CP_cal": commensurate_prior_density(h, J, n, grid, p_spike=0.5),
        "MEM": mem,
        "MEM_matched": mem_matched,
        "HS_PB": hs_pb_prior_density(h, J, n, grid, backend=backend),
        "UIP": uip_prior_density(h, J, n, n_D, grid, n_draws=uip_draws),
        "PP": pp_prior_density(h, J, n, grid),
    }


def _clinical_metrics(mean, lower, upper, truth, average):
    """Summarize posteriors across paired replicates or binomial count weights."""
    error = mean - truth
    return {
        "posterior_mean": float(average(mean)),
        "lower": float(average(lower)),
        "upper": float(average(upper)),
        "mse": float(average(error**2)),
        "coverage_pct": float(100 * average((lower <= truth) & (truth <= upper))),
        "width": float(average(upper - lower)),
        "bias": float(average(error)),
    }


def _clinical_ratios(metrics, baseline, *, prefix=""):
    for field in ("mse", "width"):
        key = prefix + field
        metrics[key + "_ratio"] = metrics[key] / baseline[key]


def _clinical_summary(shared, focal, *, binary):
    observed = next(row["methods"] for row in shared if row["d"] == 0)
    summary = {}
    for method in _CLINICAL_METHODS:
        at_zero = observed[method]
        shared_metrics = [row["methods"][method] for row in shared]
        shifted = [row["methods"][method] for row in shared if row["d"]]
        entry = {
            "observed_coverage_pct": at_zero["coverage_pct"],
            "observed_width_ratio": at_zero["width_ratio"],
            "shared_min_coverage_pct": min(
                row["coverage_pct"] for row in shared_metrics
            ),
        }
        risk_fields = (
            (("prob_mse_ratio", "prob_mse_ratio"), ("mse_ratio", "logodds_mse_ratio"))
            if binary
            else (("mse_ratio", "mse_ratio"),)
        )
        for metric, label in risk_fields:
            entry[f"observed_{label}"] = at_zero[metric]
            entry[f"shared_peak_{label}"] = max(row[metric] for row in shared_metrics)
            entry[f"shared_mean_{label}"] = float(
                np.mean([row[metric] for row in shifted])
            )
        if focal:
            focal_metrics = [row["methods"][method] for row in focal]
            entry["focal_mean_mse_ratio"] = float(
                np.mean([row["mse_ratio"] for row in focal_metrics])
            )
            entry["focal_min_coverage_pct"] = min(
                row["coverage_pct"] for row in focal_metrics
            )
        summary[method] = entry
    return summary


def _clinical_uc_grid(*, refinement=1, tail_limit=1e5):
    # Retain the dense central grid. The endpoint likelihoods (X=0 or X=n)
    # approach one in one tail, so even the prior's far tails matter there.
    core = np.linspace(-18.0, 2.0, 2000 * refinement + 1)
    far_tail = np.geomspace(36.0, tail_limit, 800 * refinement + 1)[1:]
    return np.concatenate(
        (
            -far_tail[::-1],
            np.linspace(-36.0, -18.0, 720 * refinement + 1)[:-1],
            core,
            np.linspace(2.0, 36.0, 1360 * refinement + 1)[1:],
            far_tail,
        )
    )


def _clinical_uc_metrics(mean, prob_mean, lower, upper, count_pmf, p_true, theta_true):
    def average(values):
        return np.dot(count_pmf, values)

    metrics = _clinical_metrics(mean, lower, upper, theta_true, average)
    metrics["prob_mse"] = float(average((prob_mean - p_true) ** 2))
    metrics["prob_width"] = float(average(expit(upper) - expit(lower)))
    return metrics


def _clinical_uc_posterior(grid, prior, log_lik, p_grid):
    log_post = log_lik + np.log(np.maximum(prior, 1e-300))
    log_post -= np.max(log_post, axis=1, keepdims=True)
    posterior = np.exp(log_post)
    posterior /= trapezoid(posterior, grid, axis=1)[:, None]
    cdf = cumulative_trapezoid(posterior, grid, axis=1, initial=0.0)
    cdf /= cdf[:, -1, None]
    lower, upper = np.array([np.interp([0.025, 0.975], row, grid) for row in cdf]).T
    return (
        trapezoid(posterior * grid, grid, axis=1),
        trapezoid(posterior * p_grid, grid, axis=1),
        lower,
        upper,
    )


def evaluate_clinical_plasmode_unified(
    *, n_rep=2000, seed=20261214, backend="auto", smoke=False
):
    """Compare fixed observed-history calibrations under paired clinical perturbations.

    UC averages over the exact binomial count distribution. The Gaussian trials
    reuse a single current-study sample per trial. Each row's posterior_mean,
    lower and upper are averages of the corresponding posterior summaries.
    """
    if int(n_rep) != n_rep or n_rep <= 0:
        raise ValueError("n_rep must be a positive integer")
    backend = resolve_backend(backend)
    n_used = 32 if smoke else int(n_rep)
    uip_draws = 128 if smoke else 512
    applications = {}
    n_plc = 174
    p_true = 7.0 / n_plc
    theta_true = math.log(p_true / (1 - p_true))
    I_uc = p_true * (1 - p_true)
    nD_bc, I_bc = 2100, 0.013733
    designs = {
        "CCT-004": (320, 1 / 320, 1.0, -3.07),
        "U-ACCOMPLISH": (154, I_uc, n_plc * I_uc, theta_true),
        "BCIRG006": (nD_bc, I_bc, nD_bc * I_bc, math.log(0.58)),
    }
    for index, (trial, (h, J, n)) in enumerate(_observed_clinical_histories().items()):
        n_D, I_D, J0, truth = designs[trial]
        se = J0**-0.5
        binary = trial == "U-ACCOMPLISH"
        ess_grid = _canonical_grid(h, J, n, n_D, max_nodes=4501 if binary else 12001)
        target, w_rmap, p_mem = _matched_values(h, J, n, n_D, ess_grid, I_D, backend)
        weights = {"w_rmap": w_rmap, "p_mem": p_mem}
        shared, focal = [], []
        if binary:
            grid = _clinical_uc_grid()
            p_grid = expit(grid)
            xs = np.arange(n_plc + 1)
            count_pmf = binom.pmf(xs, n_plc, p_true)
            log_p, log1m_p = -np.logaddexp(0, -grid), -np.logaddexp(0, grid)
            log_lik = xs[:, None] * log_p + (n_plc - xs[:, None]) * log1m_p
            # Jeffreys has a conjugate beta posterior for each count.
            a, b = xs + 0.5, n_plc - xs + 0.5
            lower, upper = logit(beta.ppf(np.array([[0.025], [0.975]]), a, b))
            nip = _clinical_uc_metrics(
                digamma(a) - digamma(b),
                a / (a + b),
                lower,
                upper,
                count_pmf,
                p_true,
                truth,
            )
        else:
            y = np.random.default_rng(seed + index).normal(truth, se, size=n_used)
            lo, hi = y - _Z975 * se, y + _Z975 * se
            nip = _clinical_metrics(y, lo, hi, truth, np.mean)
            left, right = float(y.min() - 10 * se), float(y.max() + 10 * se)
            grid = np.linspace(left, right, math.ceil((right - left) / se * 100) + 1)
        _clinical_ratios(nip, nip)
        if binary:
            _clinical_ratios(nip, nip, prefix="prob_")

        regimes = [(shared, range(-4, 5), np.ones_like(h))]
        if trial == "CCT-004":
            focal_mask = np.zeros_like(h)
            focal_mask[3] = 1
            regimes.append((focal, range(-3, 4), focal_mask))
        for rows, shifts, mask in regimes:
            for d in shifts:
                if rows is focal and d == 0:
                    rows.append(
                        {
                            "d": d,
                            "methods": {
                                k: v.copy() for k, v in shared[4]["methods"].items()
                            },
                        }
                    )
                    continue
                priors = _clinical_plasmode_priors(
                    h + d * se * mask, J, n, n_D, grid, backend, weights, uip_draws
                )
                methods = {"NIP": nip.copy()}
                for method, prior in priors.items():
                    if binary:
                        posterior = _clinical_uc_posterior(grid, prior, log_lik, p_grid)
                        metrics = _clinical_uc_metrics(
                            *posterior, count_pmf, p_true, truth
                        )
                        _clinical_ratios(metrics, nip, prefix="prob_")
                    else:
                        mean, _, lo, hi = gaussian_posterior_batch(
                            grid, prior, y, J0, backend=backend
                        )
                        metrics = _clinical_metrics(mean, lo, hi, truth, np.mean)
                    _clinical_ratios(metrics, nip)
                    methods[method] = metrics
                rows.append({"d": d, "methods": methods})
        application = {
            "truth": truth,
            "se": se,
            "n_D": n_D,
            "calibrated_weights": weights,
            "observed_ruip_elir_ess": target,
            "shared_shift": shared,
            "summary": _clinical_summary(shared, focal, binary=binary),
        }
        if binary:
            application.update(p_true=p_true, n_plc=n_plc, enumerated_counts=len(xs))
        elif focal:
            application.update(focal_source=focal, focal_source_index=3)
        applications[trial] = application
    return {
        "config": {
            "n_rep_requested": int(n_rep),
            "n_rep_used": n_used,
            "seed": int(seed),
        },
        "methods": list(_CLINICAL_METHODS),
        "applications": applications,
    }


def _supplemental_ess_match(n_hist, n_D, grid, backend):
    h = np.zeros(len(n_hist))
    target, w_rmap, p_mem = _matched_values(h, n_hist, n_hist, n_D, grid, 1.0, backend)
    w_trmap = _calibrated_t_weight(h, n_hist, n_hist, grid, target, 1.0, backend)
    return target, {"w_rmap": w_rmap, "w_trmap": w_trmap, "p_mem": p_mem}


def _supplemental_priors(h, n_hist, n_D, grid, backend, *, w_rmap, w_trmap, p_mem):
    return {
        "rUIP": _ruip_density(h, n_hist, n_hist, n_D, grid, backend=backend),
        "rMAP_matched": rmap_prior_density(h, n_hist, n_hist, grid, w_map=w_rmap),
        "t_rMAP_matched": t_rmap_prior_density(
            h, n_hist, n_hist, grid, w_map=w_trmap, df=3.0
        ),
        "MEM_matched": mem_prior_density(
            h, n_hist, n_hist, grid, prior_exch=p_mem, backend=backend
        ),
    }


def _supplemental_default_priors(h, n_hist, n_D, grid, backend, methods):
    builders = {
        "rMAP": lambda: rmap_prior_density(h, n_hist, n_hist, grid, w_map=0.8),
        "CP_cal": lambda: commensurate_prior_density(
            h, n_hist, n_hist, grid, p_spike=0.5
        ),
        "MEM": lambda: mem_prior_density(
            h, n_hist, n_hist, grid, prior_exch=0.5, backend=backend
        ),
        "HS_PB": lambda: hs_pb_prior_density(h, n_hist, n_hist, grid, backend=backend),
        "UIP": lambda: uip_prior_density(h, n_hist, n_hist, n_D, grid, n_draws=256),
        "PP": lambda: pp_prior_density(h, n_hist, n_hist, grid),
    }
    return {method: builders[method]() for method in methods}


def _rct_treatment_thresholds(grid, posterior_tail, cutoff):
    # Invert the smooth posterior tail on four adjacent treatment nodes.
    # Interpolation on the log scale retains accuracy for high cutoffs.
    target = 1.0 - cutoff
    lower = np.zeros(posterior_tail.shape[:-1], dtype=int)
    crossing = np.full_like(lower, len(grid) - 1)
    while np.any(crossing - lower > 1):
        mid = (lower + crossing) // 2
        tail = np.take_along_axis(posterior_tail, mid[..., None], axis=-1)[..., 0]
        below = tail <= target
        crossing = np.where(below, mid, crossing)
        lower = np.where(below, lower, mid)
    if np.any((crossing < 2) | (crossing >= len(grid) - 1)):
        raise ValueError(
            f"RCT treatment threshold at cutoff {cutoff:g} is outside the grid"
        )
    nodes = crossing[..., None] + np.arange(-2, 2)
    x = np.log(np.take_along_axis(posterior_tail, nodes, axis=-1))
    y = grid[nodes]
    log_target = math.log(target)
    for order in range(1, 4):
        left, right = x[..., :-order], x[..., order:]
        y = (log_target - left) * y[..., 1:] + (right - log_target) * y[..., :-1]
        y /= right - left
    return y[..., 0]


def _evaluate_calibrated_rct(grid, backend, *, smoke=False, only_defaults=False):
    drifts = sorted(set(_RCT_DRIFTS).union(round(i * 0.15, 2) for i in range(-10, 11)))
    n_shared = len(drifts)
    zero = drifts.index(0)
    conflicts = {
        "local_neg": [-0.75, 0, 0],
        "local_pos": [0.75, 0, 0],
        "joint": [-1, -0.25, -0.25],
    }
    histories = np.array([[d] * 3 for d in drifts] + list(conflicts.values()))
    n_hist = np.array([60.0, 40.0, 30.0])
    z_control = np.linspace(-5.5, 5.5, 65 if smoke else 161)
    control_weights = np.exp(-0.5 * z_control**2) / math.sqrt(2 * math.pi)
    control_weights *= z_control[1] - z_control[0]
    control_weights[[0, -1]] *= 0.5
    lags = np.arange(1 - len(grid), len(grid)) * (grid[1] - grid[0])

    designs = {}
    for name, n_C, n_T, delta_alt in _RCT_DESIGNS:
        if only_defaults:
            calibrated_params = {
                "rMAP": {"w_rmap": 0.8},
                "CP_cal": {"p_spike": 0.5},
                "MEM": {"p_mem": 0.5},
                "HS_PB": {},
                "UIP": {},
                "PP": {"alpha_prior": [1.0, 1.0]},
            }
            priors = [
                _supplemental_default_priors(
                    h, n_hist, n_C, grid, backend, calibrated_params
                )
                for h in histories
            ]
        else:
            _, params = _supplemental_ess_match(n_hist, n_C, grid, backend)
            priors = [
                {
                    **_supplemental_priors(h, n_hist, n_C, grid, backend, **params),
                    "rUIP_pi35": _ruip_density(
                        h, n_hist, n_hist, n_C, grid, pi0=0.35, backend=backend
                    ),
                }
                for h in histories
            ]
            calibrated_params = {
                "NIP": {},
                "rUIP": {"pi0": _DEFAULT_PI0},
                "rUIP_pi35": {"pi0": 0.35},
                "rMAP_matched": {"w_rmap": params["w_rmap"]},
                "t_rMAP_matched": {"w_trmap": params["w_trmap"]},
                "MEM_matched": {"p_mem": params["p_mem"]},
            }
        y_control = z_control / math.sqrt(n_C)
        control_mass = np.exp(-0.5 * n_C * (grid - y_control[:, None]) ** 2)
        control_mass[:, [0, -1]] *= 0.5
        # The convolution gives Pr(theta_T <= theta_C | y_C, y_T) on the
        # treatment grid, integrating against each control posterior.
        tail_kernel = ndtr(-math.sqrt(n_T) * lags)
        se_diff = math.sqrt(1 / n_C + 1 / n_T)
        summary = {}
        for method, calibrated_param in calibrated_params.items():
            if method == "NIP":
                agreement_ess = 0.0

                def rates(cutoff, delta=0.0):
                    rate = ndtr(delta / se_diff - ndtri(cutoff))
                    return np.full(len(histories), rate)
            else:
                agreement_ess = elir_ess(
                    grid, priors[zero][method], 1.0, backend=backend
                )
                posterior_tail = np.empty((len(histories), len(y_control), len(grid)))
                for idx, prior in enumerate(priors):
                    mass = control_mass * prior[method]
                    mass /= mass.sum(axis=-1, keepdims=True)
                    posterior_tail[idx] = fftconvolve(
                        mass, tail_kernel[None, :], mode="same", axes=-1
                    )

                def rates(cutoff, delta=0.0):
                    threshold = _rct_treatment_thresholds(grid, posterior_tail, cutoff)
                    rejection = ndtr(math.sqrt(n_T) * (delta - threshold))
                    return np.sum(control_weights * rejection, axis=-1)

            def calibration_error(gamma):
                return rates(gamma)[:n_shared].max() - 0.025

            lo, hi = 0.95, 0.9999
            if only_defaults:
                # A strongly borrowing prior can need a cutoff above the
                # legacy bracket to control the same shared-drift maximum.
                if calibration_error(lo) < 0:
                    lo = 0.5
                while calibration_error(hi) > 0 and 1 - hi > 1e-12:
                    hi = 1 - (1 - hi) / 10
                if calibration_error(lo) < 0 or calibration_error(hi) > 0:
                    raise ValueError(
                        f"Cannot bracket the 2.5% cutoff for {name}, {method}"
                    )
            cutoff = bisect(
                calibration_error, lo, hi, xtol=5e-15 if only_defaults else 1e-10
            )
            row = {"agreement_ess": agreement_ess, "calibrated_param": calibrated_param}
            for prefix, gamma in (("", 0.975), ("cal_", cutoff)):
                type1, power = rates(gamma), rates(gamma, delta_alt)
                peak = zero if method == "NIP" else type1[:n_shared].argmax()
                row.update(
                    {
                        f"{prefix}t1e_0": float(type1[zero]),
                        f"{prefix}power_0": float(power[zero]),
                        f"{prefix}max_t1e_shared": float(type1[peak]),
                        f"{prefix}max_t1e_drift": drifts[peak],
                        f"{prefix}min_power_shared": float(power[:n_shared].min()),
                    }
                )
                for idx, label in enumerate(conflicts, start=n_shared):
                    row[f"{prefix}{label}_t1e"] = float(type1[idx])
                    row[f"{prefix}{label}_power"] = float(power[idx])
            summary[method] = {**row, "cutoff_25": cutoff}
        designs[name] = {
            "config": {
                "n_C": n_C,
                "n_T": n_T,
                "delta_alt": delta_alt,
                "n_hist": n_hist.tolist(),
            },
            "drift_grid": drifts,
            "summary": summary,
        }
        if not only_defaults:
            designs[name].update(
                matched_trmap_w=round(params["w_trmap"], 4),
                matched_trmap_weight=params["w_trmap"],
            )
    return designs


def _random_history_summary(draws, n_ess, nip_width, methods):
    means, covered, widths, ess = np.moveaxis(draws, -1, 0)
    sq_error = means**2
    mse = sq_error.mean(axis=(0, 1))
    nip_mse = mse[0]
    ratio = mse / nip_mse
    # The paired ratio influence uses the same current estimate for each
    # denominator. Independent placements are equal-weight strata.
    influence = (sq_error - sq_error[..., :1] * ratio) / nip_mse
    n_settings, n_rep = means.shape[:2]
    mcse_scale = n_settings * math.sqrt(n_rep)
    ratio_mcse = np.linalg.norm(influence.std(axis=1, ddof=1), axis=0) / mcse_scale
    coverage_mcse = np.linalg.norm(covered.std(axis=1, ddof=1), axis=0) / mcse_scale
    return {
        method: {
            "mse_ratio": float(ratio[idx]),
            "mse_ratio_mcse": float(ratio_mcse[idx]),
            "coverage_pct": float(100 * covered[..., idx].mean()),
            "coverage_mcse": float(100 * coverage_mcse[idx]),
            "width_ratio": float(widths[..., idx].mean() / nip_width),
            "mean_bias": float(means[..., idx].mean()),
            "mean_achieved_ess": float(ess[:, :n_ess, idx].mean()),
        }
        for idx, method in enumerate(methods)
    }


def _evaluate_random_history_gaussian(ess_grid, backend, smoke, *, only_defaults=False):
    seed = 20261211
    rng = np.random.default_rng(seed)
    n_rep = 40 if smoke else 1000
    n_ess = min(n_rep, 100)
    J = 100
    sd = J**-0.5
    nip_half_width = _Z975 * sd
    n_hist = np.array([120.0, 80.0, 50.0])
    grid = np.linspace(-3.5, 3.5, 701)
    fit_nodes = slice(
        (len(ess_grid) - len(grid)) // 2, (len(ess_grid) + len(grid)) // 2
    )
    methods = (
        "NIP",
        "rUIP",
        "rMAP",
        "rMAP_matched",
        "t_rMAP_matched",
        "MEM_matched",
        "UIP",
    )
    if only_defaults:
        methods = ("NIP", *_B8_RANDOM_ADDITIONS)
    else:
        target, params = _supplemental_ess_match(n_hist, J, ess_grid, backend)
    settings = (
        ("Agreement", 0.0, np.zeros((1, 3))),
        ("Local outlier (+0.75, rotated)", 0.0, 0.75 * np.eye(3)),
        ("Shared shift (+0.45)", 0.45, np.zeros((1, 3))),
        ("Opposite-sign joint (+0.25, -0.75)", 0.25, np.array([[-0.75, 0, 0]])),
    )
    regimes = {}
    for label, drift, shifts in settings:
        draws = np.zeros((len(shifts), n_rep, len(methods), 4))
        for idx, shift in enumerate(shifts):
            histories = drift + shift + rng.normal(size=(n_rep, 3)) / np.sqrt(n_hist)
            y = rng.normal(size=n_rep) * sd
            draws[idx, :, 0, 0] = y
            draws[idx, :, 0, 1] = np.abs(y) <= nip_half_width
            draws[idx, :, 0, 2] = 2 * nip_half_width
            for rep, (h, current) in enumerate(zip(histories, y, strict=True)):
                measure_ess = rep < n_ess
                prior_grid = ess_grid if measure_ess else grid
                priors = _supplemental_default_priors(
                    h,
                    n_hist,
                    J,
                    prior_grid,
                    backend,
                    methods[1:] if only_defaults else ("rMAP", "UIP"),
                )
                if not only_defaults:
                    priors.update(
                        _supplemental_priors(
                            h, n_hist, J, prior_grid, backend, **params
                        )
                    )
                for col, method in enumerate(methods[1:], start=1):
                    density = priors[method]
                    ess = (
                        elir_ess(ess_grid, density, 1.0, backend=backend)
                        if measure_ess
                        else 0.0
                    )
                    fit_density = density[fit_nodes] if measure_ess else density
                    mean, _, lo, hi = gaussian_posterior_batch(
                        grid, fit_density, [current], J, backend=backend
                    )
                    draws[idx, rep, col] = (
                        mean[0],
                        lo[0] <= 0 <= hi[0],
                        hi[0] - lo[0],
                        ess,
                    )

        result = {
            "delta_G": drift,
            "n_rep": n_rep * len(shifts),
            "n_ess_rep": n_ess * len(shifts),
            "metrics": _random_history_summary(
                draws, n_ess, 2 * nip_half_width, methods
            ),
        }
        if len(shifts) == 1:
            result["delta"] = shifts[0].tolist()
        else:
            result["per_source"] = [
                {
                    "source": idx + 1,
                    "J_hist": int(n_hist[idx]),
                    "delta": shift.tolist(),
                    "n_rep": n_rep,
                    "n_ess_rep": n_ess,
                    "metrics": _random_history_summary(
                        draws[idx : idx + 1], n_ess, 2 * nip_half_width, methods
                    ),
                }
                for idx, shift in enumerate(shifts)
            ]
        regimes[label] = result
    result = {
        "config": {
            "J": J,
            "K": len(n_hist),
            "J_hist": n_hist.tolist(),
            "theta": 0.0,
            "n_rep": n_rep,
            "seed": seed,
        },
        "regimes": regimes,
    }
    if not only_defaults:
        result.update(agreement_ess=target, calibrated_params=params)
    return result


def evaluate_rct_calibrated_and_random_history(*, backend="auto", smoke=False):
    """Block 8: deterministic RCT error calibration and prospective history draws."""
    active_backend = resolve_backend(backend)
    ess_grid = np.linspace(-9.0, 9.0, 1801)
    return {
        "rct_error_calibrated": _evaluate_calibrated_rct(
            ess_grid, active_backend, smoke=smoke
        ),
        "random_history_gaussian": _evaluate_random_history_gaussian(
            ess_grid, active_backend, smoke
        ),
    }


# Endpoint benchmark and trial-specific simulation designs (Blocks 6 and 7)

_METHODS = ("NIP", "PP", "CP", "rMAP", "rMAP_matched", "UIP", "rUIP")
_B6_DEFAULTS = ("NIP", "rUIP", "rMAP", "CP_active", "MEM", "HS_PB", "UIP", "PP")
_SCHEMA_B6 = "route-b-b6-v1"
_SCHEMA_B7 = "route-b-b7-v1"


@dataclass(frozen=True)
class _Scenario:
    scenario_id: str
    family: str
    profile: str
    delta_g: float
    local: tuple[float, float, float]
    stratum: str
    focal_source: int | None = None
    stress: str | None = None
    current_information: float = 100.0


def _prior_density(
    method: str,
    h: np.ndarray,
    J: np.ndarray,
    n: np.ndarray,
    n_D: int,
    grid: np.ndarray,
    *,
    backend: str,
    seed: int,
    matched_weight: float | None,
    smoke: bool,
    floor_mult: float = 1.0,
) -> np.ndarray:
    if method == "NIP":
        return np.ones_like(grid)
    if method == "PP":
        return np.asarray(
            pp_prior_density(h, J, n, grid, base_var_mult=10.0),
            float,
        )
    if method in ("CP", "CP_active"):
        return np.asarray(
            commensurate_prior_density(
                h, J, n, grid, p_spike=0.5 if method == "CP_active" else 0.01
            ),
            float,
        )
    if method == "MEM":
        return mem_prior_density(h, J, n, grid, prior_exch=0.5, backend=backend)
    if method == "HS_PB":
        return hs_pb_prior_density(h, J, n, grid, backend=backend)
    if method in ("rMAP", "rMAP_matched"):
        weight = 0.8 if method == "rMAP" else float(matched_weight)
        return np.asarray(
            rmap_prior_density(h, J, n, grid, w_map=weight),
            float,
        )
    if method == "UIP":
        return np.asarray(
            uip_prior_density(
                h,
                J,
                n,
                n_D,
                grid,
                n_draws=64 if smoke else 512,
                seed=seed,
            ),
            float,
        )
    if method == "rUIP":
        return np.asarray(
            prior_density_on_grid(
                h,
                J,
                n,
                n_D,
                grid,
                pi0=0.5,
                nu=3.0,
                floor_mult=floor_mult,
                backend=backend,
            ),
            float,
        )
    raise ValueError(f"unknown method: {method}")


def _simulate_cox_batch(theta, n, n_rep, rng, *, stress, target_events):
    arms = np.arange(n) < n // 2
    target = rng.exponential(size=(n_rep, n))
    if stress == "time_varying_hr":
        cut = 0.8
        early = np.exp(arms * (theta + 0.55))
        late = np.exp(arms * (theta - 0.55))
        event_time = np.where(
            target <= early * cut, target / early, cut + (target - early * cut) / late
        )
    elif stress == "weibull_unequal_censoring":
        event_time = (target / np.exp(theta * arms)) ** (1 / 1.6)
    else:
        event_time = target / np.exp(theta * arms)
    if target_events is not None:
        hazard = math.exp(theta)
        treated_fraction = (n // 2) / n
        target_fraction = target_events / n
        # Solve the exponential competing-risk event fraction for the censor rate.
        b = target_fraction * (1 + hazard) - (
            1 - treated_fraction + treated_fraction * hazard
        )
        discriminant = b * b + 4 * target_fraction * hazard * (1 - target_fraction)
        censor_rate = (-b + math.sqrt(discriminant)) / (2 * target_fraction)
    elif stress == "weibull_unequal_censoring":
        censor_rate = np.where(arms, 0.75, 0.25)
    else:
        censor_rate = 3.0 / 7.0
    censor_time = rng.exponential(size=(n_rep, n)) / censor_rate
    events = event_time <= censor_time
    risks = cox_failure_risks(np.minimum(event_time, censor_time), events, arms)
    return risks, events.sum(axis=1)


def _profile_information(profile: str) -> np.ndarray:
    return np.array(
        [300.0, 50.0, 80.0] if profile == "high_precision" else [120.0, 80.0, 50.0]
    )


def _scenario_roster() -> list[_Scenario]:
    scenarios: list[_Scenario] = []
    for profile in ("standard", "high_precision"):
        scenarios.append(
            _Scenario(
                f"COMP-{profile}",
                "Compatible",
                profile,
                0.0,
                (0.0, 0.0, 0.0),
                "compatible",
            )
        )
        for value in (0.15, 0.30, 0.45, 0.60, 0.90):
            for sign in (-1.0, 1.0):
                dg = sign * value
                scenarios.append(
                    _Scenario(
                        f"SHARED-{profile}-{dg:+.2f}",
                        "Shared",
                        profile,
                        dg,
                        (0.0, 0.0, 0.0),
                        "small_moderate" if value <= 0.45 else "large",
                    )
                )
        for idx, value in enumerate((-0.75, -0.45, -0.25, 0.25, 0.45, 0.75)):
            focal = idx % 3
            local = [0.0, 0.0, 0.0]
            local[focal] = value
            scenarios.append(
                _Scenario(
                    f"LOCAL-{profile}-S{focal + 1}-{value:+.2f}",
                    "Local",
                    profile,
                    0.0,
                    tuple(local),
                    "small_moderate" if abs(value) <= 0.45 else "large",
                    focal + 1,
                )
            )
    joint = list(product((-0.25, -0.15, 0.15, 0.25), (-0.75, -0.45, 0.45, 0.75)))
    for idx, (dg, value) in enumerate(joint):
        profile = "standard" if idx % 2 == 0 else "high_precision"
        focal = idx % 3
        local = [0.0, 0.0, 0.0]
        local[focal] = value
        scenarios.append(
            _Scenario(
                f"JOINT-{profile}-S{focal + 1}-{dg:+.2f}-{value:+.2f}",
                "Joint",
                profile,
                dg,
                tuple(local),
                "small_moderate" if abs(value) <= 0.45 else "large",
                focal + 1,
            )
        )
    return scenarios


def _stress_roster(outcome: str) -> list[_Scenario]:
    if outcome == "Continuous":
        return [
            _Scenario(
                "STRESS-G-J5-SHARED+0.60",
                "Stress",
                "stress",
                0.60,
                (0.0, 0.0, 0.0),
                "stress",
                stress="gaussian_low_information",
                current_information=5.0,
            ),
            _Scenario(
                "STRESS-G-J10-SHARED+0.60",
                "Stress",
                "stress",
                0.60,
                (0.0, 0.0, 0.0),
                "stress",
                stress="gaussian_low_information",
                current_information=10.0,
            ),
            _Scenario(
                "STRESS-G-MAJORITY+0.60-FIXED",
                "Stress",
                "stress",
                0.0,
                (0.60, 0.60, 0.0),
                "stress",
                3,
                "shifted_majority_fixed",
            ),
            _Scenario(
                "STRESS-G-MAJORITY+0.60-ROTATED",
                "Stress",
                "stress",
                0.0,
                (0.0, 0.60, 0.60),
                "stress",
                1,
                "shifted_majority_rotated",
            ),
            _Scenario(
                "STRESS-G-SHARED+0.90",
                "Stress",
                "stress",
                0.90,
                (0.0, 0.0, 0.0),
                "stress",
            ),
            _Scenario(
                "STRESS-G-SHARED-0.90",
                "Stress",
                "stress",
                -0.90,
                (0.0, 0.0, 0.0),
                "stress",
            ),
            _Scenario(
                "STRESS-G-T5-COMPATIBLE",
                "Stress",
                "stress",
                0.0,
                (0.0, 0.0, 0.0),
                "stress",
                stress="t5",
            ),
            _Scenario(
                "STRESS-G-T5-SHARED+0.45",
                "Stress",
                "stress",
                0.45,
                (0.0, 0.0, 0.0),
                "stress",
                stress="t5",
            ),
            _Scenario(
                "STRESS-G-CURRENT-VARx4",
                "Stress",
                "stress",
                0.0,
                (0.0, 0.0, 0.0),
                "stress",
                stress="current_variance_x4",
                current_information=25.0,
            ),
        ]
    if outcome == "Binary":
        return [
            _Scenario(
                "STRESS-B-CLUSTER-ICC0.08",
                "Stress",
                "stress",
                0.0,
                (0.0, 0.0, 0.0),
                "stress",
                stress="binary_clustered",
            ),
            _Scenario(
                "STRESS-B-RARE-THETA-3.5",
                "Stress",
                "stress",
                0.0,
                (0.0, 0.0, 0.0),
                "stress",
                stress="binary_rare",
            ),
        ]
    return [
        _Scenario(
            "STRESS-S-TIME-VARYING-HR",
            "Stress",
            "stress",
            0.0,
            (0.0, 0.0, 0.0),
            "stress",
            stress="time_varying_hr",
        ),
        _Scenario(
            "STRESS-S-WEIBULL-UNEQUAL-CENSOR",
            "Stress",
            "stress",
            0.0,
            (0.0, 0.0, 0.0),
            "stress",
            stress="weibull_unequal_censoring",
        ),
    ]


def _binary_count(
    n: int, probability: float, rng: np.random.Generator, *, clustered: bool
) -> int:
    if not clustered:
        return int(rng.binomial(n, probability))
    rho, cluster_size = 0.08, 10
    concentration = 1.0 / rho - 1.0
    sizes = np.full(math.ceil(n / cluster_size), cluster_size, dtype=int)
    sizes[-1] = n - int(np.sum(sizes[:-1]))
    cluster_p = rng.beta(
        probability * concentration,
        (1.0 - probability) * concentration,
        size=len(sizes),
    )
    return int(np.sum(rng.binomial(sizes, cluster_p)))


def _grid_for(
    outcome: str,
    expected_h: np.ndarray,
    truth: float,
    current_information: float,
    *,
    smoke: bool,
) -> np.ndarray:
    unit_scale = max(1.0, _Z975 / math.sqrt(max(current_information, 1e-8)))
    lo = min(float(np.min(expected_h)), truth) - 8.0 * unit_scale
    hi = max(float(np.max(expected_h)), truth) + 8.0 * unit_scale
    if outcome == "Binary":
        lo, hi = min(lo, -12.0), max(hi, 6.0)
    elif outcome == "Survival":
        lo, hi = min(lo, -6.0), max(hi, 6.0)
    return np.linspace(lo, hi, 501 if smoke else 2001)


def _design_for_scenario(
    outcome: str, scenario: _Scenario
) -> tuple[float, np.ndarray, np.ndarray, int, float]:
    target_J = _profile_information(
        "standard" if scenario.profile == "stress" else scenario.profile
    )
    if outcome == "Continuous":
        theta = 0.0
        n = target_J.astype(int)
        n_D = (
            100
            if scenario.stress == "current_variance_x4"
            else max(2, int(round(scenario.current_information)))
        )
        return theta, target_J, n.astype(float), n_D, scenario.current_information
    if outcome == "Binary":
        theta = -3.5 if scenario.stress == "binary_rare" else math.log(0.4 / 0.6)
        reference_info = 0.24
        n = np.rint(target_J / reference_info).astype(int)
        n_D = int(round(100.0 / reference_info))
        return theta, target_J, n.astype(float), n_D, n_D * expit(theta) * expit(-theta)
    theta = 0.0
    n = (2 * np.ceil(target_J / 0.175 / 2.0)).astype(int)
    n_D = int(2 * math.ceil((scenario.current_information / 0.175) / 2.0))
    return theta, target_J, n.astype(float), n_D, scenario.current_information


def _current_loglik_batch(
    outcome: str,
    grid: np.ndarray,
    truth: float,
    n_D: int,
    current_information: float,
    n_rep: int,
    rng: np.random.Generator,
    *,
    stress: str | None,
) -> tuple[np.ndarray, dict[str, Any]]:
    if outcome == "Continuous":
        if stress == "t5":
            y = truth + math.sqrt(3.0 / 5.0) * student_t.rvs(
                5, size=n_rep, random_state=rng
            ) / math.sqrt(current_information)
        else:
            y = rng.normal(truth, 1.0 / math.sqrt(current_information), size=n_rep)
        loglik = -0.5 * current_information * (grid[None, :] - y[:, None]) ** 2
        return loglik, {"current_estimate": y}
    if outcome == "Binary":
        probability = float(expit(truth))
        if stress == "binary_clustered":
            counts = np.array(
                [
                    _binary_count(n_D, probability, rng, clustered=True)
                    for _ in range(n_rep)
                ]
            )
        else:
            counts = rng.binomial(n_D, probability, size=n_rep)
        loglik = -counts[:, None] * np.logaddexp(0.0, -grid[None, :]) - (n_D - counts)[
            :, None
        ] * np.logaddexp(0.0, grid[None, :])
        return loglik, {"current_events": counts}
    target_events = 124 if stress == "clinical_bcirg124" else None
    loglik = np.empty((n_rep, len(grid)))
    events, estimates, information = [], [], []
    for start in range(0, n_rep, 128):
        end = min(start + 128, n_rep)
        risks, failures = _simulate_cox_batch(
            truth, n_D, end - start, rng, stress=stress, target_events=target_events
        )
        loglik[start:end] = cox_loglik_batch(grid, *risks)
        mle, info = cox_mle_batch(*risks)
        estimates.append(mle)
        information.append(info)
        events.append(failures)
    return loglik, {
        "current_failures": np.concatenate(events),
        "current_estimate": np.concatenate(estimates),
        "current_information": np.concatenate(information),
    }


def _matched_rmap_weight(
    h: np.ndarray,
    J: np.ndarray,
    n: np.ndarray,
    n_D: int,
    grid: np.ndarray,
    unit_information: float,
    *,
    backend: str,
) -> float:
    ruip = _prior_density(
        "rUIP",
        h,
        J,
        n,
        n_D,
        grid,
        backend=backend,
        seed=0,
        matched_weight=None,
        smoke=False,
    )
    target = float(elir_ess(grid, ruip, unit_information, backend=backend))
    return float(
        match_rmap_weight_by_elir_ess(
            h, J, n, grid, target, unit_information, backend=backend
        )
    )


def _summarize_method(
    estimates: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    truth: float,
    nip_mse: float,
    nip_width: float,
) -> dict[str, Any]:
    ok = np.isfinite(estimates) & np.isfinite(lower) & np.isfinite(upper)
    error = estimates[ok] - truth
    width = upper[ok] - lower[ok]
    mse = float(np.mean(error**2)) if len(error) else math.nan
    mean_width = float(np.mean(width)) if len(width) else math.nan
    return {
        "mse": mse,
        "mse_ratio": mse / nip_mse if nip_mse > 0 else math.nan,
        "coverage": float(np.mean((lower[ok] <= truth) & (truth <= upper[ok])))
        if len(error)
        else math.nan,
        "width": mean_width,
        "width_ratio": mean_width / nip_width if nip_width > 0 else math.nan,
        "bias": float(np.mean(error)) if len(error) else math.nan,
        "mcse_mse": float(np.std(error**2, ddof=1) / math.sqrt(len(error)))
        if len(error) > 1
        else 0.0,
        "failures": int(len(estimates) - np.sum(ok)),
    }


def _evaluate_cell(
    outcome: str,
    expected_h: np.ndarray,
    target_J: np.ndarray,
    n_hist: np.ndarray,
    n_D: int,
    truth: float,
    current_information: float,
    *,
    n_rep: int,
    rng: np.random.Generator,
    backend: str,
    smoke: bool,
    stress: str | None,
    methods=_METHODS,
) -> tuple[dict[str, dict[str, Any]], dict[str, np.ndarray], float]:
    grid = _grid_for(outcome, expected_h, truth, current_information, smoke=smoke)
    if outcome == "Continuous":
        unit_D = current_information / n_D
    elif outcome == "Binary":
        unit_D = float(expit(truth) * expit(-truth))
    else:
        unit_D = max(current_information / n_D, 1e-8)
    matched = 0.0
    if "rMAP_matched" in methods:
        matched = _matched_rmap_weight(
            expected_h, target_J, n_hist, n_D, grid, unit_D, backend=backend
        )
    loglik, _ = _current_loglik_batch(
        outcome, grid, truth, n_D, current_information, n_rep, rng, stress=stress
    )
    estimates: dict[str, np.ndarray] = {}
    lowers: dict[str, np.ndarray] = {}
    uppers: dict[str, np.ndarray] = {}
    # Historical summaries are fixed by the scenario.  Each prior is therefore
    # constructed exactly once and all paired current replicates update it in a
    # vectorized grid calculation.
    # Advance the legacy prior seed stream even when replaying a subset.
    for method in (*_METHODS, *_B6_ADDITIONS):
        seed = int(rng.integers(0, 2**32 - 1))
        if method not in methods:
            continue
        prior = _prior_density(
            method,
            expected_h,
            target_J,
            n_hist,
            n_D,
            grid,
            backend=backend,
            seed=seed,
            matched_weight=matched,
            smoke=smoke,
        )
        if method == "NIP" and outcome == "Binary":
            # Jeffreys' prior is proper on the logit scale, including zero counts.
            prior = np.sqrt(expit(grid) * expit(-grid))
        estimates[method], lowers[method], uppers[method] = posterior_batch(
            grid, prior, loglik
        )

    nip_error = estimates["NIP"] - truth
    nip_ok = np.isfinite(nip_error)
    nip_mse = float(np.mean(nip_error[nip_ok] ** 2)) if np.any(nip_ok) else math.nan
    nip_w = uppers["NIP"] - lowers["NIP"]
    nip_width = float(np.nanmean(nip_w))
    summary = {
        method: _summarize_method(
            estimates[method],
            lowers[method],
            uppers[method],
            truth,
            nip_mse,
            nip_width,
        )
        for method in methods
    }
    squared_error = {m: (estimates[m] - truth) ** 2 for m in methods}
    return summary, squared_error, matched


def _direction(
    delta_g: float, local: tuple[float, float, float]
) -> tuple[str, bool, bool]:
    nonzero = [x for x in local if abs(x) > 1e-12]
    if not nonzero and abs(delta_g) <= 1e-12:
        return "none", False, False
    if not nonzero or abs(delta_g) <= 1e-12:
        return ("mixed" if len(nonzero) > 1 else "none"), False, False
    products = np.sign(delta_g) * np.sign(nonzero)
    same, opposite = bool(np.all(products > 0)), bool(np.all(products < 0))
    return "same" if same else "opposite" if opposite else "mixed", same, opposite


def _prior_moments(grid: np.ndarray, density: np.ndarray) -> tuple[float, float]:
    density = np.maximum(np.asarray(density, float), 1e-300)
    density /= float(trapezoid(density, grid))
    mean = float(trapezoid(grid * density, grid))
    variance = float(trapezoid((grid - mean) ** 2 * density, grid))
    return mean, variance


def _rmap_floor_mechanism(
    h: np.ndarray,
    J: np.ndarray,
    n: np.ndarray,
    grid: np.ndarray,
    *,
    n_D: int = 100,
    y: float = 0.0,
    J_D: float = 100.0,
    w_map: float = 0.8,
) -> tuple[np.ndarray, float, float, float]:
    """Exact rMAP branch mixture with the design variance added to every branch."""
    J_plus = float(np.sum(J))
    h_bar = float(np.sum(J * h) / J_plus)
    v_U = float(np.sum(n) / J_plus)
    tau_scale = math.sqrt(v_U) / 2.0
    nodes, quadrature = np.polynomial.legendre.leggauss(48)
    tau_max = 6.0 * tau_scale
    tau = 0.5 * tau_max * (nodes + 1.0)
    dw = 0.5 * tau_max * quadrature
    precision = 1.0 / (1.0 / J[None, :] + tau[:, None] ** 2)
    total = np.sum(precision, axis=1)
    means = np.sum(precision * h[None, :], axis=1) / total
    variances = 1.0 / total + tau**2
    log_tau = (
        0.5 * np.sum(np.log(precision), axis=1)
        - 0.5 * np.log(total)
        - 0.5 * np.sum(precision * (h[None, :] - means[:, None]) ** 2, axis=1)
        - 0.5 * (tau / tau_scale) ** 2
        + np.log(dw)
    )
    tau_weights = np.exp(log_tau - logsumexp(log_tau))
    component_weights = np.r_[w_map * tau_weights, 1.0 - w_map]
    component_means = np.r_[means, h_bar]
    component_variances = np.r_[variances, v_U]
    variance_floor = 1.0 / (n_D * weighted_median_unit_information(J, n))
    component_variances = component_variances + variance_floor
    density = np.sum(
        component_weights[:, None]
        * np.exp(
            -0.5
            * (grid[None, :] - component_means[:, None]) ** 2
            / component_variances[:, None]
        )
        / np.sqrt(2.0 * np.pi * component_variances[:, None]),
        axis=0,
    )
    density /= float(trapezoid(density, grid))
    v_current = 1.0 / J_D
    predictive_variance = component_variances + v_current
    log_posterior_branch = (
        np.log(component_weights)
        - 0.5 * np.log(2.0 * np.pi * predictive_variance)
        - 0.5 * (y - component_means) ** 2 / predictive_variance
    )
    posterior_branch = np.exp(log_posterior_branch - logsumexp(log_posterior_branch))
    alpha = v_current / predictive_variance
    alpha_bar = float(np.dot(posterior_branch, alpha))
    prior_mean, prior_variance = _prior_moments(grid, density)
    return density, prior_mean, prior_variance, alpha_bar


def _source_weights(
    h: np.ndarray,
    J: np.ndarray,
    n: np.ndarray,
    n_D: int,
    y: float,
    J_D: float,
    *,
    floor_mult: float,
    order: int,
) -> tuple[np.ndarray, float]:
    weights, mean = gaussian_source_weights(
        h,
        J,
        n,
        n_D,
        y,
        J_D,
        pi0=0.5,
        floor_mult=floor_mult,
        order=order,
    )
    return np.asarray(weights, float), float(mean)


def _mechanism_curves(*, backend: str, smoke: bool) -> dict[str, Any]:
    curves: list[dict[str, Any]] = []
    drift_grid = np.linspace(-0.9, 0.9, 13)
    focal_grid = np.linspace(-0.75, 0.75, 13)
    # Two one-dimensional diagnostics: common drift with no focal conflict,
    # then focal conflict at zero common drift.  The duplicated origin is
    # removed so each (delta_G, focal_delta) pair is unique.
    mechanism_points = [(float(x), 0.0) for x in drift_grid]
    mechanism_points += [(0.0, float(x)) for x in focal_grid if abs(x) > 1e-12]
    for profile in ("standard", "high_precision"):
        J = _profile_information(profile)
        n = J.copy()
        for delta_g, focal_delta in mechanism_points:
            h = np.full(3, delta_g)
            h[0] += focal_delta
            grid = _grid_for("Continuous", h, 0.0, 100.0, smoke=smoke)
            for method, floor_mult in (("rUIP", 1.0), ("rUIP_floor0", 0.0)):
                density = _prior_density(
                    "rUIP",
                    h,
                    J,
                    n,
                    100,
                    grid,
                    backend=backend,
                    seed=0,
                    matched_weight=None,
                    smoke=smoke,
                    floor_mult=floor_mult,
                )
                prior_mean, prior_variance = _prior_moments(grid, density)
                weights, reconstructed = _source_weights(
                    h,
                    J,
                    n,
                    100,
                    0.0,
                    100.0,
                    floor_mult=floor_mult,
                    order=8 if smoke else 24,
                )
                curves.append(
                    {
                        "profile": profile,
                        "delta_G": float(delta_g),
                        "focal_delta": float(focal_delta),
                        "method": method,
                        "W1": float(weights[0]),
                        "W2": float(weights[1]),
                        "W3": float(weights[2]),
                        "reconstructed_mean": reconstructed,
                        "prior_mean": prior_mean,
                        "prior_variance": prior_variance,
                        "alpha_bar": float(weights.sum()),
                    }
                )
            density, prior_mean, prior_variance, alpha_bar = _rmap_floor_mechanism(
                h, J, n, grid, n_D=100, y=0.0, J_D=100.0, w_map=0.8
            )
            curves.append(
                {
                    "profile": profile,
                    "delta_G": float(delta_g),
                    "focal_delta": float(focal_delta),
                    "method": "rMAP",
                    "prior_mean": prior_mean,
                    "prior_variance": prior_variance,
                    "alpha_bar": alpha_bar,
                }
            )
    definition = (
        "W1-W3 are posterior source coefficients from "
        "numerics.gaussian_source_weights at y=0 and J_D=100; reconstructed_mean "
        "is returned by the same exact configuration/scale-mixture integration. "
        "For rMAP, alpha_bar is the posterior expected Gaussian shrinkage after "
        "adding 1/(n_D I_star) to every MAP and robust mixture branch."
    )
    return {"curves": curves, "definition": definition}


def _paired_mse_bootstrap(cell, n_boot, rng):
    errors = np.stack(list(cell.values()))
    n_rep = errors.shape[1]
    estimates = np.empty((n_boot, len(errors)))
    for start in range(0, n_boot, 64):
        end = min(start + 64, n_boot)
        indices = rng.integers(n_rep, size=(end - start, n_rep))
        estimates[start:end] = errors[:, indices].mean(axis=-1).T
    return errors.mean(axis=1), estimates


def _ratio_record(point, draws, reference, methods):
    numerator = methods.index("rUIP")
    denominator = methods.index(reference)
    lo, hi = np.quantile(draws[:, numerator] / draws[:, denominator], [0.025, 0.975])
    return {
        "method": "rUIP",
        "reference": reference,
        "estimate": float(point[numerator] / point[denominator]),
        "ci_lower": float(lo),
        "ci_upper": float(hi),
    }


def _overall_risk_ratios(
    primary, bootstrap_rep, rng, methods=_METHODS, references=None
):
    """Resample paired replicates within cells, then combine cell and family risks."""
    if references is None:
        references = [method for method in methods if method != "rUIP"]
    raw, standardized_point, standardized_draws = [], [], []
    for outcome, cells in primary.items():
        samples = [_paired_mse_bootstrap(cell, bootstrap_rep, rng) for _, cell in cells]
        point = np.stack([p for p, _ in samples])
        draws = np.stack([d for _, d in samples])
        for ref in references:
            raw.append(
                {
                    "outcome": outcome,
                    **_ratio_record(
                        point.mean(axis=0), draws.mean(axis=0), ref, methods
                    ),
                }
            )
        families = np.array([scenario.family for scenario, _ in cells])
        for family in np.unique(families):
            within_family = families == family
            p = point[within_family].mean(axis=0)
            d = draws[within_family].mean(axis=0)
            standardized_point.append(p / p[0])
            standardized_draws.append(d / d[:, :1])
    point = np.mean(standardized_point, axis=0)
    draws = np.mean(standardized_draws, axis=0)
    standardized = [_ratio_record(point, draws, ref, methods) for ref in references]
    return raw, standardized


def _family_summary(
    records: list[dict[str, Any]], methods=_METHODS
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    by_family = sorted({r["family"] for r in records if r["family"] != "Stress"})
    keys = sorted({(r["family"], r["profile"]) for r in records})
    keys.extend((family, "all") for family in by_family)
    for family, profile in keys:
        subset = [
            r
            for r in records
            if r["family"] == family and (profile == "all" or r["profile"] == profile)
        ]
        for method in methods:
            metrics = [r["methods"][method] for r in subset]
            mse = float(np.mean([m["mse"] for m in metrics]))
            nip_mse = float(np.mean([r["methods"]["NIP"]["mse"] for r in subset]))
            width = float(np.mean([m["width"] for m in metrics]))
            nip_width = float(np.mean([r["methods"]["NIP"]["width"] for r in subset]))
            rows.append(
                {
                    "family": family,
                    "profile": profile,
                    "method": method,
                    "mse": mse,
                    "mse_ratio": mse / nip_mse,
                    "coverage": float(np.mean([m["coverage"] for m in metrics])),
                    "width": width,
                    "width_ratio": width / nip_width,
                    "n_scenarios": len(subset),
                }
            )
    return rows


def evaluate_tri_outcome_benchmark(
    *, n_rep: int = 1000, seed: int, backend: str = "auto", smoke: bool = False
) -> dict[str, Any]:
    """Evaluate Route B block 6 across continuous, binary, and survival outcomes.

    ``smoke=True`` retains the complete scenario roster while using up to eight paired
    replications per cell and 20 paired bootstrap draws.  The production path
    uses 2,000 paired bootstrap draws.
    """
    if int(n_rep) != n_rep or n_rep <= 0:
        raise ValueError("n_rep must be a positive integer")
    if not isinstance(smoke, bool):
        raise TypeError("smoke must be bool")
    active_backend = resolve_backend(backend)
    n_used = min(int(n_rep), 8) if smoke else int(n_rep)
    bootstrap_rep = 20 if smoke else 2000
    master = np.random.default_rng(seed)
    roster = _scenario_roster()
    outputs: dict[str, Any] = {}
    raw_primary: dict[str, list[tuple[_Scenario, dict[str, np.ndarray]]]] = {}
    stress_ids: list[str] = []

    for outcome in ("Continuous", "Binary", "Survival"):
        records: list[dict[str, Any]] = []
        raw_primary[outcome] = []
        for scenario in roster + _stress_roster(outcome):
            theta, target_J, n_hist, n_D, current_J = _design_for_scenario(
                outcome, scenario
            )
            expected_h = theta + scenario.delta_g + np.asarray(scenario.local, float)
            cell_seed = int(master.integers(0, 2**63 - 1))
            methods, squared_error, _ = _evaluate_cell(
                outcome,
                expected_h,
                target_J,
                n_hist,
                n_D,
                theta,
                current_J,
                n_rep=n_used,
                rng=np.random.default_rng(cell_seed),
                backend=active_backend,
                smoke=smoke,
                stress=scenario.stress,
            )
            direction, same, opposite = _direction(scenario.delta_g, scenario.local)
            records.append(
                {
                    "scenario_id": scenario.scenario_id,
                    "family": scenario.family,
                    "profile": scenario.profile,
                    "delta_G": float(scenario.delta_g),
                    "delta": [float(x) for x in scenario.local],
                    "direction": direction,
                    "same_direction": same,
                    "opposite_direction": opposite,
                    "stratum": scenario.stratum,
                    "focal_source": scenario.focal_source,
                    "n_rep": n_used,
                    "methods": methods,
                }
            )
            if scenario.family != "Stress":
                raw_primary[outcome].append((scenario, squared_error))
            else:
                stress_ids.append(scenario.scenario_id)
        outputs[outcome] = {
            "scenarios": records,
            "family_summary": _family_summary(records),
        }

    r_raw, r_std = _overall_risk_ratios(raw_primary, bootstrap_rep, master)

    winners: list[dict[str, str]] = []
    for outcome, entries in raw_primary.items():
        for scenario, cell in entries:
            mse = {m: float(np.nanmean(cell[m])) for m in ("NIP", "rMAP", "rUIP")}
            beats_nip, beats_rmap = mse["rUIP"] < mse["NIP"], mse["rUIP"] < mse["rMAP"]
            label = (
                "Both"
                if beats_nip and beats_rmap
                else "NIP only"
                if beats_nip
                else "rMAP only"
                if beats_rmap
                else "Neither"
            )
            winners.append(
                {
                    "outcome": outcome,
                    "scenario_id": scenario.scenario_id,
                    "comparison": "rUIP_vs_rMAP",
                    "winner": label,
                }
            )

    winner_counts: list[dict[str, Any]] = []
    for outcome in ("Continuous", "Binary", "Survival", "All"):
        subset = (
            winners
            if outcome == "All"
            else [x for x in winners if x["outcome"] == outcome]
        )
        for label in ("Both", "NIP only", "rMAP only", "Neither"):
            winner_counts.append(
                {
                    "outcome": outcome,
                    "winner": label,
                    "count": sum(x["winner"] == label for x in subset),
                }
            )

    local_strata: list[dict[str, Any]] = []
    for outcome in ("Continuous", "Binary", "Survival"):
        local_records = [
            row for row in outputs[outcome]["scenarios"] if row["family"] == "Local"
        ]
        for stratum in ("small_moderate", "large"):
            subset = [row for row in local_records if row["stratum"] == stratum]
            for method in _METHODS:
                mse = float(np.mean([row["methods"][method]["mse"] for row in subset]))
                nip_mse = float(
                    np.mean([row["methods"]["NIP"]["mse"] for row in subset])
                )
                width = float(
                    np.mean([row["methods"][method]["width"] for row in subset])
                )
                nip_width = float(
                    np.mean([row["methods"]["NIP"]["width"] for row in subset])
                )
                local_strata.append(
                    {
                        "outcome": outcome,
                        "stratum": stratum,
                        "method": method,
                        "mse_ratio": mse / nip_mse,
                        "coverage": float(
                            np.mean(
                                [row["methods"][method]["coverage"] for row in subset]
                            )
                        ),
                        "width_ratio": width / nip_width,
                        "n_scenarios": len(subset),
                    }
                )

    mechanism = _mechanism_curves(backend=active_backend, smoke=smoke)
    limitations = [
        "Operating characteristics are conditional on each fixed scenario history; only matched current-study datasets are regenerated across replications.",
        "The time-varying-hazard stress reports coverage for the generating log-HR center even though a misspecified proportional-hazards fit targets a risk-set-weighted average.",
    ]
    return {
        "schema_version": _SCHEMA_B6,
        "config": {
            "n_rep_requested": int(n_rep),
            "n_rep_used": n_used,
            "seed": int(seed),
            "backend_requested": backend,
            "backend_used": active_backend,
            "smoke": smoke,
            "bootstrap_rep": bootstrap_rep,
            "interval_level": 0.95,
        },
        "methods": list(_METHODS),
        "outcomes": outputs,
        "equal_scenario": {
            "R_raw": r_raw,
            "R_std": r_std,
            "point_winners": winners,
            "winner_counts": winner_counts,
            "local_strata": local_strata,
        },
        "borrowing_weights": mechanism,
        "stress": {"scenarios": sorted(set(stress_ids))},
        "limitations": limitations,
    }


def _clinical_applications() -> dict[str, dict[str, Any]]:
    h_dep = np.array([-7.09, -2.75, -3.64, -6.70, -2.40])
    se_dep = np.array([1.08, 1.21, 1.16, 0.88, 1.04])
    h_uc = np.array([math.log(7.5 / 147.5), math.log(0.5 / 46.5)])
    J_uc = np.array(
        [
            154 * (7.5 / 155) * (147.5 / 155),
            46 * (0.5 / 47) * (46.5 / 47),
        ]
    )
    h_bc = np.array([math.log(0.67), math.log(0.66)])
    J_bc = np.array(
        [
            (math.log(0.93 / 0.48) / 3.92) ** -2,
            (math.log(0.91 / 0.47) / 3.92) ** -2,
        ]
    )
    se_bc = math.log(0.83 / 0.40) / 3.92
    p_uc = (7.0 + 0.5) / (174.0 + 1.0)
    return {
        "CCT-004": {
            "outcome": "Continuous",
            "h": h_dep,
            "J": se_dep**-2,
            "n": np.array([255, 241, 261, 346, 266], float),
            "n_D": 320,
            "truth": -3.07,
            "scale": 1.0,
            "scale_name": "mean",
            "stress": None,
        },
        "U-ACCOMPLISH": {
            "outcome": "Binary",
            "h": h_uc,
            "J": J_uc,
            "n": np.array([154, 46], float),
            "n_D": 174,
            "truth": math.log(p_uc / (1.0 - p_uc)),
            "scale": (174.0 * p_uc * (1.0 - p_uc)) ** -0.5,
            "scale_name": "log_odds",
            "stress": None,
        },
        "BCIRG006": {
            "outcome": "Survival",
            "h": h_bc,
            "J": J_bc,
            "n": np.array([3676, 3401], float),
            "n_D": 2147,
            "truth": math.log(0.58),
            "scale": se_bc,
            "scale_name": "log_hazard_ratio",
            "stress": "clinical_bcirg124",
        },
    }


def evaluate_clinical_semisynthetic(
    *, n_rep: int = 1000, seed: int, backend: str = "auto", smoke: bool = False
) -> dict[str, Any]:
    """Evaluate Route B block 7 on three calibrated semisynthetic applications."""
    if int(n_rep) != n_rep or n_rep <= 0:
        raise ValueError("n_rep must be a positive integer")
    if not isinstance(smoke, bool):
        raise TypeError("smoke must be bool")
    active_backend = resolve_backend(backend)
    n_used = min(int(n_rep), 8) if smoke else int(n_rep)
    master = np.random.default_rng(seed)
    applications: dict[str, Any] = {}
    for name, spec in _clinical_applications().items():
        outcome = spec["outcome"]
        base_h = np.asarray(spec["h"], float)
        J = np.asarray(spec["J"], float)
        n = np.asarray(spec["n"], float)
        n_D = int(spec["n_D"])
        base_truth, scale = float(spec["truth"]), float(spec["scale"])
        focal = int(np.argmax(J))
        app_seed = int(master.integers(0, 2**63 - 1))
        shared_rows, truth_rows, focal_rows = [], [], []
        for d in range(-5, 6):
            shifted_h = base_h + d * scale
            truth = base_truth
            current_information = (
                n_D * expit(truth) * expit(-truth)
                if outcome == "Binary"
                else (scale**-2 if outcome != "Survival" else max(scale**-2, 1.0))
            )
            methods, _, _ = _evaluate_cell(
                outcome,
                shifted_h,
                J,
                n,
                n_D,
                truth,
                current_information,
                n_rep=n_used,
                rng=np.random.default_rng(app_seed),
                backend=active_backend,
                smoke=smoke,
                stress=spec["stress"],
            )
            shared_rows.append(
                {
                    "scenario_id": f"{name}-SHARED-{d:+d}",
                    "d": d,
                    "history_shift": d * scale,
                    "truth": truth,
                    "n_rep": n_used,
                    "methods": methods,
                }
            )
        for d in range(-3, 4):
            truth = base_truth + d * scale
            current_information = (
                n_D * expit(truth) * expit(-truth)
                if outcome == "Binary"
                else (scale**-2 if outcome != "Survival" else max(scale**-2, 1.0))
            )
            methods, _, _ = _evaluate_cell(
                outcome,
                base_h,
                J,
                n,
                n_D,
                truth,
                current_information,
                n_rep=n_used,
                rng=np.random.default_rng(app_seed),
                backend=active_backend,
                smoke=smoke,
                stress=spec["stress"],
            )
            truth_rows.append(
                {
                    "scenario_id": f"{name}-TRUTH-{d:+d}",
                    "d": d,
                    "truth": truth,
                    "n_rep": n_used,
                    "methods": methods,
                }
            )
        for d in range(-3, 4):
            shifted_h = base_h.copy()
            shifted_h[focal] += d * scale
            current_information = (
                n_D * expit(base_truth) * expit(-base_truth)
                if outcome == "Binary"
                else (scale**-2 if outcome != "Survival" else max(scale**-2, 1.0))
            )
            methods, _, _ = _evaluate_cell(
                outcome,
                shifted_h,
                J,
                n,
                n_D,
                base_truth,
                current_information,
                n_rep=n_used,
                rng=np.random.default_rng(app_seed),
                backend=active_backend,
                smoke=smoke,
                stress=spec["stress"],
            )
            focal_rows.append(
                {
                    "scenario_id": f"{name}-FOCAL-S{focal + 1}-{d:+d}",
                    "d": d,
                    "focal_source": focal + 1,
                    "focal_shift": d * scale,
                    "truth": base_truth,
                    "n_rep": n_used,
                    "methods": methods,
                }
            )
        applications[name] = {
            "outcome": outcome,
            "scale": {
                "name": "current_analysis_scale_se",
                "value": scale,
                "analysis_scale": spec["scale_name"],
            },
            "shared_shift": shared_rows,
            "varying_truth": truth_rows,
            "focal_source": focal_rows,
        }
    return {
        "schema_version": _SCHEMA_B7,
        "config": {
            "n_rep_requested": int(n_rep),
            "n_rep_used": n_used,
            "seed": int(seed),
            "backend_requested": backend,
            "backend_used": active_backend,
            "smoke": smoke,
            "shift_scale_convention": "one d-unit equals the calibrated current-study analysis-scale SE",
        },
        "methods": list(_METHODS),
        "applications": applications,
        "limitations": [
            "All three applications condition on calibrated fixed historical summaries and regenerate matched current-study outcomes only.",
            "BCIRG006 current studies use exact event-wise Cox partial likelihoods with censoring calibrated to approximately 124 failures per replicate.",
            "The semisynthetic benchmark preserves published aggregate calibration and does not reconstruct unavailable participant-level clinical data.",
        ],
    }


_SIMULATION_BLOCKS = (1, 2, 3, 4, 6, 8)
_CLINICAL_BLOCKS = (5, 7)
_BLOCK1 = "block1_elir_ess"
_BLOCK2 = "block2_rct_operating_chars"
_BLOCK3 = "block3_fair_comparators"
_BLOCK4 = "block4_sensitivity_and_runtime"
_BLOCK5 = "block5_observed_clinical"
_BLOCK6 = "block6_tri_outcome_benchmark"
_BLOCK7 = "block7_clinical_semisynthetic"
_BLOCK8 = "block8_rct_calibrated_and_random_history"


def _mcse_range(values):
    return {
        "max": float(np.max(values)),
        "median": float(np.median(values)),
    }


def _proportion_mcse(proportion, n):
    proportion = round(proportion * n) / n
    return math.sqrt(proportion * (1 - proportion) / n)


def summarize_mcse(results):
    """Summarize Monte Carlo precision across method-by-setting cells."""
    summary = {}
    unified_defaults = results.get(_BLOCK6, {}).get("default_methods") == list(
        _B6_DEFAULTS
    )
    if _BLOCK6 in results:
        primary, stress = [], []
        for endpoint in results[_BLOCK6]["outcomes"].values():
            for row in endpoint["scenarios"]:
                (stress if row["family"] == "Stress" else primary).append(row)
        for table, cells in (("table_1", primary), ("table_3", stress)):
            mse, coverage, mse_ratio_bound = [], [], []
            for cell in cells:
                baseline = cell["methods"]["NIP"]
                for name, metrics in cell["methods"].items():
                    if unified_defaults and name not in _B6_DEFAULTS:
                        continue
                    n = cell["n_rep"] - metrics["failures"]
                    coverage.append(_proportion_mcse(metrics["coverage"], n))
                    mse.append(metrics["mcse_mse"])
                    # The paired NIP covariance is unavailable in cached results.
                    # The triangle inequality bounds the delta-method ratio MCSE.
                    mse_ratio_bound.append(
                        0.0
                        if name == "NIP"
                        else (
                            metrics["mcse_mse"]
                            + metrics["mse_ratio"] * baseline["mcse_mse"]
                        )
                        / baseline["mse"]
                    )
            summary[table] = {
                "n_settings": len(cells),
                "n_method_cells": len(mse),
                "coverage": _mcse_range(coverage),
                "mse": _mcse_range(mse),
                "relative_mse_delta_method_upper_bound": _mcse_range(mse_ratio_bound),
            }
    if _BLOCK2 in results:
        type1, power = [], []
        for design in results[_BLOCK2].values():
            for row in design["drift_grid"] + design["extra_conflicts"]:
                n = design["n_sim"]
                methods = (
                    (*_DEFAULT_BENCHMARKS, "rUIP_pi35", "rUIP_pi80", "rUIP_local")
                    if unified_defaults
                    else row["type1"]
                )
                type1.extend(_proportion_mcse(row["type1"][m], n) for m in methods)
                power.extend(_proportion_mcse(row["power"][m], n) for m in methods)
        summary["table_2"] = {
            "n_method_cells": len(type1),
            "type1": _mcse_range(type1),
            "power": _mcse_range(power),
        }
    return summary


def _evaluate_blocks(result, block_numbers, *, backend, smoke, verbose):
    start = time.perf_counter()
    active = resolve_backend(backend)
    n_rct, n_compare, n_sensitivity, n_benchmark = (
        (64, 64, 64, 8) if smoke else (5000, 2000, 1000, 1000)
    )
    blocks = (
        (_BLOCK1, evaluate_elir_ess_suite, {}),
        (_BLOCK2, evaluate_rct_operating_characteristics, {"n_sim": n_rct}),
        ("block3_fair_comparators", evaluate_fair_comparators, {"n_rep": n_compare}),
        (
            _BLOCK4,
            evaluate_sensitivity_and_runtime,
            {"n_rep": n_sensitivity, "smoke": smoke},
        ),
        (_BLOCK5, evaluate_observed_clinical_applications, {"smoke": smoke}),
        (
            _BLOCK6,
            evaluate_tri_outcome_benchmark,
            {"n_rep": n_benchmark, "seed": 20261213, "smoke": smoke},
        ),
        (
            _BLOCK7,
            evaluate_clinical_semisynthetic,
            {"n_rep": n_benchmark, "seed": 20261214, "smoke": smoke},
        ),
        (_BLOCK8, evaluate_rct_calibrated_and_random_history, {"smoke": smoke}),
    )
    result.update(backend=active, smoke=smoke)
    for number in block_numbers:
        name, function, options = blocks[number - 1]
        block_start = time.perf_counter()
        if number == 7:
            block7 = result.setdefault(name, {})
            if "applications" not in block7:
                block7.update(function(backend=active, **options))
            block7["plasmode_unified"] = evaluate_clinical_plasmode_unified(
                backend=active, smoke=smoke
            )
        else:
            result[name] = function(backend=active, **options)
        if verbose:
            print(f"[{name}] {time.perf_counter() - block_start:.2f}s", flush=True)
    result["mcse_summary"] = summarize_mcse(result)
    result["elapsed_seconds"] = round(time.perf_counter() - start, 2)
    return result


def run_full_evaluation(*, backend="auto", verbose=False, smoke=False):
    """Run all eight study blocks, with smaller batches for smoke verification."""
    start = time.perf_counter()
    result = _evaluate_blocks(
        {}, range(1, 9), backend=backend, smoke=smoke, verbose=verbose
    )
    if not smoke:
        refresh_main9(result, backend=result["backend"])
        result["elapsed_seconds"] = round(time.perf_counter() - start, 2)
    return result


def _refresh_matched_t(results, backend):
    method = "t_rMAP_matched"
    refreshed = evaluate_rct_operating_characteristics(
        backend=backend, only_matched_t=True
    )
    for name, new in refreshed.items():
        old = results[_BLOCK2][name]
        if old["n_sim"] != new["n_sim"] or old.get("seed", new["seed"]) != new["seed"]:
            raise ValueError(
                "The cached RCT must use 5,000 replicates and seed 20261209."
            )
        if old["config"] != new["config"]:
            raise ValueError(f"The cached RCT design differs for {name}.")
        for key in ("seed", "matched_trmap_w", "matched_trmap_weight"):
            old[key] = new[key]
        for key in ("elir_ess_at_0", "summary"):
            old[key][method] = new[key][method]
        for key, scenario in (
            ("drift_grid", "delta_G"),
            ("extra_conflicts", "scenario"),
        ):
            for old_row, new_row in zip(old[key], new[key], strict=True):
                if old_row[scenario] != new_row[scenario]:
                    raise ValueError(f"The cached RCT scenario differs for {name}.")
                for metric in ("type1", "power"):
                    old_row[metric][method] = new_row[metric][method]
        block8 = results[_BLOCK8]["rct_error_calibrated"][name]
        previous = block8["summary"][method]["calibrated_param"]["w_trmap"]
        if not math.isclose(previous, new["matched_trmap_weight"], abs_tol=5e-5):
            raise ValueError(
                f"The cached Block 8 used a different Student-t weight for {name}."
            )
        # Keep the weight actually used by the saved deterministic results.
        block8["matched_trmap_w"] = round(previous, 4)
        block8["matched_trmap_weight"] = previous


def refresh_clinical_information(block1, block5, *, backend):
    """Replace clinical ESS fields and sensitivities while retaining saved fits."""
    refreshed_cases = {
        row["case"]: row
        for row in evaluate_elir_ess_suite(backend=backend, clinical_only=True)
    }
    for row in block1:
        if row["case"] in refreshed_cases:
            fresh = refreshed_cases[row["case"]]
            row.update({key: fresh[key] for key in _CLINICAL_ESS_KEYS})

    fresh = evaluate_observed_clinical_applications(backend=backend)
    uc = "ulcerative_colitis_observed"
    paths = (
        ("depression_observed",),
        (uc,),
        (uc, "primary_integer_counts"),
        (uc, "registry_imputed_sensitivity"),
        ("breast_cancer_observed",),
    )
    for path in paths:
        target, source = block5, fresh
        for key in path:
            target, source = target[key], source[key]
        target.update({name: source[name] for name in _CLINICAL_ESS_KEYS})
    block5.setdefault("sensitivities", {}).update(fresh["sensitivities"])


def refresh_plan_b(results, *, backend="auto"):
    """Update Plan B fields within a complete production evaluation."""
    if results.get("smoke") or any(
        key not in results
        for key in (_BLOCK1, _BLOCK2, _BLOCK4, _BLOCK5, _BLOCK6, _BLOCK8)
    ):
        raise ValueError(
            "A complete production evaluation is required. Run --all first."
        )
    _refresh_matched_t(results, backend)
    results[_BLOCK4].update(evaluate_uc_count_enumeration(backend=backend))
    results[_BLOCK4].update(evaluate_runtime_scaling(backend=backend))
    refresh_clinical_information(results[_BLOCK1], results[_BLOCK5], backend=backend)
    results["mcse_summary"] = summarize_mcse(results)
    return results


def _refresh_main9_tri_outcome(block, backend):
    cfg = block["config"]
    master = np.random.default_rng(cfg["seed"])
    roster = _scenario_roster()
    replay_methods = ("NIP", "rUIP", *_B6_ADDITIONS)
    raw_primary = {}
    stress_rows = []
    local_strata = block["equal_scenario"]["local_strata"]
    for outcome in ("Continuous", "Binary", "Survival"):
        endpoint = block["outcomes"][outcome]
        rows = endpoint["scenarios"]
        primary = []
        raw_primary[outcome] = []
        for scenario, row in zip(roster + _stress_roster(outcome), rows, strict=True):
            is_stress = scenario.family == "Stress"
            if (
                row["scenario_id"] != scenario.scenario_id
                or row["family"] != scenario.family
                or row["profile"] != scenario.profile
                or row["delta_G"] != scenario.delta_g
                or row["delta"] != list(scenario.local)
                or row["n_rep"] != cfg["n_rep_used"]
            ):
                raise ValueError(
                    f"Block 6 scenario mismatch for {outcome}: {row['scenario_id']}"
                )
            theta, J, n, n_D, current_J = _design_for_scenario(outcome, scenario)
            h = theta + scenario.delta_g + np.asarray(scenario.local, float)
            cell_seed = int(master.integers(0, 2**63 - 1))
            metrics, errors, _ = _evaluate_cell(
                outcome,
                h,
                J,
                n,
                n_D,
                theta,
                current_J,
                n_rep=row["n_rep"],
                rng=np.random.default_rng(cell_seed),
                backend=backend,
                smoke=cfg["smoke"],
                stress=scenario.stress,
                methods=("NIP", *_B6_ADDITIONS) if is_stress else replay_methods,
            )
            for method in ("NIP",) if is_stress else ("NIP", "rUIP"):
                if any(
                    not math.isclose(value, row["methods"][method][key], abs_tol=1e-10)
                    for key, value in metrics[method].items()
                ):
                    raise ValueError(
                        f"Block 6 replay mismatch for {outcome}, {scenario.scenario_id}, {method}"
                    )
            row["methods"].update({m: metrics[m] for m in _B6_ADDITIONS})
            if is_stress:
                all_metrics = row["methods"]
                stress_rows.append(
                    {
                        "outcome": outcome,
                        "scenario_id": scenario.scenario_id,
                        "mse_ratio_to_nip": {
                            m: all_metrics[m]["mse_ratio"] for m in _B6_DEFAULTS
                        },
                        "coverage_pct": {
                            m: 100 * all_metrics[m]["coverage"] for m in _B6_DEFAULTS
                        },
                        "rUIP_mse_ratio": {
                            m: all_metrics["rUIP"]["mse"] / all_metrics[m]["mse"]
                            for m in _B6_DEFAULTS
                            if m != "rUIP"
                        },
                    }
                )
            else:
                primary.append(row)
                raw_primary[outcome].append((scenario, errors))

        endpoint["family_summary"].extend(_family_summary(rows, _B6_ADDITIONS))
        shared = [row for row in primary if row["family"] == "Shared"]
        local = [row for row in primary if row["family"] == "Local"]
        endpoint["peak_shared_shift_mse_ratio"] = {
            m: max(row["methods"][m]["mse_ratio"] for row in shared)
            for m in _B6_DEFAULTS
        }
        endpoint["local_conflict_mean_mse_ratio"] = {
            m: float(np.mean([row["methods"][m]["mse_ratio"] for row in local]))
            for m in _B6_DEFAULTS
        }
        endpoint["shared_shift_curve"] = _benchmark_curve(
            shared, "delta_G", lambda r: r["delta_G"]
        )
        endpoint["local_conflict_curve"] = _benchmark_curve(
            local, "abs_delta", lambda r: max(map(abs, r["delta"]))
        )
        for stratum in ("small_moderate", "large"):
            subset = [row for row in local if row["stratum"] == stratum]
            for summary in _family_summary(subset, _B6_ADDITIONS):
                if summary["profile"] == "all":
                    local_strata.append(
                        {
                            "outcome": outcome,
                            "stratum": stratum,
                            **{
                                key: summary[key]
                                for key in (
                                    "method",
                                    "mse_ratio",
                                    "coverage",
                                    "width_ratio",
                                    "n_scenarios",
                                )
                            },
                        }
                    )

    raw, standardized = _overall_risk_ratios(
        raw_primary, cfg["bootstrap_rep"], master, replay_methods, _B6_ADDITIONS
    )
    block["equal_scenario"]["R_raw"].extend(raw)
    block["equal_scenario"]["R_std"].extend(standardized)
    block["stress"]["rows"] = stress_rows
    block["methods"].extend(_B6_ADDITIONS)
    block["default_methods"] = list(_B6_DEFAULTS)


def _benchmark_curve(rows, coordinate, position):
    grouped = {}
    for row in rows:
        key = (row["profile"], position(row))
        grouped.setdefault(key, []).append(row)
    return [
        {
            "profile": profile,
            coordinate: value,
            "mse_ratio": {
                m: float(np.mean([row["methods"][m]["mse_ratio"] for row in cells]))
                for m in _B6_DEFAULTS
            },
        }
        for (profile, value), cells in sorted(grouped.items())
    ]


def _main9_benchmark_ratios(block):
    equal_scenario = block["equal_scenario"]
    raw = {}
    family_ratios = {method: [] for method in _B6_DEFAULTS}
    for outcome, endpoint in block["outcomes"].items():
        primary = [
            row["methods"] for row in endpoint["scenarios"] if row["family"] != "Stress"
        ]
        nip_risk = sum(cell["NIP"]["mse"] for cell in primary)
        raw[outcome] = {
            m: sum(cell[m]["mse"] for cell in primary) / nip_risk for m in _B6_DEFAULTS
        }
        for row in endpoint["family_summary"]:
            if row["profile"] == "all" and row["method"] in family_ratios:
                family_ratios[row["method"]].append(row["mse_ratio"])
    equal_scenario["R_raw_to_nip"] = raw
    equal_scenario["R_std_to_nip"] = {
        m: float(np.mean(ratios)) for m, ratios in family_ratios.items()
    }


def refresh_main9(results, *, backend="auto"):
    """Add the Main 9 benchmark defaults to a complete production evaluation."""
    if results.get("smoke") or any(
        key not in results
        for key in (_BLOCK2, _BLOCK3, _BLOCK5, _BLOCK6, _BLOCK7, _BLOCK8)
    ):
        raise ValueError(
            "A complete production evaluation is required. Run --all first."
        )
    block6 = results[_BLOCK6]
    if block6.get("default_methods") == list(_B6_DEFAULTS):
        _main9_benchmark_ratios(block6)
        results["mcse_summary"] = summarize_mcse(results)
        return results
    if backend == "auto":
        backend = results.get("backend", "auto")
    backend = resolve_backend(backend)
    print("Adding Block 2 PP and Block 3 PP/UIP", flush=True)
    block2 = results[_BLOCK2]
    n_sim, seed = next((d["n_sim"], d["seed"]) for d in block2.values())
    for name, replay in evaluate_rct_operating_characteristics(
        n_sim=n_sim, seed=seed, backend=backend, only_pp=True
    ).items():
        cached = block2[name]
        if any(cached[key] != replay[key] for key in ("config", "n_sim", "seed")):
            raise ValueError(f"Block 2 design mismatch: {name}")
        for key, label in (("drift_grid", "delta_G"), ("extra_conflicts", "scenario")):
            for old, new in zip(cached[key], replay[key], strict=True):
                if old[label] != new[label] or any(
                    old[rate]["NIP"] != new[rate]["NIP"] for rate in ("type1", "power")
                ):
                    raise ValueError(f"Block 2 replay mismatch: {name}, {old[label]}")
                for rate in ("type1", "power"):
                    old[rate]["PP"] = new[rate]["PP"]
        for key in ("summary", "elir_ess_at_0"):
            cached[key]["PP"] = replay[key]["PP"]

    block3 = results[_BLOCK3]
    n_rep = block3["J_100"]["scenarios"][0]["n_rep"]
    for name, replay in evaluate_fair_comparators(
        n_rep=n_rep, backend=backend, only_pp_uip=True
    ).items():
        cached = block3[name]
        if cached["canonical_grid_nodes"] != replay["canonical_grid_nodes"]:
            raise ValueError(f"Block 3 grid mismatch: {name}")
        for old, new in zip(cached["scenarios"], replay["scenarios"], strict=True):
            if (
                old["scenario"] != new["scenario"]
                or old["n_rep"] != new["n_rep"]
                or old["metrics"]["NIP"] != new["metrics"]["NIP"]
            ):
                raise ValueError(f"Block 3 replay mismatch: {name}, {old['scenario']}")
            old["metrics"].update({m: new["metrics"][m] for m in ("PP", "UIP")})

    print("Adding Block 6 CP, MEM and HS-PB", flush=True)
    _refresh_main9_tri_outcome(block6, block6["config"]["backend_used"])

    print("Adding Block 8 calibrated RCT and random-history defaults", flush=True)
    block8 = results[_BLOCK8]
    ess_grid = np.linspace(-9.0, 9.0, 1801)
    for name, replay in _evaluate_calibrated_rct(
        ess_grid, backend, only_defaults=True
    ).items():
        design = block8["rct_error_calibrated"][name]
        if any(design[key] != replay[key] for key in ("config", "drift_grid")):
            raise ValueError(f"Block 8 calibrated RCT design mismatch: {name}")
        design["summary"].update(replay["summary"])

    cached = block8["random_history_gaussian"]
    replay = _evaluate_random_history_gaussian(
        ess_grid, backend, False, only_defaults=True
    )
    if cached["config"] != replay["config"]:
        raise ValueError("Block 8 random-history design mismatch")
    for label, regime in replay["regimes"].items():
        old = cached["regimes"][label]
        for original, new in zip(
            [old, *old.get("per_source", [])],
            [regime, *regime.get("per_source", [])],
            strict=True,
        ):
            if original["metrics"]["NIP"] != new["metrics"]["NIP"]:
                raise ValueError(f"Block 8 random-history replay mismatch: {label}")
            original["metrics"].update(
                {m: new["metrics"][m] for m in _B8_RANDOM_ADDITIONS}
            )
    _main9_benchmark_ratios(block6)
    results["mcse_summary"] = summarize_mcse(results)
    return results


def _load_results(path):
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object in {path}.")
    return result


def _write_results(path, result):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as stream:
        pending = Path(stream.name)
        try:
            stream.write(payload)
            stream.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--all", action="store_true", help="Run all eight study blocks.")
    modes.add_argument(
        "--simulations", action="store_true", help="Run Blocks 1?4, 6 and 8."
    )
    modes.add_argument(
        "--clinical",
        action="store_true",
        help="Run observed fits, sensitivities and unified plasmodes.",
    )
    modes.add_argument(
        "--plan-b-refresh",
        action="store_true",
        help="Update only Plan B fields in a production evaluation.",
    )
    modes.add_argument(
        "--main9-refresh",
        action="store_true",
        help="Add Main 9 default benchmarks to a production evaluation.",
    )
    modes.add_argument(
        "--smoke",
        action="store_true",
        help="Run all eight blocks with reduced replicate counts.",
    )
    parser.add_argument("--backend", choices=("auto", "c", "python"), default="auto")
    parser.add_argument("--output", type=Path, help="Override the result JSON path.")
    args = parser.parse_args()
    filename = "evaluation_smoke.json" if args.smoke else "evaluation_results.json"
    path = (
        args.output
        or Path(__file__).resolve().parent / "results" / "sim_evaluation" / filename
    )
    start = time.perf_counter()
    try:
        if args.all or args.smoke:
            result = run_full_evaluation(
                backend=args.backend, verbose=True, smoke=args.smoke
            )
        elif args.plan_b_refresh:
            result = refresh_plan_b(_load_results(path), backend=args.backend)
        elif args.main9_refresh:
            result = refresh_main9(_load_results(path), backend=args.backend)
        else:
            result = _load_results(path) if path.exists() else {}
            if result.get("smoke"):
                raise ValueError(
                    "Use a production output path for partial evaluations."
                )
            blocks = _SIMULATION_BLOCKS if args.simulations else _CLINICAL_BLOCKS
            result = _evaluate_blocks(
                result, blocks, backend=args.backend, smoke=False, verbose=True
            )
        _write_results(path, result)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(f"Wrote {path} in {time.perf_counter() - start:.2f}s")


if __name__ == "__main__":
    main()
