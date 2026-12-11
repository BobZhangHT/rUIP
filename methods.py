"""Scalar historical borrowing for normal, binomial, and Cox outcomes.

Fit priors from Gaussian historical summaries and update with a current
likelihood. This module also exposes the density and batch kernels used in
the rUIP benchmarks. NumPy and SciPy suffice for the Python backend.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import combinations

import numpy as np
from scipy.integrate import cumulative_trapezoid, quad, trapezoid
from scipy.optimize import brentq, minimize_scalar
from scipy.signal import fftconvolve
from scipy.special import (
    betaincinv,
    expit,
    gammaincinv,
    gammaln,
    logsumexp,
    ndtr,
    roots_hermitenorm,
    roots_jacobi,
    stdtr,
    wofz,
)
from scipy.stats import qmc, t

__all__ = [
    "BaseBorrowingPrior",
    "CP",
    "CommensuratePrior",
    "CurrentData",
    "DesignInformation",
    "HSPB",
    "HistoricalData",
    "HorseshoePBPrior",
    "IntegratedPosterior",
    "MEM",
    "MEMPrior",
    "NIP",
    "NonInformativePrior",
    "NormalizedPowerPrior",
    "NumericalError",
    "PP",
    "Posterior",
    "PriorGrid",
    "RMAP",
    "RMAPPrior",
    "RUIP",
    "StudentTRMAPPrior",
    "TRMAP",
    "UIP",
    "UIPPrior",
    "c_backend_available",
    "calibrate_mem_exchangeability",
    "calibrate_rmap_weight",
    "commensurate_prior_density",
    "cox_failure_risks",
    "cox_history_summary",
    "cox_loglik_batch",
    "cox_mle_batch",
    "cox_partial_loglik",
    "elir_ess",
    "evaluate_prior_density",
    "gaussian_posterior_batch",
    "gaussian_posterior_from_prior",
    "gaussian_source_weights",
    "horseshoe_pb_prior_density",
    "hs_pb_prior_density",
    "local_evidence",
    "match_mem_prior_exch_by_elir_ess",
    "match_rmap_weight_by_elir_ess",
    "match_trmap_weight_by_elir_ess",
    "mem_exact_two_arm_batch",
    "mem_posterior_gaussian",
    "mem_posterior_gaussian_enumerated",
    "mem_prior_density",
    "mem_two_arm_superiority_batch",
    "nip_prior_density",
    "normalized_power_prior_density",
    "posterior_batch",
    "posterior_from_prior_grid",
    "power_prior_density",
    "pp_prior_density",
    "prior_density_on_grid",
    "prior_grid",
    "resolve_backend",
    "rmap_prior_density",
    "ruip_local_prior_density",
    "ruip_prior_on_grid",
    "sharp_elir_bound",
    "slab_density",
    "slab_t_density",
    "student_t_rmap_prior_density",
    "t_rmap_prior_density",
    "transport_kernel_density",
    "two_arm_superiority_batch",
    "two_arm_superiority_prob",
    "uip_prior_density",
    "weighted_median_unit_information",
]


# rUIP density and quadrature
SQRT3 = np.sqrt(3.0)
SQRT_2PI = np.sqrt(2.0 * np.pi)
T3_TAIL_COEFFICIENT = 6 * SQRT3 / np.pi
GRID_LIMIT = 750_001
TAIL_DEPTH = 1e-7


class NumericalError(RuntimeError):
    """A finite integration or refinement check failed."""


def _positive(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def weighted_median_unit_information(J, n):
    """Sample-size-weighted median of the historical information per subject."""
    J, n = np.asarray(J, dtype=float), np.asarray(n, dtype=float)
    if (
        J.ndim != 1
        or J.size == 0
        or J.shape != n.shape
        or np.any(~np.isfinite(J) | (J <= 0))
        or np.any(~np.isfinite(n) | (n <= 0))
    ):
        raise ValueError("J and n must be aligned positive finite vectors")
    unit = J / n
    order = np.argsort(unit, kind="stable")
    counts = n[order]
    if counts.max() > np.finfo(float).max / len(counts):
        counts = counts / counts.max()
    cumulative = np.cumsum(counts)
    cumulative /= cumulative[-1]
    idx = int(np.searchsorted(cumulative, 0.5))
    value = unit[order[idx]]
    if idx + 1 < len(unit) and abs(cumulative[idx] - 0.5) < 1e-12:
        value = 0.5 * value + 0.5 * unit[order[idx + 1]]
    return _positive(value, "weighted median unit information")


def _global_probability(pi0):
    pi0 = float(pi0)
    if not 0 < pi0 < 1:
        raise ValueError("pi0 must be strictly between zero and one")
    return pi0


@lru_cache(maxsize=8)
def _student_variance_quadrature(order, dimension, nu):
    # A t draw is Normal conditional on a Gamma(nu/2, nu/2) precision.
    if dimension == 0:
        return np.empty((0, 1)), np.ones(1)
    nodes, weights = np.polynomial.legendre.leggauss(order)
    variances = (nu / 2) / gammaincinv(nu / 2, (nodes + 1) / 2)
    indices = np.indices((order,) * dimension).reshape(dimension, -1)
    return variances[indices], np.prod((weights / 2)[indices], axis=0)


def gaussian_source_weights(
    h,
    J,
    n,
    n_D,
    y,
    J_D,
    *,
    pi0=0.5,
    kappa=5.0,
    floor_mult=1.0,
    order=24,
    backend="auto",
):
    """Posterior Gaussian source weights for the default t3 and Beta(1,1) laws.

    Enumerates the local and global indicator states and integrates the
    Student scale mixtures with Gauss–Legendre quadrature. The return values
    are the weights E[alpha q_k | H,D] and the implied posterior mean.
    """
    resolve_backend(backend)
    J, h = np.asarray(J, dtype=float), np.asarray(h, dtype=float)
    if J.shape != h.shape or len(h) > 3:
        raise ValueError(
            "Gaussian source-weight quadrature requires up to three aligned sources"
        )
    pi0 = _global_probability(pi0)
    i_star = weighted_median_unit_information(J, n)
    if (
        not np.isfinite(y)
        or not np.all(np.isfinite(h))
        or not np.isfinite(floor_mult)
        or floor_mult < 0
    ):
        raise ValueError(
            "means and floor_mult must be finite, with floor_mult nonnegative"
        )
    v_star = 1 / i_star
    v_ref = v_star / _positive(n_D, "n_D")
    v_floor = floor_mult * v_ref
    v_global_slab = _positive(kappa, "kappa") ** 2 * v_ref
    v_current = 1 / _positive(J_D, "J_D")
    k = len(h)
    log_masses, weights = [], []
    for count in range(k + 1):
        log_local = _log_weights(k)[count]
        for sources in combinations(range(k), count):
            for global_slab, prior_prob in enumerate((pi0, 1 - pi0)):
                variances, mass = _student_variance_quadrature(
                    order, count + global_slab, 3.0
                )
                source_var = np.broadcast_to(1 / J, (len(mass), k)).copy()
                if count:
                    source_var[:, sources] += v_star * variances[:count].T
                precision = 1 / source_var
                total = precision.sum(axis=1)
                proportions = precision / total[:, None]
                center = np.sum(proportions * h, axis=1)
                predictive_var = v_current + v_floor + 1 / total
                if global_slab:
                    predictive_var += v_global_slab * variances[-1]
                log_masses.append(
                    np.log(mass)
                    + log_local
                    + np.log(prior_prob)
                    + 0.5
                    * (
                        np.log(precision).sum(axis=1)
                        - np.log(total)
                        - np.sum(precision * (h - center[:, None]) ** 2, axis=1)
                        - np.log(predictive_var)
                        - (y - center) ** 2 / predictive_var
                    )
                )
                weights.append(proportions * (v_current / predictive_var)[:, None])
    log_masses = np.concatenate(log_masses)
    w = np.sum(
        np.exp(log_masses - logsumexp(log_masses))[:, None] * np.concatenate(weights),
        axis=0,
    )
    return w, float(y + w @ (h - y))


def _degrees_of_freedom(nu):
    nu = float(nu)
    if not nu > 0:
        raise ValueError("nu must be positive (or +inf for Gaussian)")
    return nu


@lru_cache
def _hermite():
    z, weight = roots_hermitenorm(12)
    return z, weight / SQRT_2PI


@lru_cache
def _hermite32():
    x, weight = roots_hermitenorm(32)
    return x, weight / SQRT_2PI


def slab_density(x, sd, scale, backend="auto"):
    """Density of Normal(0, sd²) + Student t3(0, scale)."""
    resolve_backend(backend)
    sd, scale = _positive(sd, "sd"), _positive(scale, "scale")
    x = np.asarray(x, dtype=float)
    b = SQRT3 * scale
    z = (x + 1j * b) / (np.sqrt(2) * sd)
    regular = np.abs(z) < 18
    value = np.empty_like(x)
    zr = z[regular]
    w = wofz(zr)
    derivative = -2 * zr * w + 2j / np.sqrt(np.pi)
    # A t3 kernel with b=sqrt(3)*scale equals L_b - b*dL_b/db,
    # where L_b is Cauchy. Its Normal convolution follows from the Voigt profile.
    value[regular] = (w.real + b / (np.sqrt(2) * sd) * derivative.imag) / (
        SQRT_2PI * sd
    )
    # Here the t density is smooth over the relevant Gaussian mass. Direct
    # Gaussian quadrature avoids cancellation between the distant Voigt terms.
    nodes, weights = _hermite()
    xf = x[~regular]
    value[~regular] = sum(
        weight * (2 / (np.pi * b)) / (1 + ((xf - sd * node) / b) ** 2) ** 2
        for node, weight in zip(nodes, weights, strict=True)
    )
    return value


def _log_weights(k, p_alpha=1.0, p_beta=1.0):
    m = np.arange(k + 1, dtype=np.float64)
    if abs(p_alpha - 1.0) < 1e-12 and abs(p_beta - 1.0) < 1e-12:
        return gammaln(m + 1) + gammaln(k - m + 1) - gammaln(k + 1) - np.log(k + 1.0)
    return (
        gammaln(p_alpha + m)
        + gammaln(p_beta + k - m)
        - gammaln(p_alpha + p_beta + k)
        - (gammaln(p_alpha) + gammaln(p_beta) - gammaln(p_alpha + p_beta))
    )


@lru_cache
def _load_core():
    try:
        import _ruip_core
    except (ImportError, OSError) as failure:
        return None, failure
    return _ruip_core, None


def c_backend_available() -> bool:
    """Return whether the optional C extension can be imported."""
    return _load_core()[0] is not None


def resolve_backend(backend: str = "auto") -> str:
    """Choose the requested backend, preferring C when available."""
    if backend not in ("auto", "python", "c"):
        raise ValueError("backend must be auto, c, or python")
    if backend == "python":
        return "python"
    core, failure = _load_core()
    if core is not None:
        return "c"
    if backend == "c":
        raise RuntimeError(
            f"rUIP could not load the C extension: {failure}"
        ) from failure
    return "python"


def local_evidence(
    log_spike,
    log_slab,
    backend="auto",
    *,
    p_alpha=1.0,
    p_beta=1.0,
    k1_disable_local=False,
):
    """Return log marginal evidence and log joint evidence for each slab indicator."""
    spike = np.ascontiguousarray(log_spike, dtype=np.float64)
    slab = np.ascontiguousarray(log_slab, dtype=np.float64)
    if slab.shape != spike.shape or spike.ndim != 2 or min(spike.shape) < 1:
        raise ValueError("local log densities must be aligned, nonempty (K, N) arrays")
    if any(np.isnan(x).any() or np.isposinf(x).any() for x in (spike, slab)):
        raise ValueError("local log densities must be finite or negative infinity")
    k, n = spike.shape
    if k == 1 and k1_disable_local:
        resolve_backend(backend)
        return spike[0].copy(), np.full_like(slab, -np.inf)
    weights = np.ascontiguousarray(_log_weights(k, p_alpha, p_beta), dtype=np.float64)
    if resolve_backend(backend) == "c":
        core, _ = _load_core()
        evidence, numerators = core.log_evidence(spike, slab, weights)
        return np.frombuffer(evidence), np.frombuffer(numerators).reshape(k, n)
    block = max(1, 2_000_000 // (k + 1) ** 2)
    evidence = np.empty(n)
    numerators = np.empty_like(slab)
    for start in range(0, n, block):
        group = slice(start, start + block)
        evidence[group], numerators[:, group] = _python_evidence(
            spike[:, group], slab[:, group], weights
        )
    return evidence, numerators


def _python_evidence(spike, slab, weights):
    k, n = spike.shape
    # The backward messages condition on the number of earlier slabs.
    # One forward pass recovers every inclusion numerator in O(K²) per node.
    backward = np.empty((k + 1, k + 1, n))
    backward[k] = weights[:, None]
    for i in range(k - 1, -1, -1):
        backward[i, : i + 1] = np.logaddexp(
            spike[i] + backward[i + 1, : i + 1], slab[i] + backward[i + 1, 1 : i + 2]
        )
    forward = np.zeros((1, n))
    num = np.empty_like(slab)
    for i in range(k):
        num[i] = slab[i] + np.logaddexp.reduce(
            forward + backward[i + 1, 1 : i + 2], axis=0
        )
        new = np.full((i + 2, n), -np.inf)
        new[:-1] = forward + spike[i]
        new[1:] = np.logaddexp(new[1:], forward + slab[i])
        forward = new
    return backward[0, 0], num


def _integration_weights(nodes):
    widths = np.diff(nodes) / 2
    return np.r_[widths, 0] + np.r_[0, widths]


def _foreground_history(grid, step, h, sd, backend, nu, p_alpha, p_beta, disable):
    """Integrate narrow history peaks on extra nodes and linearly bin their masses."""
    extras = [
        center + sigma * np.linspace(-12, 12, 241)
        for center, sigma in zip(h, sd, strict=True)
        if sigma < 2 * step
    ]
    x = np.unique(np.concatenate([grid, *extras])) if extras else grid
    x = x[(x >= grid[0]) & (x <= grid[-1])]
    residual = h[:, None] - x
    spike = -0.5 * (residual / sd[:, None]) ** 2 - np.log(SQRT_2PI * sd[:, None])
    slab = np.stack(
        [
            slab_t_density(a, b, 1, nu, backend)
            for a, b in zip(residual, sd, strict=True)
        ]
    )
    log_mass, log_joint = local_evidence(
        spike,
        np.log(np.maximum(slab, 1e-300)),
        backend,
        p_alpha=p_alpha,
        p_beta=p_beta,
        k1_disable_local=disable,
    )
    shift = np.max(log_mass)
    widths = _integration_weights(x)
    weights = np.exp(np.vstack((log_mass, log_joint)) - shift) * widths
    norm = weights[0].sum()
    if not np.isfinite(norm) or norm <= 0:
        raise NumericalError("historical evidence has no finite positive mass")
    if len(h) == 1:
        # The untruncated one-source historical density integrates to one.
        weights *= np.exp(shift)
        slab_probability = np.array([0.0 if disable else p_alpha / (p_alpha + p_beta)])
        log_normalizer = 0.0
    else:
        weights /= norm
        slab_probability = weights[1:].sum(axis=1)
        log_normalizer = float(shift + np.log(norm))
    if not extras:
        return weights, slab_probability, log_normalizer
    # The final node is assigned to the last bin without right-neighbor overflow.
    index = np.clip(np.searchsorted(grid, x, side="right") - 1, 0, len(grid) - 2)
    fraction = np.clip((x - grid[index]) / step, 0, 1)
    hist = np.stack(
        [
            np.bincount(index, (1 - fraction) * row, minlength=len(grid))
            + np.bincount(index + 1, fraction * row, minlength=len(grid))
            for row in weights
        ]
    )
    return hist, slab_probability, log_normalizer


def _t3_sum(x, sd, v_global, local_width, global_width):
    """Gaussian plus up to two t3 slabs and the signed global moment."""
    # The Student characteristic function is (1 + b|w|) exp(-b|w|).
    width = local_width + global_width
    product = local_width * global_width
    c = np.sqrt(2) * sd
    n_const = SQRT_2PI * sd
    z = (x + 1j * width) / c
    regular = np.abs(z) < 18
    z = z[regular]
    w = wofz(z)
    w1 = -2 * z * w + 2j / np.sqrt(np.pi)
    w2 = -2 * (w + z * w1)
    value = w.real + (width / c) * w1.imag
    gradient = w1.real + (width / c) * w2.imag
    if product:
        w3 = -2 * (2 * w1 + z * w2)
        value -= (product / c**2) * w2.real
        gradient -= (product / c**2) * w3.real
    density = np.empty_like(x)
    moment = np.empty_like(x)
    density[regular] = value / n_const
    # Differentiate the global characteristic function for the first moment.
    moment[regular] = (
        v_global * gradient + global_width**2 * (w1.real + (local_width / c) * w2.imag)
    ) / (c * n_const)

    # In the far Voigt region use the rational Cauchy derivatives directly.
    nodes, weights = _hermite()
    shift = x[~regular, None] - sd * nodes
    width_sq = width**2
    denom = shift**2 + width_sq
    leading = local_width**3 + global_width**3
    correction = 4 * width * product * width_sq
    value = (2 / np.pi) * (leading + correction / denom) / denom**2
    gradient = (-4 * shift / np.pi) * (2 * leading + 3 * correction / denom) / denom**3
    global_gradient = (
        (-2 * shift / np.pi)
        * (global_width + 4 * local_width * width_sq / denom)
        / denom**2
    )
    density[~regular] = value @ weights
    moment[~regular] = (
        v_global * gradient + global_width**2 * global_gradient
    ) @ weights
    return density, moment


def _one_source_t3(x, center, v_local, v_global, sigma_G, p_local, pi0):
    x = x - center
    variance = v_local + v_global
    sd = np.sqrt(variance)
    b_global = SQRT3 * sigma_G
    normal = np.exp(-0.5 * x**2 / variance) / (SQRT_2PI * sd)
    local_slab, local_moment = _t3_sum(x, sd, v_global, SQRT3, 0.0)
    global_slab, global_moment = _t3_sum(x, sd, v_global, 0.0, b_global)
    both, both_moment = _t3_sum(x, sd, v_global, SQRT3, b_global)
    w00, w10 = pi0 * (1 - p_local), pi0 * p_local
    w01, w11 = (1 - pi0) * (1 - p_local), (1 - pi0) * p_local
    local = w10 * local_slab + w11 * both
    glob = w01 * global_slab + w11 * both
    spike = w00 * normal + w10 * local_slab
    total = spike + glob
    moment = (
        -w00 * (v_global / variance) * x * normal
        + w10 * local_moment
        + w01 * global_moment
        + w11 * both_moment
    )
    return np.stack((total, local, glob, moment, spike))


@dataclass(frozen=True)
class PriorGrid:
    """Standardized prior grid with explicitly weighted global branches.

    Density rows are total, local slab numerators, and global slab.
    The spike has its own grid and asymptotic power and coefficient.
    """

    x: np.ndarray
    density: np.ndarray
    coefficients: np.ndarray
    transport_moment: np.ndarray
    history_mean: float
    h_values: np.ndarray
    tail_power: float
    transport_coefficient: float
    global_spike_density: np.ndarray
    global_spike_tail_power: float
    global_spike_tail_coefficient: float
    log_history_normalizer: float
    one_source_tail: tuple | None = None

    def _tail_geometry(self):
        h_min, h_max = float(self.h_values.min()), float(self.h_values.max())
        mean = np.clip(self.history_mean, h_min, h_max)
        return mean, ((0, -1, h_min), (-1, 1, h_max))

    def _check_branch_masses(self, pi0):
        masses = np.array(
            [
                trapezoid(self.global_spike_density, self.x),
                trapezoid(self.density[-1], self.x),
            ]
        )
        weights = np.array([pi0, 1 - pi0])
        power = self.tail_power
        if np.isfinite(power):
            mean, sides = self._tail_geometry()
            for j, side, anchor in sides:
                edge = self.x[j]
                radius = side * (edge - anchor)
                coefficient = self.global_spike_tail_coefficient
                spike_power = self.global_spike_tail_power
                if coefficient > 0 and np.isfinite(spike_power):
                    per_source = spike_power / len(self.h_values)
                    distances = np.abs(edge - self.h_values)
                    others = np.delete(distances, np.argmin(distances))
                    leading = coefficient * np.exp(
                        -per_source * np.log(distances).sum()
                    )
                    endpoint = self.global_spike_density[j]

                    # With u = a_edge**(per_source - 1), the nearest factor
                    # cancels the Jacobian. The remaining integrand is bounded.
                    def spike_integrand(u):
                        a_edge = u ** (1 / (per_source - 1))
                        ratios = others * a_edge / (radius + (others - radius) * a_edge)
                        return (a_edge * endpoint + (1 - a_edge) * leading) * (
                            ratios.prod() ** per_source
                        )

                    masses[0] += (
                        radius
                        / (per_source - 1)
                        * quad(spike_integrand, 0, 1, epsabs=0, epsrel=1e-5)[0]
                    )
                if weights[1] > 0:
                    distance = side * (edge - mean)

                    def slab_blend(u):
                        # u is the remaining fraction of the unblended power law.
                        ratio = u ** (1 / (power - 1))
                        return 1 - radius * ratio / (
                            distance + (radius - distance) * ratio
                        )

                    masses[1] += radius * self.density[-1, j] / power
                    masses[1] += (
                        self.coefficients[-1]
                        * distance ** (1 - power)
                        / (power - 1)
                        * quad(slab_blend, 0, 1, epsabs=1e-8)[0]
                    )
        active = weights > 0
        normalized = masses[active] / weights[active]
        if np.any(~np.isfinite(normalized) | (normalized > 1.01)):
            raise NumericalError(
                f"integrated prior branch mass exceeds tolerance: {normalized}"
            )

    def evaluate(self, x):
        """Return total, local numerators, global slab, and signed transport."""
        return self._evaluate(x)[:-1]

    def evaluate_global_spike(self, x):
        """Evaluate the weighted global spike subdensity directly."""
        return self._evaluate(x)[-1]

    def _evaluate(self, x):
        x = np.atleast_1d(np.asarray(x, dtype=float))
        pos = np.clip((x - self.x[0]) / (self.x[1] - self.x[0]), 0, len(self.x) - 1)
        i = np.minimum(pos.astype(int), len(self.x) - 2)
        t = pos - i
        rows = np.vstack(
            (self.density, self.transport_moment, self.global_spike_density)
        )
        # Four-node cubic interpolant with linear interpolation on the edge cells.
        inner = (i > 0) & (i < len(self.x) - 2)
        left_weight = -t * (1 - t) * (2 - t) * inner / 6
        right_weight = -t * (1 - t) * (1 + t) * inner / 6
        result = (
            rows[:, np.maximum(i - 1, 0)] * left_weight
            + rows[:, i] * (1 - t - 2 * left_weight + right_weight)
            + rows[:, i + 1] * (t + left_weight - 2 * right_weight)
            + rows[:, np.minimum(i + 2, len(self.x) - 1)] * right_weight
        )
        if self.one_source_tail is not None:
            inside = (x >= self.x[0]) & (x <= self.x[-1])
            result[:, inside] = _one_source_t3(x[inside], *self.one_source_tail)
        evaluated, transport_moment, spike = result[:-2], result[-2], result[-1]
        # Continue the two global branches independently. Subtracting them
        # from a common leading tail would give the spike the wrong power.
        mean, sides = self._tail_geometry()
        for j, side, anchor in sides:
            outside = side * (x - self.x[j]) > 0
            if np.any(outside):
                if not np.isfinite(self.tail_power):
                    # The Gaussian limit has negligible mass beyond the wide FFT grid.
                    result[:, outside] = 0
                    continue
                r_edge = side * (self.x[j] - anchor)
                a_edge = r_edge / (side * (x[outside] - anchor))
                dist_mean = np.abs(x[outside] - mean)
                leading = self.coefficients[1:, None] * dist_mean ** (-self.tail_power)
                evaluated[1:, outside] = (
                    a_edge ** (self.tail_power + 1) * self.density[1:, [j]]
                    + (1 - a_edge) * leading
                )
                power = self.global_spike_tail_power
                coefficient = self.global_spike_tail_coefficient
                spike[outside] = 0.0
                if coefficient > 0 and np.isfinite(power):
                    # In the local-only model tail_power already includes all K factors.
                    per_source = power / len(self.h_values)
                    d_edge = np.abs(self.x[j] - self.h_values)
                    d_x = np.abs(x[outside, None] - self.h_values)
                    prod_ratio = np.exp(per_source * np.log(d_edge / d_x).sum(axis=1))
                    leading = coefficient * np.exp(
                        -per_source * np.log(d_x).sum(axis=1)
                    )
                    spike[outside] = (
                        a_edge * self.global_spike_density[j] * prod_ratio
                        + (1 - a_edge) * leading
                    )
                evaluated[0, outside] = spike[outside] + evaluated[-1, outside]
                if self.coefficients[0] == 0:
                    continue
                # Through the tails G supplies the transport share of the movement.
                # Work with its conditional mean to retain the cancellation of the
                # same marginal prior density in the signed moment numerator.
                share = self.transport_coefficient / self.coefficients[0]
                edge_mean = self.transport_moment[j] / max(self.density[0, j], 1e-300)
                offset = edge_mean - share * (self.history_mean - self.x[j])
                transport_moment[outside] = evaluated[0, outside] * (
                    share * (self.history_mean - x[outside]) + a_edge * offset
                )
        np.maximum(evaluated, 0, out=evaluated)
        np.minimum(evaluated[1:], evaluated[0], out=evaluated[1:])
        np.clip(spike, 0, evaluated[0], out=spike)
        return result


def prior_grid(
    h,
    sd,
    sd_ref,
    level=0,
    backend="auto",
    *,
    pi0=0.5,
    nu=3.0,
    kappa=5.0,
    p_alpha=1.0,
    p_beta=1.0,
    floor_mult=1.0,
    global_layer=True,
    k1_disable_local=False,
):
    """Compute the prior on the unit local-slab scale with sd_ref = 1/sqrt(n_D)."""
    pi0, nu = _global_probability(pi0), _degrees_of_freedom(nu)
    h, sd = np.array(h, dtype=float), np.asarray(sd, dtype=float)
    if (
        h.ndim != 1
        or h.size == 0
        or sd.shape != h.shape
        or np.any(~np.isfinite(h))
        or np.any(~np.isfinite(sd) | (sd <= 0))
    ):
        raise ValueError("h and sd must be aligned finite vectors with positive sd")
    backend = resolve_backend(backend)
    p_alpha, p_beta = _positive(p_alpha, "p_alpha"), _positive(p_beta, "p_beta")
    sd_ref = _positive(sd_ref, "sd_ref")
    floor_mult = float(floor_mult)
    if not np.isfinite(floor_mult) or floor_mult < 0:
        raise ValueError("floor_mult must be finite and nonnegative")
    transport_sd = np.sqrt(floor_mult) * sd_ref
    sigma_G = _positive(kappa, "kappa") * sd_ref
    if not global_layer:
        pi0, transport_sd = 1.0, 0.0
    disable = len(h) == 1 and k1_disable_local
    local_tail = _student_tail_coefficient(nu)
    transport_tail = (1 - pi0) * local_tail * sigma_G**nu if np.isfinite(nu) else 0.0
    radius = (24 + 8 * level) * max(
        1.0, transport_sd, sigma_G, min(float(np.max(sd)), 4)
    )
    lo, hi = h.min() - radius, h.max() + radius
    narrow = 1 / np.sqrt(np.sum(1 / sd**2))
    # A very narrow spike is integrated over bins instead of sampled at their centers.
    step = min(0.06, max(transport_sd / 6, min(narrow, 1.0) / 6, 0.005)) / 2**level
    edges = int(np.ceil((hi - lo) / step))
    if edges + 1 > GRID_LIMIT:
        raise NumericalError(
            "historical grid exceeds node budget at required resolution"
        )
    step = (hi - lo) / edges
    x = np.linspace(lo, hi, edges + 1)
    if len(h) == 1 and nu == 3:
        p_local = 0.0 if disable else p_alpha / (p_alpha + p_beta)
        args = (h[0], sd[0] ** 2, transport_sd**2, sigma_G, p_local, pi0)
        density = _one_source_t3(x, *args)
        coefficient = transport_tail * np.array(
            [1, p_local, 1]
        ) + p_local * local_tail * np.array([1, 1, 1 - pi0])
        prior = PriorGrid(
            x,
            density[:-2],
            coefficient,
            density[-2],
            h[0],
            h,
            4.0,
            transport_tail,
            density[-1],
            4.0,
            pi0 * p_local * local_tail,
            0.0,
            args,
        )
        prior._check_branch_masses(pi0)
        return prior
    # Extra history nodes prevent half of the local tail from being discarded
    # at the convolution boundary, especially for a single historical study.
    buffer = int(np.ceil(max(12.0 if len(h) == 1 else 4.0, 8 * transport_sd) / step))
    n_history = edges + 1 + 2 * buffer
    if n_history > GRID_LIMIT or n_history * len(h) > 8_000_000:
        raise NumericalError(
            "historical grid exceeds node budget at required resolution"
        )
    extended_x = lo + np.arange(-buffer, edges + buffer + 1) * step
    hist, slab_probability, log_normalizer = _foreground_history(
        extended_x, step, h, sd, backend, nu, p_alpha, p_beta, disable
    )
    history_mean = np.dot(hist[0], extended_x) / hist[0].sum()

    max_lag = edges + buffer
    offsets = np.arange(-max_lag, max_lag + 1) * step
    normal_spike = np.zeros_like(offsets)
    if not global_layer:
        normal_spike[max_lag] = 1.0 / step
        kernel = normal_spike
        global_slab = np.zeros_like(offsets)
    elif min(transport_sd, sigma_G) >= 2 * step:
        kernel, global_slab = _transport_kernels(
            offsets, transport_sd, sigma_G, pi0, nu, backend
        )
        normal_spike = (
            pi0
            * np.exp(-0.5 * (offsets / transport_sd) ** 2)
            / (SQRT_2PI * transport_sd)
        )
    else:
        if sigma_G >= 2 * step:
            global_slab = (1 - pi0) * slab_t_density(
                offsets, transport_sd, sigma_G, nu, backend
            )
        else:
            # Average an unresolved slab over bins so its mass is preserved.
            lag = np.abs(offsets)
            if np.isinf(nu):
                scale = np.hypot(transport_sd, sigma_G)
                masses = ndtr((step / 2 - lag) / scale) - ndtr(
                    (-step / 2 - lag) / scale
                )
            else:
                nodes, weights = _hermite32()
                masses = sum(
                    weight
                    * (
                        stdtr(nu, (step / 2 - lag - transport_sd * node) / sigma_G)
                        - stdtr(nu, (-step / 2 - lag - transport_sd * node) / sigma_G)
                    )
                    for node, weight in zip(nodes, weights, strict=True)
                )
            global_slab = (1 - pi0) / step * masses
        # A zero design floor gives an atom at zero. For small positive floors
        # use Gaussian bin probabilities so the spike retains its mass.
        if transport_sd == 0:
            normal_spike[max_lag] = pi0 / step
        else:
            lag = np.abs(offsets)
            spike = ndtr((step / 2 - lag) / transport_sd) - ndtr(
                (-step / 2 - lag) / transport_sd
            )
            normal_spike = pi0 / step * spike
        kernel = normal_spike + global_slab
    density = fftconvolve(hist, kernel[None, :], axes=-1, mode="same")[
        :, buffer:-buffer
    ]
    global_joint = fftconvolve(hist[0], global_slab, mode="same")[buffer:-buffer]
    density = np.vstack((density, global_joint))
    roundoff = 64 * np.finfo(float).eps * np.max(density[0])
    if np.min(density) < -roundoff:
        raise NumericalError("FFT returned invalid prior masses")
    density = np.maximum(density, 0)
    if np.any(density[1:] > density[0] + roundoff):
        raise NumericalError("local slab numerators exceed total prior evidence")
    transport_moment = fftconvolve(hist[0], -offsets * kernel, mode="same")[
        buffer:-buffer
    ]
    spike_grid = fftconvolve(hist[0], normal_spike, mode="same")[buffer:-buffer]
    # Direct endpoint sums keep tiny densities and their signed moment
    # anchored to the same nonzero mass, even below absolute FFT roundoff.
    indices = np.arange(n_history)
    for j, index in ((0, buffer), (-1, edges + buffer)):
        lags = max_lag + index - indices
        density[:-1, j] = np.sum(hist * kernel[lags], axis=1)
        density[-1, j] = np.dot(hist[0], global_slab[lags])
        spike_grid[j] = np.dot(hist[0], normal_spike[lags])
        transport_moment[j] = np.dot(hist[0], -offsets[lags] * kernel[lags])
    spike_grid = np.maximum(spike_grid, 0)
    r = nu + 1
    spike_tail = 0.0
    if np.isfinite(nu) and not disable:
        spike_tail = float(
            np.exp(
                np.log(pi0)
                + _log_weights(len(h), p_alpha, p_beta)[-1]
                + len(h) * np.log(local_tail)
                - log_normalizer
            )
        )
    tail_power = r if global_layer or len(h) == 1 else len(h) * r
    coefficient = transport_tail * np.r_[1.0, slab_probability, 1.0]
    if len(h) == 1:
        # A single source contributes its own tail to both transport branches.
        coefficient += local_tail * slab_probability[0] * np.array([1, 1, 1 - pi0])
    elif not global_layer:
        # The leading local-only tail has all K local indicators in the slab.
        coefficient[:-1] = spike_tail
    prior = PriorGrid(
        x,
        density,
        coefficient,
        transport_moment,
        history_mean,
        h,
        tail_power,
        transport_tail,
        spike_grid,
        len(h) * r,
        spike_tail,
        log_normalizer,
    )
    prior._check_branch_masses(pi0)
    return prior


@dataclass(frozen=True)
class _Segment:
    coord: np.ndarray
    x: np.ndarray
    jacobian: np.ndarray | float
    edge: float = 0.0
    radius: float = 0.0
    side: int = 0
    power: float = 1.0

    def transform(self, coordinate):
        if self.side == 0:
            return coordinate
        denom = 1 - self.side * coordinate
        return self.edge + self.side * self.radius * (denom ** (-1 / self.power) - 1)

    def coordinate(self, x):
        if self.side == 0:
            return x
        distance = 1 + np.abs(x - self.edge) / self.radius
        return self.side * (1 - distance ** (-self.power))


def _segments(
    prior,
    center,
    width,
    level,
    *,
    finite_support=False,
    tail_degrees=np.inf,
    flat_tails=(False, False),
):
    lo, hi = prior.x[0], prior.x[-1]
    hint = np.asarray([], dtype=float)
    if center is not None:
        hint = center + width * np.linspace(-12, 12, 193 * 2**level)
    inside = np.unique(np.r_[prior.x, hint[(hint > lo) & (hint < hi)]])
    core = _Segment(inside, inside, 1.0)
    if finite_support:
        return [core]
    tails = []
    for edge, side, flat in zip((lo, hi), (-1, 1), flat_tails, strict=True):
        radius = abs(edge) or (hi - lo) / 2
        # For very heavy tails, a powered inverse distance keeps the mass
        # integrand bounded near the endpoint instead of concentrating it there.
        power = float(np.clip(tail_degrees, 0.1, 1.0)) if flat else 1.0
        beyond = hint[side * (hint - edge) > 0]
        extra = side * (1 - (1 + np.abs(beyond - edge) / radius) ** (-power))
        edge_extra = side * np.linspace(0, 1 - TAIL_DEPTH, 161 * 2**level)
        if flat and tail_degrees < 2.75:
            # Resolve the slowly decaying moment integrands near the
            # inverse-distance endpoint without widening the core grid.
            edge_extra = np.r_[
                edge_extra, side * (1 - np.geomspace(1e-11, 0.02, 160 * 2**level))
            ]
        coord = np.unique(np.r_[edge_extra, extra])
        denom = 1 - side * coord
        jacobian = (radius / power) * denom ** (-1 / power - 1)
        x = edge + side * radius * (denom ** (-1 / power) - 1)
        tails.append(_Segment(coord, x, jacobian, edge, radius, side, power))
    return [tails[0], core, tails[1]]


class IntegratedPosterior:
    """Posterior evaluation on a core grid and two inverse-distance tail grids."""

    def __init__(
        self,
        prior,
        likelihood,
        hint,
        level,
        *,
        tail_degrees=np.inf,
        flat_tails=(False, False),
    ):
        self.segments = _segments(
            prior,
            *hint,
            level,
            finite_support=isinstance(prior, _TabulatedPrior) and prior.outside is None,
            tail_degrees=tail_degrees,
            flat_tails=flat_tails,
        )
        log_values = []
        for segment in self.segments:
            logs = np.asarray(likelihood(segment.x), dtype=float)
            if logs.shape == ():
                logs = np.full(segment.x.shape, logs)
            if logs.shape != segment.x.shape or np.any(
                np.isnan(logs) | np.isposinf(logs)
            ):
                raise ValueError("log likelihood must be vectorized and finite or -inf")
            log_values.append(logs)
        max_log = max(np.max(logs) for logs in log_values)
        if not np.isfinite(max_log):
            raise NumericalError(
                "current likelihood has no mass on the integration grid"
            )
        detail = [
            prior.evaluate(s.x) * (np.exp(logs - max_log) * s.jacobian)
            for logs, s in zip(log_values, self.segments, strict=True)
        ]
        total = sum(
            trapezoid(d[0], x=s.coord)
            for d, s in zip(detail, self.segments, strict=True)
        )
        if not np.isfinite(total) or total <= 0:
            raise NumericalError("posterior integral is not positive and finite")
        self.pdfs = [d[0] / total for d in detail]
        self._cdf = []
        base = 0.0
        for density, s in zip(self.pdfs, self.segments, strict=True):
            cdf = base + cumulative_trapezoid(density, x=s.coord, initial=0.0)
            self._cdf.append(cdf)
            base = cdf[-1]
        self._cdf[-1][-1] = 1.0
        self.log_normalizing_integral = float(np.log(total) + max_log)
        extra_moments = np.zeros(2)
        extra_transport = 0.0
        if isinstance(prior, PriorGrid) and tail_degrees < 2.75:
            # The omitted mass after the last inverse-distance node is tiny.
            # Its finite moments can still matter near an existence threshold.
            for flat, index in zip(flat_tails, (0, -1), strict=True):
                if not flat:
                    continue
                tail_x = self.segments[index].x[index]
                likelihood_at_end = np.exp(log_values[index][index] - max_log) / total
                for order in (1, 2):
                    if tail_degrees > order:
                        remainder = (
                            likelihood_at_end
                            * abs(tail_x) ** (order - tail_degrees)
                            / (tail_degrees - order)
                        )
                        extra_moments[order - 1] += (
                            prior.coefficients[0] * np.sign(tail_x) ** order * remainder
                        )
                        if order == 1:
                            extra_transport -= (
                                prior.transport_coefficient
                                * np.sign(tail_x)
                                * remainder
                            )
        self._set_moments(tail_degrees, flat_tails, extra_moments)
        slabs = (
            sum(
                trapezoid(d[1:-2], x=s.coord, axis=1)
                for d, s in zip(detail, self.segments, strict=True)
            )
            / total
        )
        self.global_conflict_probability = float(
            np.clip(
                sum(
                    trapezoid(d[-2], x=s.coord)
                    for d, s in zip(detail, self.segments, strict=True)
                )
                / total,
                0,
                1,
            )
        )
        self.transport_mean = float(
            sum(
                trapezoid(d[-1], x=s.coord)
                for d, s in zip(detail, self.segments, strict=True)
            )
            / total
            + extra_transport
        )
        if self.sd <= 0 or np.any(
            ~np.isfinite(slabs) | (slabs < -1e-12) | (slabs > 1 + 1e-12)
        ):
            raise NumericalError("invalid posterior scale or local probability")
        self.slab_probability = np.clip(slabs, 0, 1)

    def _set_moments(self, tail_degrees, flat_tails, extra_moments):
        left, right = flat_tails
        if (left or right) and tail_degrees <= 1:
            self.mean = np.nan if left and right else (-np.inf if left else np.inf)
        else:
            self.mean = float(self._moment(lambda x: x) + extra_moments[0])
        if (left or right) and tail_degrees <= 2:
            self.sd = np.inf
        else:
            variance = self._moment(lambda x: (x - self.mean) ** 2)
            variance += extra_moments[1] - 2 * self.mean * extra_moments[0]
            self.sd = float(np.sqrt(variance))

    def _moment(self, function):
        return sum(
            trapezoid(function(s.x) * f, x=s.coord)
            for s, f in zip(self.segments, self.pdfs, strict=True)
        )

    def cdf(self, value):
        """Evaluate the cumulative posterior mass at a scalar value."""
        for s, f, cumulative in zip(self.segments, self.pdfs, self._cdf, strict=True):
            if value < s.x[0]:
                return float(cumulative[0])
            if value <= s.x[-1]:
                x = s.coordinate(value)
                i = np.clip(
                    np.searchsorted(s.coord, x, side="right") - 1, 0, len(f) - 2
                )
                fraction = (x - s.coord[i]) / (s.coord[i + 1] - s.coord[i])
                return float(
                    cumulative[i]
                    + (x - s.coord[i]) * (f[i] + fraction * (f[i + 1] - f[i]) / 2)
                )
        return 1.0

    def quantile(self, probability):
        """Invert the cumulative posterior mass at one or more probabilities."""
        p = np.asarray(probability, dtype=float)
        if np.any(~np.isfinite(p) | (p < 0) | (p > 1)):
            raise ValueError("quantile probabilities must be in [0, 1]")
        result = np.empty_like(p)
        result[p == 0], result[p == 1] = -np.inf, np.inf
        for s, f, cumulative in zip(self.segments, self.pdfs, self._cdf, strict=True):
            mask = (p > cumulative[0]) & (p <= cumulative[-1]) & (p < 1)
            target = p[mask]
            i = np.clip(
                np.searchsorted(cumulative, target, side="left") - 1, 0, len(f) - 2
            )
            width = s.coord[i + 1] - s.coord[i]
            scaled_mass = (target - cumulative[i]) / width
            root = np.sqrt(
                np.maximum(f[i] ** 2 + 2 * (f[i + 1] - f[i]) * scaled_mass, 0)
            )
            denom = f[i] + root
            fraction = np.divide(
                2 * scaled_mass, denom, out=np.zeros_like(denom), where=denom > 0
            )
            result[mask] = s.transform(s.coord[i] + width * np.clip(fraction, 0, 1))
        return result


def _student_tail_coefficient(nu):
    if nu == 3:
        return T3_TAIL_COEFFICIENT
    if np.isinf(nu):
        return 0.0
    return np.exp(
        gammaln((nu + 1) / 2)
        - gammaln(nu / 2)
        + nu / 2 * np.log(nu)
        - np.log(np.pi) / 2
    )


def slab_t_density(x, sd, scale, nu=3.0, backend="auto"):
    """Normal plus Student-t density, using the Voigt derivative at nu=3."""
    sd, scale, nu = float(sd), _positive(scale, "scale"), _degrees_of_freedom(nu)
    if not np.isfinite(sd) or sd < 0:
        raise ValueError("sd must be finite and nonnegative")
    backend = resolve_backend(backend)
    x = np.asarray(x, dtype=np.float64)
    if nu == 3 and sd > 0:
        return slab_density(x, sd, scale, backend)
    if np.isinf(nu):
        sigma = np.hypot(sd, scale)
        return np.exp(-0.5 * (x / sigma) ** 2) / (SQRT_2PI * sigma)
    factor = np.exp(gammaln((nu + 1) / 2) - gammaln(nu / 2)) / (
        np.sqrt(nu * np.pi) * scale
    )
    if sd == 0:
        return factor * (1 + (x / scale) ** 2 / nu) ** (-(nu + 1) / 2)

    gh_z, gh_p = _hermite32()
    if backend == "c":
        core, _ = _load_core()
        raw = core.slab_t_convolve(
            np.ascontiguousarray(x.ravel()), sd, scale, nu, gh_z, gh_p
        )
        return np.frombuffer(raw, dtype=np.float64).reshape(x.shape)
    scaled = x / (scale * np.sqrt(nu))
    offsets = (sd / (scale * np.sqrt(nu))) * gh_z
    return factor * sum(
        weight * (1 + (scaled - offset) ** 2) ** (-(nu + 1) / 2)
        for offset, weight in zip(offsets, gh_p, strict=True)
    )


def _transport_kernels(lags, sd_ref, sigma_G, pi0, nu, backend):
    backend = resolve_backend(backend)
    slab = (1 - pi0) * slab_t_density(lags, sd_ref, sigma_G, nu, backend)
    if backend == "c":
        core, _ = _load_core()
        # Voigt evaluation is shared across backends. Older installed binaries
        # can still accelerate local evidence and the other unchanged kernels.
        if hasattr(core, "transport_kernel_spike_slab"):
            raw = core.transport_kernel_spike_slab(
                lags.ravel(), slab.ravel(), sd_ref, pi0
            )
            return np.frombuffer(raw, dtype=np.float64).reshape(lags.shape), slab
    spike = np.exp(-0.5 * (lags / sd_ref) ** 2) / (SQRT_2PI * sd_ref)
    return pi0 * spike + slab, slab


def transport_kernel_density(lags, sd_ref, sigma_G, *, nu=3.0, pi0=0.5, backend="auto"):
    """Density of the global spike-and-slab convolved with reference error."""
    lags = np.asarray(lags, dtype=np.float64)
    return _transport_kernels(
        lags,
        _positive(sd_ref, "sd_ref"),
        _positive(sigma_G, "sigma_G"),
        _global_probability(pi0),
        _degrees_of_freedom(nu),
        backend,
    )[0]


def prior_density_on_grid(
    h,
    J,
    n,
    n_D,
    grid,
    *,
    pi0=0.5,
    nu=3.0,
    kappa=5.0,
    p_alpha=1.0,
    p_beta=1.0,
    floor_mult=1.0,
    backend="auto",
    level=1,
    return_global_slab=False,
    global_layer=True,
    k1_disable_local=False,
):
    """Evaluate the canonical rUIP prior, normalized over the supplied grid.

    The global slab scale is kappa times the reference standard error.
    A zero floor multiplier removes the Gaussian design variance. The
    optional weighted global-slab subdensity uses the total density's normalization.
    """
    h = np.asarray(h, dtype=np.float64)
    J = np.asarray(J, dtype=np.float64)
    grid = np.asarray(grid, dtype=np.float64)
    i_star = weighted_median_unit_information(J, n)
    if J.shape != h.shape or np.any(~np.isfinite(h)):
        raise ValueError("h must be finite and aligned with J and n")
    if (
        grid.ndim != 1
        or grid.size < 2
        or np.any(~np.isfinite(grid))
        or np.any(np.diff(grid) <= 0)
    ):
        raise ValueError("grid must be a finite strictly increasing vector")
    n_D = _positive(n_D, "n_D")
    s_star = i_star**-0.5
    center = float(np.median(h))
    pg = prior_grid(
        (h - center) / s_star,
        J**-0.5 / s_star,
        1 / np.sqrt(n_D),
        level,
        backend,
        pi0=pi0,
        nu=nu,
        kappa=kappa,
        p_alpha=p_alpha,
        p_beta=p_beta,
        floor_mult=floor_mult,
        global_layer=global_layer,
        k1_disable_local=k1_disable_local,
    )
    values = pg.evaluate((grid - center) / s_star)
    density = values[0] / s_star
    area = trapezoid(density, grid)
    if not area > 0:
        raise NumericalError("the evaluation grid contains no prior mass")
    if return_global_slab:
        return density / area, values[-2] / (s_star * area)
    return density / area


def cox_partial_loglik(x, log0, log1, d0, d1, backend="auto"):
    """Evaluate Breslow two-arm Cox partial log-likelihood over vector x."""
    x_arr = np.ascontiguousarray(np.atleast_1d(x), dtype=np.float64)
    l0 = np.ascontiguousarray(log0, dtype=np.float64)
    l1 = np.ascontiguousarray(log1, dtype=np.float64)
    d0_arr = np.ascontiguousarray(d0, dtype=np.float64)
    d1_arr = np.ascontiguousarray(d1, dtype=np.float64)
    if resolve_backend(backend) == "c":
        core, _ = _load_core()
        raw = core.cox_partial_loglik(x_arr, l0, l1, d0_arr, d1_arr)
        return np.frombuffer(raw, dtype=np.float64).copy()
    result = np.zeros_like(x_arr, dtype=np.float64)
    for start in range(0, len(x_arr), 256):
        t = x_arr[start : start + 256, None]
        a = np.logaddexp(l0, t + l1)
        b = np.logaddexp(l0 - t, l1)
        result[start : start + 256] = -(a * d0_arr + b * d1_arr).sum(axis=1)
    return result


def elir_ess(grid, density, unit_information, backend="auto"):
    """Expected Local Information Ratio (ELIR) prior ESS via Fisher information.

    Computes integral (pi'(theta)^2 / pi(theta)) dtheta / I_D on a uniform grid,
    which equals E_pi[-d^2/dtheta^2 log pi(theta)] / I_D by integration by parts.
    """
    grid_arr = np.ascontiguousarray(grid, dtype=np.float64)
    dens_arr = np.ascontiguousarray(density, dtype=np.float64)
    if (
        grid_arr.ndim != 1
        or grid_arr.size < 3
        or dens_arr.shape != grid_arr.shape
        or np.any(~np.isfinite(grid_arr))
        or np.any(~np.isfinite(dens_arr) | (dens_arr < 0))
        or not np.any(dens_arr)
    ):
        raise ValueError(
            "ELIR requires aligned finite grid and nonnegative density vectors"
        )
    step = float(grid_arr[1] - grid_arr[0])
    if step <= 0 or not np.allclose(np.diff(grid_arr), step, rtol=1e-6, atol=0):
        raise ValueError("ELIR requires a uniformly spaced, increasing grid")
    unit_info = _positive(unit_information, "unit_information")
    if resolve_backend(backend) == "c":
        core, _ = _load_core()
        return float(core.elir_ess_fisher(grid_arr, dens_arr, unit_info))
    d = np.maximum(dens_arr, 1e-300)
    d = d / float(trapezoid(d, grid_arr))
    dp = np.gradient(d, step)
    mask = d > 1e-14 * np.max(d)
    fisher_info = float(trapezoid((dp[mask] ** 2) / d[mask], grid_arr[mask]))
    return fisher_info / unit_info


def sharp_elir_bound(I_star, I_D, n_D, *, pi0=0.5, nu=3.0, kappa=5.0):
    """ELIR ESS upper bound from convexity of Fisher information."""
    ratio = _positive(I_star, "I_star") / _positive(I_D, "I_D")
    n_D = _positive(n_D, "n_D")
    pi0 = _global_probability(pi0)
    nu = _degrees_of_freedom(nu)
    kappa = _positive(kappa, "kappa")
    fisher_ratio = 1.0 if np.isinf(nu) else (nu + 1) / (nu + 3)
    multiplier = min(1.0, pi0 + (1 - pi0) * fisher_ratio / kappa**2)
    return n_D * ratio * multiplier


def gaussian_posterior_batch(grid, prior_density, y, J_cur, backend="auto"):
    """Batched 1D Gaussian posterior moments and equal-tail 95% intervals."""
    grid_arr = np.ascontiguousarray(grid, dtype=np.float64)
    log_prior = np.ascontiguousarray(
        np.log(np.maximum(prior_density, 1e-300)), dtype=np.float64
    )
    y_arr = np.ascontiguousarray(y, dtype=np.float64)
    J_cur = _positive(J_cur, "J_cur")
    if resolve_backend(backend) == "c":
        core, _ = _load_core()
        m_b, s_b, lo_b, hi_b = core.gaussian_posterior_batch(
            grid_arr, log_prior, y_arr, J_cur
        )
        return (
            np.frombuffer(m_b, dtype=np.float64).copy(),
            np.frombuffer(s_b, dtype=np.float64).copy(),
            np.frombuffer(lo_b, dtype=np.float64).copy(),
            np.frombuffer(hi_b, dtype=np.float64).copy(),
        )
    n_rep = len(y_arr)
    means = np.empty(n_rep, dtype=np.float64)
    sds = np.empty(n_rep, dtype=np.float64)
    lows = np.empty(n_rep, dtype=np.float64)
    highs = np.empty(n_rep, dtype=np.float64)
    chunk = 250
    for s in range(0, n_rep, chunk):
        ys = y_arr[s : s + chunk]
        log_post = (
            log_prior[None, :] - 0.5 * J_cur * (ys[:, None] - grid_arr[None, :]) ** 2
        )
        log_post -= np.max(log_post, axis=1, keepdims=True)
        w = np.exp(log_post)
        w /= trapezoid(w, grid_arr, axis=1)[:, None]
        m = trapezoid(w * grid_arr[None, :], grid_arr, axis=1)
        v = trapezoid(w * (grid_arr[None, :] - m[:, None]) ** 2, grid_arr, axis=1)
        cdf = cumulative_trapezoid(w, grid_arr, axis=1, initial=0.0)
        cdf /= cdf[:, -1:]
        means[s : s + chunk] = m
        sds[s : s + chunk] = np.sqrt(np.maximum(v, 1e-15))
        for i in range(len(ys)):
            lows[s + i] = np.interp(0.025, cdf[i], grid_arr)
            highs[s + i] = np.interp(0.975, cdf[i], grid_arr)
    return means, sds, lows, highs


def two_arm_superiority_batch(grid, prior_density, y_c, J_c, y_a, J_a, backend="auto"):
    """Exact two-arm P(theta_A > theta_C | y_C, y_A, H) with flat prior on theta_A."""
    grid_arr = np.ascontiguousarray(grid, dtype=np.float64)
    log_prior = np.ascontiguousarray(
        np.log(np.maximum(prior_density, 1e-300)), dtype=np.float64
    )
    yc_arr = np.ascontiguousarray(y_c, dtype=np.float64)
    ya_arr = np.ascontiguousarray(y_a, dtype=np.float64)
    J_c = _positive(J_c, "J_c")
    J_a = _positive(J_a, "J_a")
    if resolve_backend(backend) == "c":
        core, _ = _load_core()
        raw = core.two_arm_superiority_batch(
            grid_arr, log_prior, yc_arr, J_c, ya_arr, J_a
        )
        return np.frombuffer(raw, dtype=np.float64).copy()
    n_rep = len(yc_arr)
    probs = np.empty(n_rep, dtype=np.float64)
    sqrt_ja = float(np.sqrt(J_a))
    chunk = 250
    for s in range(0, n_rep, chunk):
        ycs = yc_arr[s : s + chunk]
        yas = ya_arr[s : s + chunk]
        log_post = (
            log_prior[None, :] - 0.5 * J_c * (ycs[:, None] - grid_arr[None, :]) ** 2
        )
        log_post -= np.max(log_post, axis=1, keepdims=True)
        w = np.exp(log_post)
        w /= trapezoid(w, grid_arr, axis=1)[:, None]
        phi_mat = ndtr(sqrt_ja * (yas[:, None] - grid_arr[None, :]))
        probs[s : s + chunk] = trapezoid(w * phi_mat, grid_arr, axis=1)
    return probs


def posterior_batch(
    grid: np.ndarray, prior: np.ndarray, loglik: np.ndarray, *, chunk: int = 128
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized posterior normalization and moments with chunked quantiles."""
    log_prior = np.log(np.maximum(prior, 1e-300))
    n_rep = loglik.shape[0]
    means = np.empty(n_rep)
    lower = np.empty(n_rep)
    upper = np.empty(n_rep)
    for start in range(0, n_rep, chunk):
        stop = min(start + chunk, n_rep)
        logp = loglik[start:stop] + log_prior[None, :]
        logp -= np.max(logp, axis=1, keepdims=True)
        density = np.exp(logp)
        area = trapezoid(density, grid, axis=1)
        if np.any(~np.isfinite(area) | (area <= 0)):
            raise FloatingPointError("posterior grid has no finite mass")
        density /= area[:, None]
        means[start:stop] = trapezoid(density * grid[None, :], grid, axis=1)
        cdf = cumulative_trapezoid(density, grid, axis=1, initial=0.0)
        cdf /= cdf[:, -1, None]
        for row in range(stop - start):
            lower[start + row] = np.interp(0.025, cdf[row], grid)
            upper[start + row] = np.interp(0.975, cdf[row], grid)
    return means, lower, upper


def cox_failure_risks(time, event, treatment):
    """Return padded event risk proportions and treated counts, with Breslow ties."""
    order = np.argsort(-time, axis=1, kind="stable")
    t = np.take_along_axis(time, order, axis=1)
    e = np.take_along_axis(event, order, axis=1)
    arm = np.take_along_axis(np.broadcast_to(treatment, time.shape), order, axis=1)
    n = time.shape[1]
    indices = np.arange(n)
    last = np.c_[t[:, :-1] != t[:, 1:], np.ones(len(t), dtype=bool)]
    endpoint = np.minimum.accumulate(np.where(last, indices, n)[:, ::-1], axis=1)[
        :, ::-1
    ]
    risk1 = np.take_along_axis(np.cumsum(arm, axis=1), endpoint, axis=1)
    risk_size = endpoint + 1
    keep = e & (risk1 > 0) & (risk1 < risk_size)
    failures = keep.sum(axis=1)
    # Drop padded non-events up front so subsequent sums scale with failures.
    gather = np.argsort(~keep, kind="stable", axis=1)[:, : failures.max()]
    valid = np.arange(gather.shape[1]) < failures[:, None]
    proportion = np.take_along_axis(risk1 / risk_size, gather, axis=1)
    treated = np.sum(keep * arm, axis=1)
    return np.where(valid, proportion, 0.5), valid, treated


def cox_loglik_batch(grid, proportion, valid, treated):
    """Cox partial log-likelihood relative to zero from Breslow risk counts."""
    n_events = valid.sum(axis=1)
    log_denom = np.logaddexp(0, grid) - np.log(2)
    loglik = treated[:, None] * grid - n_events[:, None] * log_denom
    # 1 + p*(exp(theta)-1) = (1+exp(theta))/2 * (1+a*q).
    # For |a|<=1/2, truncating log(1+a*q) at order 40 has
    # absolute error <= 2**-40/41 per event since |q|<=1.
    a = 2 * proportion - 1
    q = np.tanh(grid / 2)
    ordinary = np.where(valid & (np.abs(a) <= 0.5), a, 0.0)
    order = np.arange(1, 41)
    coefficients = np.empty((len(a), len(order)))
    power = ordinary.copy()
    for idx, k in enumerate(order):
        coefficients[:, idx] = power.sum(axis=1) * ((-1.0) ** (k + 1) / k)
        power *= ordinary
    loglik -= coefficients @ q[None, :] ** order[:, None]
    # Risk sets more imbalanced than 25:75 use the exact expression.
    extreme = valid & (np.abs(a) > 0.5)
    for i in np.flatnonzero(extreme.any(axis=1)):
        loglik[i] -= np.log1p(a[i, extreme[i], None] * q).sum(axis=0)
    return loglik


def cox_mle_batch(proportion, valid, treated):
    """Simultaneous Newton updates and observed information for finite estimates."""
    logodds = np.log(proportion) - np.log1p(-proportion)
    finite = (treated > 0) & (treated < valid.sum(axis=1))
    theta = np.zeros(len(treated))
    for _ in range(40):
        p = expit(theta[:, None] + logodds)
        score = treated - np.sum(p * valid, axis=1)
        information = np.sum(p * (1 - p) * valid, axis=1)
        step = np.divide(
            score,
            information,
            out=np.zeros_like(theta),
            where=finite & (information > 0),
        )
        theta += np.clip(step, -2.0, 2.0)
        if np.max(np.abs(step)) < 1e-10:
            break
    p = expit(theta[:, None] + logodds)
    information = np.sum(p * (1 - p) * valid, axis=1)
    return np.where(finite, theta, np.nan), np.where(finite, information, 0.0)


# Benchmark prior densities and batch kernels


_HS_GLOBAL_GL_ORDER = 28
_HS_LOCAL_GL_ORDER = 24
_POWER_GL_ORDER = 12
_POWER_SOBOL_POWER = 13
_POWER_SOBOL_SEED = 20261209


def _norm_pdf(x, mu, var):
    return np.exp(-0.5 * (x - mu) ** 2 / var) / np.sqrt(2.0 * np.pi * var)


def _map_predictive_components(
    h, J, n, grid, tau_grid_n, tau_max_scale, tau_scale=None
):
    h_arr = np.asarray(h, dtype=np.float64)
    J_arr = np.asarray(J, dtype=np.float64)
    n_arr = np.asarray(n, dtype=np.float64)
    grid_arr = np.asarray(grid, dtype=np.float64)
    J_plus = float(np.sum(J_arr))
    h_bar = float(np.sum(J_arr * h_arr) / J_plus)
    v_U = float(np.sum(n_arr) / J_plus)
    tau_scale = (
        math.sqrt(v_U) / 2.0 if tau_scale is None else _positive(tau_scale, "tau_scale")
    )

    gl_x, gl_w = np.polynomial.legendre.leggauss(tau_grid_n)
    tau_max = tau_max_scale * tau_scale
    tau = 0.5 * tau_max * (gl_x + 1.0)
    dw = 0.5 * tau_max * gl_w

    log_post_tau = np.empty_like(tau)
    mu_map = np.empty_like(tau)
    var_pred = np.empty_like(tau)
    for idx, tv in enumerate(tau):
        r_k = 1.0 / (1.0 / J_arr + tv**2)
        R_map = float(np.sum(r_k))
        mu_m = float(np.sum(r_k * h_arr) / R_map)
        mu_map[idx] = mu_m
        var_pred[idx] = 1.0 / R_map + tv**2
        if len(h_arr) > 1:
            log_lik = (
                0.5 * float(np.sum(np.log(r_k)))
                - 0.5 * math.log(R_map)
                - 0.5 * float(np.sum(r_k * (h_arr - mu_m) ** 2))
            )
        else:
            log_lik = 0.0
        log_prior_t = -0.5 * (tv / tau_scale) ** 2
        log_post_tau[idx] = log_lik + log_prior_t + math.log(float(dw[idx]))

    log_post_tau -= logsumexp(log_post_tau)
    wt = np.exp(log_post_tau)

    map_dens = np.sum(
        wt[:, None] * _norm_pdf(grid_arr[None, :], mu_map[:, None], var_pred[:, None]),
        axis=0,
    )
    return grid_arr, map_dens, h_bar, v_U


def rmap_prior_density(
    h, J, n, grid, *, w_map=0.8, v_r_mult=1.0, tau_scale=None, backend="auto"
):
    """Exact robust MAP prior with configurable MAP weight w_map."""
    resolve_backend(backend)
    grid_arr, map_dens, h_bar, v_U = _map_predictive_components(
        h, J, n, grid, 48, 6.0, tau_scale
    )
    rob_dens = _norm_pdf(grid_arr, h_bar, v_r_mult * v_U)
    dens = w_map * map_dens + (1.0 - w_map) * rob_dens
    dens = np.maximum(dens, 1e-300)
    return dens / float(trapezoid(dens, grid_arr))


def student_t_rmap_prior_density(
    h,
    J,
    n,
    grid,
    w_map=0.8,
    df=3.0,
    tau_grid_n=40,
    *,
    tau_scale=None,
    backend="auto",
):
    """Robust MAP prior with a Student-t vague component on the Gaussian scale."""
    resolve_backend(backend)
    grid_arr, map_dens, h_bar, v_U = _map_predictive_components(
        h, J, n, grid, tau_grid_n, 8.0, tau_scale
    )
    vague_t = t.pdf(grid_arr, df=df, loc=h_bar, scale=math.sqrt(v_U))
    return w_map * map_dens + (1.0 - w_map) * vague_t


t_rmap_prior_density = student_t_rmap_prior_density


def commensurate_prior_density(
    h,
    J,
    n,
    grid,
    *,
    p_spike=0.5,
    spike_precision=200.0,
    slab_low=0.005,
    slab_high=2.0,
    backend="auto",
):
    """Pooled commensurate prior with spike probability p_spike."""
    resolve_backend(backend)
    spike_precision = _positive(spike_precision, "spike_precision")
    slab_low = _positive(slab_low, "slab_low")
    slab_high = _positive(slab_high, "slab_high")
    if slab_high <= slab_low or not 0 <= p_spike <= 1:
        raise ValueError("require slab_high > slab_low and p_spike in [0, 1]")
    h_arr = np.asarray(h, dtype=np.float64)
    J_arr = np.asarray(J, dtype=np.float64)
    n_arr = np.asarray(n, dtype=np.float64)
    grid_arr = np.asarray(grid, dtype=np.float64)
    J_plus = float(np.sum(J_arr))
    h_bar = float(np.sum(J_arr * h_arr) / J_plus)
    v_U = float(np.sum(n_arr) / J_plus)

    gl_x, gl_w = np.polynomial.legendre.leggauss(32)
    kappa = slab_low + 0.5 * (slab_high - slab_low) * (gl_x + 1.0)
    kw = 0.5 * gl_w
    slab = np.sum(
        kw[:, None]
        * _norm_pdf(grid_arr[None, :], h_bar, 1.0 / J_plus + v_U / kappa[:, None]),
        axis=0,
    )
    spike = _norm_pdf(grid_arr, h_bar, 1.0 / J_plus + v_U / spike_precision)
    dens = (1.0 - p_spike) * slab + p_spike * spike
    dens = np.maximum(dens, 1e-300)
    return dens / float(trapezoid(dens, grid_arr))


def uip_prior_density(
    h, J, n, n_D, grid, *, n_draws=512, seed=20261209, backend="auto"
):
    """Capped Gaussian-summary unit information prior (UIP)."""
    resolve_backend(backend)
    n_draws = int(_n_scalar(n_draws, "n_draws"))
    h_arr = np.asarray(h, dtype=np.float64)
    J_arr = np.asarray(J, dtype=np.float64)
    n_arr = np.asarray(n, dtype=np.float64)
    grid_arr = np.asarray(grid, dtype=np.float64)
    k = len(h_arr)
    rng = np.random.default_rng(seed)
    alpha = np.minimum(1.0, n_arr / float(n_D))
    q_mat = np.ones((1, 1)) if k == 1 else rng.dirichlet(alpha, size=n_draws)
    M_max = min(float(n_D), float(np.sum(n_arr)))
    I_U = J_arr / n_arr
    gl_x, gl_w = np.polynomial.legendre.leggauss(16)
    u_nodes = 0.5 * (gl_x + 1.0)
    u_w = 0.5 * gl_w

    dens = np.zeros_like(grid_arr)
    for q in q_mat:
        mu_q = float(np.dot(q, h_arr))
        J_max = M_max * float(np.dot(q, I_U))
        var_m = 1.0 / (u_nodes * J_max)
        dens += np.sum(
            u_w[:, None] * _norm_pdf(grid_arr[None, :], mu_q, var_m[:, None]), axis=0
        )
    dens /= len(q_mat)
    dens = np.maximum(dens, 1e-300)
    return dens / float(trapezoid(dens, grid_arr))


def ruip_local_prior_density(
    h,
    J,
    n,
    grid,
    *,
    nu=3.0,
    local_prior=(1.0, 1.0),
    k1_disable_local=False,
    backend="auto",
):
    """Local-only rUIP evidence density retained for explicit comparisons."""
    h_arr = np.asarray(h, dtype=np.float64)
    J_arr = np.asarray(J, dtype=np.float64)
    n_arr = np.asarray(n, dtype=np.float64)
    grid_arr = np.ascontiguousarray(grid, dtype=np.float64)
    I_star = weighted_median_unit_information(J_arr, n_arr)
    s_star = I_star**-0.5
    k = len(h_arr)

    log_spike = np.empty((k, len(grid_arr)), dtype=np.float64)
    log_slab = np.empty((k, len(grid_arr)), dtype=np.float64)
    for idx in range(k):
        sd_k = float(J_arr[idx] ** -0.5)
        diff = h_arr[idx] - grid_arr
        log_spike[idx] = -0.5 * (diff / sd_k) ** 2 - math.log(SQRT_2PI * sd_k)
        b_vals = slab_t_density(diff, sd_k, s_star, nu=nu, backend=backend)
        log_slab[idx] = np.log(np.maximum(b_vals, 1e-300))

    a, b = local_prior
    log_e, _ = local_evidence(
        log_spike,
        log_slab,
        backend=backend,
        p_alpha=a,
        p_beta=b,
        k1_disable_local=k1_disable_local,
    )
    log_e = log_e - np.max(log_e)
    dens = np.maximum(np.exp(log_e), 1e-300)
    return dens / float(trapezoid(dens, grid_arr))


@lru_cache
def _half_cauchy_gl(order):
    """Probability-scale GL nodes and weights for a standard half-Cauchy."""
    x, weight = np.polynomial.legendre.leggauss(order)
    probability = 0.5 * (x + 1.0)
    scale = np.tan(0.5 * math.pi * probability)
    return scale, 0.5 * weight


def hs_pb_prior_density(h, J, n, grid, *, backend="auto"):
    """Potential-bias horseshoe with global HC(s_star) and local HC(1) scales."""
    resolve_backend(backend)  # Validate the shared comparator backend contract.
    h_arr = np.asarray(h, dtype=np.float64)
    J_arr = np.asarray(J, dtype=np.float64)
    n_arr = np.asarray(n, dtype=np.float64)
    grid_arr = np.ascontiguousarray(grid, dtype=np.float64)
    s_star = weighted_median_unit_information(J_arr, n_arr) ** -0.5
    global_scale, global_weight = _half_cauchy_gl(_HS_GLOBAL_GL_ORDER)
    local_scale, local_weight = _half_cauchy_gl(_HS_LOCAL_GL_ORDER)

    log_integrand = np.empty((_HS_GLOBAL_GL_ORDER, len(grid_arr)), dtype=np.float64)
    for global_idx, tau_unit in enumerate(global_scale):
        tau = s_star * float(tau_unit)
        log_product = np.zeros(len(grid_arr), dtype=np.float64)
        for h_k, J_k in zip(h_arr, J_arr, strict=True):
            variance = 1.0 / float(J_k) + (tau * local_scale) ** 2
            local_density = np.sum(
                local_weight[:, None]
                * _norm_pdf(grid_arr[None, :], float(h_k), variance[:, None]),
                axis=0,
            )
            log_product += np.log(np.maximum(local_density, 1e-300))
        log_integrand[global_idx] = (
            math.log(float(global_weight[global_idx])) + log_product
        )

    log_density = logsumexp(log_integrand, axis=0)
    density = np.exp(log_density - np.max(log_density))
    density = np.maximum(density, 1e-300)
    return density / float(trapezoid(density, grid_arr))


@lru_cache
def _power_nodes(k, a=1.0, b=1.0):
    if k <= 3:
        if a == b == 1.0:
            x, weight = np.polynomial.legendre.leggauss(_POWER_GL_ORDER)
            x, weight = 0.5 * (x + 1.0), 0.5 * weight
        else:
            x, weight = roots_jacobi(_POWER_GL_ORDER, b - 1, a - 1)
            x, weight = 0.5 * (x + 1.0), weight / weight.sum()
        node_mesh = np.meshgrid(*([x] * k), indexing="ij")
        weight_mesh = np.meshgrid(*([weight] * k), indexing="ij")
        nodes = np.stack(node_mesh, axis=-1).reshape(-1, k)
        weights = np.prod(np.stack(weight_mesh, axis=-1), axis=-1).ravel()
        return nodes, weights
    nodes = qmc.Sobol(k, scramble=True, seed=_POWER_SOBOL_SEED).random_base2(
        _POWER_SOBOL_POWER
    )
    if (a, b) != (1.0, 1.0):
        nodes = betaincinv(a, b, nodes)
    return nodes, np.full(len(nodes), 1.0 / len(nodes))


def power_prior_density(
    h, J, n, grid, *, base_var_mult=10.0, alpha_prior=(1.0, 1.0), backend="auto"
):
    """Normalized power prior with independent Beta powers and a scaled base variance.

    The Normal base prior is centered at zero with variance `base_var_mult * v_U`,
    where `v_U = sum(n) / sum(J)` is the pooled unit variance.
    """
    resolve_backend(backend)
    a, b = _beta_shapes(alpha_prior, "alpha_prior")
    h_arr = np.asarray(h, dtype=np.float64)
    J_arr = np.asarray(J, dtype=np.float64)
    n_arr = np.asarray(n, dtype=np.float64)
    grid_arr = np.asarray(grid, dtype=np.float64)
    v_U = float(np.sum(n_arr) / np.sum(J_arr))
    base_var_mult = float(base_var_mult)
    if not np.isfinite(base_var_mult) or base_var_mult <= 0:
        raise ValueError("base_var_mult must be positive and finite")
    base_precision = 1.0 / (base_var_mult * v_U)
    nodes, weights = _power_nodes(len(h_arr), a, b)
    precision = base_precision + nodes @ J_arr
    means = (nodes * J_arr[None, :]) @ h_arr / precision

    density = np.zeros_like(grid_arr)
    for start in range(0, len(nodes), 512):
        stop = min(start + 512, len(nodes))
        density += np.sum(
            weights[start:stop, None]
            * _norm_pdf(
                grid_arr[None, :],
                means[start:stop, None],
                1.0 / precision[start:stop, None],
            ),
            axis=0,
        )
    density = np.maximum(density, 1e-300)
    return density / float(trapezoid(density, grid_arr))


pp_prior_density = normalized_power_prior_density = power_prior_density


def _mem_hyperparams(h, J, n, *, prior_mean=None, center_mode="zero"):
    h_arr = np.ascontiguousarray(h, dtype=np.float64)
    J_arr = np.ascontiguousarray(J, dtype=np.float64)
    n_arr = np.ascontiguousarray(n, dtype=np.float64)
    I_star = weighted_median_unit_information(J_arr, n_arr)
    v0 = 10.0 / I_star
    tau0 = 1.0 / v0
    if prior_mean is not None:
        mu0 = float(prior_mean)
        if not np.isfinite(mu0):
            raise ValueError("prior_mean must be finite")
    elif center_mode == "zero":
        mu0 = 0.0
    elif center_mode == "precision_weighted":
        mu0 = float(np.sum(J_arr * h_arr) / np.sum(J_arr))
    else:
        raise ValueError("center_mode must be 'zero' or 'precision_weighted'")
    return h_arr, J_arr, tau0, mu0


def _mem_cluster_log_marg_py(tau0, mu0, vals, precs):
    if len(vals) == 0:
        return 0.0
    dh = vals - mu0
    sp = float(np.sum(precs))
    spdh = float(np.sum(precs * dh))
    spdh2 = float(np.sum(precs * dh * dh))
    P = tau0 + sp
    q = max(0.0, spdh2 - (spdh * spdh) / P)
    return (
        0.5 * (math.log(tau0) - math.log(P))
        + 0.5 * float(np.sum(np.log(precs / (2.0 * math.pi))))
        - 0.5 * q
    )


def mem_prior_density(
    h,
    J,
    n,
    grid,
    *,
    prior_exch=0.5,
    prior_mean=None,
    center_mode="zero",
    backend="auto",
):
    """Exact MEM prior with independent source exchangeability indicators.

    The Gaussian base mean defaults to zero. Supply a fixed reference
    `prior_mean` when zero is unsuitable for the analysis scale. The
    `precision_weighted` mode retains the historical plug-in center.
    """
    h_arr, J_arr, tau0, mu0 = _mem_hyperparams(
        h, J, n, prior_mean=prior_mean, center_mode=center_mode
    )
    grid_arr = np.ascontiguousarray(grid, dtype=np.float64)
    if not 0.0 < prior_exch < 1.0:
        raise ValueError("prior_exch must be in (0,1)")
    active_backend = resolve_backend(backend)
    if len(h_arr) <= 3 and active_backend == "c":
        core, _ = _load_core()
        raw = core.mem_prior_grid(h_arr, J_arr, tau0, mu0, float(prior_exch), grid_arr)
        return np.frombuffer(raw, dtype=np.float64).copy()

    log_dens = np.log(_norm_pdf(grid_arr, mu0, 1.0 / tau0))
    log_pe = math.log(float(prior_exch))
    log_1mpe = math.log1p(-float(prior_exch))
    for h_k, J_k in zip(h_arr, J_arr, strict=True):
        log_ind = _mem_cluster_log_marg_py(
            tau0, mu0, np.asarray([h_k]), np.asarray([J_k])
        )
        log_exch = -0.5 * float(J_k) * (grid_arr - float(h_k)) ** 2 + 0.5 * math.log(
            float(J_k) / (2.0 * math.pi)
        )
        log_dens += np.logaddexp(log_1mpe + log_ind, log_pe + log_exch)
    log_dens -= np.max(log_dens)
    dens = np.exp(log_dens)
    dens = np.maximum(dens, 1e-300)
    return dens / float(trapezoid(dens, grid_arr))


def mem_posterior_gaussian(
    h,
    J,
    n,
    y,
    J_cur,
    *,
    prior_exch=0.5,
    prior_mean=None,
    center_mode="zero",
    compute_ci=True,
    backend="auto",
):
    """Exact 2^K MEM Gaussian posterior moments, interval, and mixture components."""
    resolve_backend(backend)
    h_arr, J_arr, tau0, mu0 = _mem_hyperparams(
        h, J, n, prior_mean=prior_mean, center_mode=center_mode
    )
    if not 0.0 < prior_exch < 1.0:
        raise ValueError("prior_exch must be in (0,1)")
    k = len(h_arr)
    log_ind = np.array(
        [
            _mem_cluster_log_marg_py(tau0, mu0, h_arr[i : i + 1], J_arr[i : i + 1])
            for i in range(k)
        ]
    )
    n_models = 1 << k
    log_w = np.empty(n_models, dtype=np.float64)
    means = np.empty(n_models, dtype=np.float64)
    vars_ = np.empty(n_models, dtype=np.float64)
    log_pe = math.log(prior_exch)
    log_1mpe = math.log(1.0 - prior_exch)
    for mask in range(n_models):
        in_idx = [i for i in range(k) if (mask >> i) & 1]
        out_idx = [i for i in range(k) if not ((mask >> i) & 1)]
        vals = np.concatenate(([float(y)], h_arr[in_idx]))
        precs = np.concatenate(([float(J_cur)], J_arr[in_idx]))
        ll = _mem_cluster_log_marg_py(tau0, mu0, vals, precs) + float(
            np.sum(log_ind[out_idx])
        )
        lp = len(in_idx) * log_pe + len(out_idx) * log_1mpe
        log_w[mask] = ll + lp
        P = tau0 + float(np.sum(precs))
        means[mask] = mu0 + float(np.sum(precs * (vals - mu0))) / P
        vars_[mask] = 1.0 / P

    log_w -= logsumexp(log_w)
    w = np.exp(log_w)
    post_mean = float(np.sum(w * means))
    post_var = float(np.sum(w * (vars_ + (means - post_mean) ** 2)))
    post_sd = math.sqrt(max(post_var, 1e-15))
    sds = np.sqrt(vars_)
    if not compute_ci:
        return post_mean, post_sd, np.nan, np.nan, w, means, sds

    def cdf(x):
        return float(np.sum(w * ndtr((x - means) / sds)))

    lo = brentq(
        lambda x: cdf(x) - 0.025, post_mean - 15 * post_sd, post_mean + 15 * post_sd
    )
    hi = brentq(
        lambda x: cdf(x) - 0.975, post_mean - 15 * post_sd, post_mean + 15 * post_sd
    )
    return post_mean, post_sd, float(lo), float(hi), w, means, sds


def mem_posterior_gaussian_enumerated(h, J, n, grid, y, J_cur, *, backend="auto"):
    """Benchmark explicit MEM configuration enumeration and posterior evaluation."""
    backend = resolve_backend(backend)
    if backend == "python":
        return mem_posterior_gaussian(h, J, n, y, J_cur)[:4]
    core, _ = _load_core()
    h_mem, J_mem, tau0, mu0 = _mem_hyperparams(h, J, n)
    raw = core.mem_prior_grid(h_mem, J_mem, tau0, mu0, 0.5, grid)
    density = np.frombuffer(raw, dtype=np.float64)
    return tuple(
        float(x[0])
        for x in gaussian_posterior_batch(
            grid, density, np.array([y]), J_cur, backend=backend
        )
    )


def mem_two_arm_superiority_batch(
    h,
    J,
    n,
    y_c,
    J_c,
    y_a,
    J_a,
    *,
    prior_exch=0.5,
    prior_mean=None,
    center_mode="zero",
    backend="auto",
):
    """Exact 2^K MEM two-arm P(theta_A > theta_C | y_C, y_A, H) over a batch."""
    h_arr, J_arr, tau0, mu0 = _mem_hyperparams(
        h, J, n, prior_mean=prior_mean, center_mode=center_mode
    )
    if not 0.0 < prior_exch < 1.0:
        raise ValueError("prior_exch must be in (0,1)")
    yc_arr = np.ascontiguousarray(y_c, dtype=np.float64)
    ya_arr = np.ascontiguousarray(y_a, dtype=np.float64)
    if resolve_backend(backend) == "c" and len(h_arr) <= 20:
        core, _ = _load_core()
        raw = core.mem_two_arm_batch(
            h_arr,
            J_arr,
            tau0,
            mu0,
            yc_arr,
            float(J_c),
            ya_arr,
            float(J_a),
            float(prior_exch),
        )
        return np.frombuffer(raw, dtype=np.float64).copy()

    k = len(h_arr)
    n_models = 1 << k
    dh = h_arr - mu0
    log_p_2pi = np.log(J_arr / (2.0 * math.pi))
    log_ind = np.array(
        [
            _mem_cluster_log_marg_py(tau0, mu0, h_arr[i : i + 1], J_arr[i : i + 1])
            for i in range(k)
        ]
    )
    log_pe = math.log(prior_exch)
    log_1mpe = math.log(1.0 - prior_exch)
    log_jc_2pi = math.log(float(J_c) / (2.0 * math.pi))
    inv_ja = 1.0 / float(J_a)

    sub_sp = np.empty(n_models, dtype=np.float64)
    sub_spdh = np.empty(n_models, dtype=np.float64)
    sub_spdh2 = np.empty(n_models, dtype=np.float64)
    sub_slogp = np.empty(n_models, dtype=np.float64)
    sub_out_ll = np.empty(n_models, dtype=np.float64)
    sub_lp = np.empty(n_models, dtype=np.float64)
    for mask in range(n_models):
        in_idx = [i for i in range(k) if (mask >> i) & 1]
        out_idx = [i for i in range(k) if not ((mask >> i) & 1)]
        sub_sp[mask] = float(np.sum(J_arr[in_idx]))
        sub_spdh[mask] = float(np.sum(J_arr[in_idx] * dh[in_idx]))
        sub_spdh2[mask] = float(np.sum(J_arr[in_idx] * dh[in_idx] ** 2))
        sub_slogp[mask] = float(np.sum(log_p_2pi[in_idx]))
        sub_out_ll[mask] = float(np.sum(log_ind[out_idx]))
        sub_lp[mask] = len(in_idx) * log_pe + len(out_idx) * log_1mpe

    dyc = yc_arr[:, None] - mu0
    sp = float(J_c) + sub_sp[None, :]
    spdh = float(J_c) * dyc + sub_spdh[None, :]
    spdh2 = float(J_c) * (dyc**2) + sub_spdh2[None, :]
    P = tau0 + sp
    q = np.maximum(0.0, spdh2 - (spdh**2) / P)
    log_w = (
        0.5 * (math.log(tau0) - np.log(P))
        + 0.5 * (log_jc_2pi + sub_slogp[None, :])
        - 0.5 * q
        + sub_out_ll[None, :]
        + sub_lp[None, :]
    )
    log_w -= logsumexp(log_w, axis=1, keepdims=True)
    w = np.exp(log_w)
    means = mu0 + spdh / P
    tot_sds = np.sqrt(1.0 / P + inv_ja)
    return np.sum(w * ndtr((ya_arr[:, None] - means) / tot_sds), axis=1)


def match_rmap_weight_by_elir_ess(
    h, J, n, grid, target_ess, unit_information, *, backend="auto"
):
    """Solve for rMAP weight w* in [0.01, 0.995] matching target ELIR prior ESS."""

    def diff(w):
        dens = rmap_prior_density(h, J, n, grid, w_map=w)
        return elir_ess(grid, dens, unit_information, backend=backend) - target_ess

    return _match_elir_weight(diff)


def match_mem_prior_exch_by_elir_ess(
    h,
    J,
    n,
    grid,
    target_ess,
    unit_information,
    *,
    prior_mean=None,
    center_mode="zero",
    backend="auto",
):
    """Solve for the MEM exchangeability probability matching target ELIR ESS."""

    def diff(prior_exch):
        density = mem_prior_density(
            h,
            J,
            n,
            grid,
            prior_exch=prior_exch,
            prior_mean=prior_mean,
            center_mode=center_mode,
            backend=backend,
        )
        return elir_ess(grid, density, unit_information, backend=backend) - target_ess

    lower, upper = 1e-6, 0.9999
    f_lower, f_upper = diff(lower), diff(upper)
    if f_lower >= 0.0:
        return lower
    if f_upper <= 0.0:
        return upper
    return float(brentq(diff, lower, upper, xtol=1e-9))


def match_trmap_weight_by_elir_ess(
    h, J, n, grid, target_ess, I_D, df=3.0, backend="auto"
):
    """Solve for the Student-t rMAP weight matching the target ELIR prior ESS."""
    grid_arr, map_dens, h_bar, v_U = _map_predictive_components(h, J, n, grid, 40, 8.0)
    vague_t = t.pdf(grid_arr, df=df, loc=h_bar, scale=math.sqrt(v_U))

    def diff(w):
        dens = w * map_dens + (1.0 - w) * vague_t
        return elir_ess(grid_arr, dens, I_D, backend=backend) - target_ess

    return _match_elir_weight(diff)


def _match_elir_weight(diff):
    if diff(0.01) >= 0.0:
        return 0.01
    if diff(0.995) <= 0.0:
        return 0.995
    return float(brentq(diff, 0.01, 0.995, xtol=1e-4))


# Endpoint data and scalar posterior analysis


@dataclass(frozen=True)
class DesignInformation:
    """Enrollment on the estimand's subject-count scale, set before outcomes."""

    sample_size: int
    provenance: str = "prospectively declared cohort size"

    def __post_init__(self):
        object.__setattr__(
            self, "sample_size", int(_n_scalar(self.sample_size, "sample_size"))
        )
        if not isinstance(self.provenance, str) or not self.provenance.strip():
            raise ValueError("design provenance must be nonempty")


def _vector(value, name):
    x = np.array(value, dtype=float, copy=True)
    if x.ndim != 1 or len(x) == 0 or np.any(~np.isfinite(x)):
        raise ValueError(f"{name} must be a nonempty finite vector")
    return x


def _n_vector(value, integer=True):
    n = _vector(value, "n")
    if np.any(n <= 0) or (integer and np.any(n != np.floor(n))):
        raise ValueError(
            "n must contain positive study denominators (integers for endpoint helpers)"
        )
    return n


def _n_scalar(value, name):
    value = _positive(value, name)
    if value != np.floor(value):
        raise ValueError(f"{name} must be an integer")
    return value


def _binomial(events, n):
    counts = np.asarray(events, dtype=float)
    if np.any(
        ~np.isfinite(counts)
        | (counts != np.floor(counts))
        | (counts < 0)
        | (counts > n)
    ):
        raise ValueError("events must be integers between zero and n")
    return counts


class _CoxLikelihood:
    """Two-arm partial log likelihood with Breslow handling of tied failures."""

    def __init__(self, time, event, treatment, *, backend="auto"):
        self.backend = backend
        time, event, z = (
            _vector(v, n)
            for v, n in ((time, "time"), (event, "event"), (treatment, "treatment"))
        )
        if (
            time.shape != event.shape
            or time.shape != z.shape
            or np.any(time < 0)
            or not np.isin(event, [0, 1]).all()
            or not np.isin(z, [0, 1]).all()
        ):
            raise ValueError(
                "Cox inputs must have equal lengths, nonnegative times and 0/1 indicators"
            )
        order = np.argsort(time, kind="stable")
        t, e, z = time[order], event[order], z[order]
        risk1 = np.cumsum(z[::-1])[::-1]
        risk0 = np.arange(len(t), 0, -1) - risk1
        failures = e == 1
        times, idx = np.unique(t[failures], return_inverse=True)
        starts = np.searchsorted(t, times)
        d1 = np.bincount(idx, weights=z[failures], minlength=len(times))
        d0 = np.bincount(idx, weights=1 - z[failures], minlength=len(times))
        # Event times with a single arm at risk contribute constants in theta.
        both = (risk0[starts] > 0) & (risk1[starts] > 0)
        self.log0 = np.ascontiguousarray(np.log(risk0[starts][both]), dtype=np.float64)
        self.log1 = np.ascontiguousarray(np.log(risk1[starts][both]), dtype=np.float64)
        self.d0 = np.ascontiguousarray(d0[both], dtype=np.float64)
        self.d1 = np.ascontiguousarray(d1[both], dtype=np.float64)

    def __call__(self, x):
        return cox_partial_loglik(
            x, self.log0, self.log1, self.d0, self.d1, backend=self.backend
        )

    def estimate(self):
        d = self.d0 + self.d1

        def score(theta):
            return np.sum(self.d1 - d * expit(theta + self.log1 - self.log0))

        if score(-40.0) <= 0 or score(40.0) >= 0:
            return None
        mean = brentq(score, -40.0, 40.0, xtol=1e-12)
        p = expit(mean + self.log1 - self.log0)
        return mean, float(np.sum(d * p * (1 - p)))


try:
    from sklearn.base import BaseEstimator as _Estimator
except ImportError:

    class _FallbackBaseEstimator:
        """Provide parameter introspection when scikit-learn is unavailable."""

        def get_params(self, deep=True):
            from inspect import signature

            params = {
                name: getattr(self, name) for name in signature(type(self)).parameters
            }
            if deep:
                for name, value in list(params.items()):
                    if hasattr(value, "get_params") and not isinstance(value, type):
                        params.update(
                            (f"{name}__{key}", item)
                            for key, item in value.get_params().items()
                        )
            return params

        def set_params(self, **params):
            valid = self.get_params()
            for name, value in params.items():
                root, sep, child = name.partition("__")
                if name not in valid:
                    raise ValueError(
                        f"invalid parameter {name!r} for {type(self).__name__}"
                    )
                if sep:
                    getattr(self, root).set_params(**{child: value})
                else:
                    setattr(self, root, value)
            return self

        def __repr__(self):
            args = ", ".join(
                f"{k}={v!r}" for k, v in self.get_params(deep=False).items()
            )
            return f"{type(self).__name__}({args})"

    _Estimator = _FallbackBaseEstimator


def _outcome_name(outcome):
    name = {"gaussian": "normal", "binary": "binomial", "survival": "cox"}.get(
        outcome, outcome
    )
    if name not in ("normal", "binomial", "cox", "custom"):
        raise ValueError("outcome must be normal, binomial, cox, or custom")
    return name


def _beta_shapes(shapes, name):
    a, b = shapes
    return _positive(a, f"{name} first shape"), _positive(b, f"{name} second shape")


def _probability(value, name):
    value = float(value)
    if not 0 <= value <= 1:
        raise ValueError(f"{name} must be in [0, 1]")
    return value


def _ess_target(value):
    value = float(value)
    if not np.isfinite(value) or value < 0:
        raise ValueError("target_ess must be finite and nonnegative")
    return value


@dataclass(frozen=True)
class HistoricalData:
    """Historical study estimates, precisions and enrollment denominators.

    Supply h, J and n on the analysis scale, means and known variance for
    normal outcomes, or events and n for binomial outcomes. n_design is
    planned current enrollment and can also be passed to fit.
    """

    h: np.ndarray | None = None
    J: np.ndarray | None = None
    n: np.ndarray | None = None
    n_design: int | DesignInformation | None = None
    means: np.ndarray | None = None
    variance: float | np.ndarray | None = None
    events: np.ndarray | None = None


@dataclass(frozen=True)
class CurrentData:
    """Current likelihood inputs on the outcome's analysis scale.

    Use y and J for a Gaussian working likelihood, mean, n and variance
    for a known-variance normal likelihood, events and n for binomial,
    or time, event and treatment for a two-arm Cox likelihood. likelihood
    (or log_likelihood) accepts a vectorized log-likelihood callable.
    location and width can help resolve a narrow custom likelihood.
    """

    y: float | None = None
    J: float | None = None
    mean: float | None = None
    n: int | None = None
    variance: float | None = None
    events: int | None = None
    time: np.ndarray | None = None
    event: np.ndarray | None = None
    treatment: np.ndarray | None = None
    likelihood: Callable | None = None
    log_likelihood: Callable | None = None
    location: float | None = None
    width: float | None = None


def _as_history(history, outcome, n_design):
    if isinstance(history, Mapping):
        history = HistoricalData(**history)
    elif not isinstance(history, HistoricalData):
        columns = np.asarray(history, dtype=float)
        if columns.ndim != 2:
            raise ValueError("history must be a two-dimensional array")
        if columns.shape[1] == 2 and outcome == "binomial":
            history = HistoricalData(events=columns[:, 0], n=columns[:, 1])
        elif columns.shape[1] == 3:
            history = HistoricalData(*columns.T)
        else:
            raise ValueError("history columns must be [h, J, n] or binary [events, n]")
    n = _n_vector(history.n, integer=outcome != "custom")
    variance = None
    if history.h is not None or history.J is not None:
        if history.means is not None or history.events is not None:
            raise ValueError("choose historical summaries or endpoint inputs")
        h, J = _vector(history.h, "h"), _vector(history.J, "J")
    elif outcome == "normal" and history.events is None:
        h = _vector(history.means, "means")
        v = np.asarray(history.variance, dtype=float)
        if v.ndim == 0:
            v = np.full_like(n, v)
        if v.shape != n.shape or np.any(~np.isfinite(v) | (v <= 0)):
            raise ValueError(
                "historical variance must be positive, scalar or one per study"
            )
        J = n / v
        if np.all(v == v[0]):
            variance = float(v[0])
    elif outcome == "binomial" and history.means is None and history.variance is None:
        counts = _vector(history.events, "events")
        if counts.shape != n.shape:
            raise ValueError("historical events and n must have aligned shapes")
        counts = _binomial(counts, n)
        h = np.log(counts + 0.5) - np.log(n - counts + 0.5)
        J = n * expit(h) * expit(-h)
    else:
        raise ValueError("supply historical h, J and n for this outcome")
    if h.shape != n.shape or J.shape != n.shape or np.any(~np.isfinite(J) | (J <= 0)):
        raise ValueError("h, J and n must be aligned with positive finite J")
    if outcome == "normal" and variance is None:
        implied = n / J
        if np.all(implied == implied[0]):
            variance = float(implied[0])
    declared = history.n_design if n_design is None else n_design
    if isinstance(declared, DesignInformation):
        declared = declared.sample_size
    if declared is not None:
        declared = int(_n_scalar(declared, "n_design"))
    return HistoricalData(h=h, J=J, n=n, n_design=declared, variance=variance)


def _as_current(current, outcome):
    if current is None or isinstance(current, CurrentData):
        return current
    if isinstance(current, Mapping):
        return CurrentData(**current)
    row = np.asarray(current, dtype=float)
    if row.shape != (2,):
        raise ValueError("current must contain [y, J] or binary [events, n]")
    if outcome == "binomial":
        return CurrentData(events=row[0], n=row[1])
    return CurrentData(y=row[0], J=row[1])


@dataclass(frozen=True)
class _Likelihood:
    evaluate: Callable
    location: float | None = None
    width: float | None = None
    information: float | None = None
    flat_tails: tuple[bool, bool] = (False, False)


def _current_likelihood(current, history, outcome, backend):
    supplied = {name for name, value in vars(current).items() if value is not None}
    if "likelihood" in supplied or "log_likelihood" in supplied:
        supplied_likelihoods = supplied & {"likelihood", "log_likelihood"}
        if len(supplied_likelihoods) != 1 or supplied - supplied_likelihoods - {
            "location",
            "width",
        }:
            raise ValueError(
                "supply one log likelihood and optional location and width"
            )
        function = getattr(current, supplied_likelihoods.pop())
        loc, width = current.location, current.width
        if not callable(function):
            raise ValueError("likelihood must be a vectorized log-likelihood callable")
        if loc is not None:
            loc = float(loc)
            if not np.isfinite(loc):
                raise ValueError("location must be finite")
            width = _positive(width, "width") if width is not None else None
        elif width is not None:
            raise ValueError("width requires a location")
        return _Likelihood(function, loc, width)
    if supplied <= {"y", "J", "n"} and {"y", "J"} <= supplied:
        mean, j = float(current.y), _positive(current.J, "current J")
    elif outcome == "normal" and {"mean", "n"} <= supplied <= {"mean", "n", "variance"}:
        mean = float(current.mean)
        variance = (
            current.variance if current.variance is not None else history.variance
        )
        if variance is None:
            raise ValueError("supply the known current variance")
        j = _n_scalar(current.n, "n") / _positive(variance, "current variance")
    elif outcome == "binomial" and supplied == {"events", "n"}:
        n = _n_scalar(current.n, "n")
        x = float(_binomial(current.events, n))
        mode = np.log(x + 0.5) - np.log(n - x + 0.5)
        return _Likelihood(
            lambda theta: (
                -x * np.logaddexp(0, -theta) - (n - x) * np.logaddexp(0, theta)
            ),
            mode,
            1 / np.sqrt(n * expit(mode) * expit(-mode)),
            flat_tails=(x == 0, x == n),
        )
    elif outcome == "cox" and supplied == {"time", "event", "treatment"}:
        likelihood = _CoxLikelihood(
            current.time, current.event, current.treatment, backend=backend
        )
        estimate = likelihood.estimate()
        loc, width = (
            (None, None) if estimate is None else (estimate[0], estimate[1] ** -0.5)
        )
        tails = (not likelihood.d1.any(), not likelihood.d0.any())
        return _Likelihood(likelihood, loc, width, flat_tails=tails)
    else:
        raise ValueError(f"current inputs do not specify a {outcome} likelihood")
    if not np.isfinite(mean):
        raise ValueError("current estimate must be finite")
    return _Likelihood(lambda theta: -0.5 * j * (theta - mean) ** 2, mean, j**-0.5, j)


def cox_history_summary(time, event, treatment, *, backend="auto"):
    """Return the log HR, observed Breslow information, and enrolled count."""
    likelihood = _CoxLikelihood(
        time, event, treatment, backend=resolve_backend(backend)
    )
    estimates = likelihood.estimate()
    if estimates is None:
        raise ValueError(
            "historical Cox fit requires a finite estimate and positive information"
        )
    return *estimates, len(time)


def _grid_vector(grid):
    grid = np.asarray(grid, dtype=float)
    if (
        grid.ndim != 1
        or grid.size < 2
        or np.any(~np.isfinite(grid))
        or np.any(np.diff(grid) <= 0)
    ):
        raise ValueError("grid must be a finite strictly increasing vector")
    return grid


def _normalized(grid, density):
    area = trapezoid(density, grid)
    if not np.isfinite(area) or area <= 0:
        raise NumericalError("grid integral must be positive and finite")
    return density / area


@dataclass(frozen=True)
class _TabulatedPrior:
    x: np.ndarray
    density: np.ndarray
    outside: Callable | None = None

    def evaluate(self, x):
        values = np.interp(x, self.x, self.density, left=0.0, right=0.0)
        if self.outside is not None:
            mask = (x < self.x[0]) | (x > self.x[-1])
            values[mask] = self.outside(x[mask])
        zeros = np.zeros_like(x)
        return np.stack((values, zeros, zeros))


class Posterior:
    """Scalar posterior with equal-tail intervals and inverse-CDF draws."""

    def __init__(
        self, computation, origin=0.0, scale=1.0, outcome="normal", diagnostics=None
    ):
        self._fit = computation
        self._origin = origin
        self._scale = scale
        self._outcome = outcome
        self.numerical_checks = {} if diagnostics is None else dict(diagnostics)

    @property
    def mean(self):
        """Posterior mean on the analysis scale."""
        return float(self._origin + self._scale * self._fit.mean)

    @property
    def sd(self):
        """Posterior standard deviation on the analysis scale."""
        return float(self._scale * self._fit.sd)

    def _transform(self, value):
        if self._outcome == "binomial":
            return expit(value)
        if self._outcome == "cox":
            with np.errstate(over="ignore"):
                return np.exp(value)
        return value

    def quantile(self, probability, *, transform=False):
        """Return posterior quantiles on the analysis or natural scale."""
        value = self._origin + self._scale * self._fit.quantile(probability)
        value = self._transform(value) if transform else value
        return float(value) if np.ndim(value) == 0 else value

    def sample(self, size, random_state=None, *, transform=False):
        """Draw posterior samples using an integer seed or NumPy generator."""
        size = int(_n_scalar(size, "size"))
        return self.quantile(
            np.random.default_rng(random_state).random(size), transform=transform
        )

    def posterior_prob(self, threshold, *, direction="greater", transform=False):
        """Return posterior mass above or below a threshold."""
        threshold = float(threshold)
        if np.isnan(threshold):
            raise ValueError("threshold must be a real number")
        if transform and self._outcome == "binomial":
            threshold = (
                -np.inf
                if threshold <= 0
                else (
                    np.inf
                    if threshold >= 1
                    else math.log(threshold) - math.log1p(-threshold)
                )
            )
        elif transform and self._outcome == "cox":
            threshold = -np.inf if threshold <= 0 else math.log(threshold)
        probability = self._fit.cdf((threshold - self._origin) / self._scale)
        return _directed_probability(1 - probability, direction)

    def summary(self, level=0.95, threshold=None, *, transform=False):
        """Report equal-tail summaries and the probability above a threshold.

        Mean and SD are reported on the analysis scale. On the natural scale
        for binomial and Cox outcomes, the summary reports quantiles.
        """
        if not 0 < level < 1:
            raise ValueError("interval level must be in (0, 1)")
        a = (1 - level) / 2
        low, median, high = self.quantile([a, 0.5, 1 - a], transform=transform)
        scale = {
            "normal": "mean",
            "binomial": "log odds",
            "cox": "log hazard ratio",
            "custom": "input analysis scale",
        }[self._outcome]
        transformed = transform and self._outcome in ("binomial", "cox")
        if transformed:
            scale = "probability" if self._outcome == "binomial" else "hazard ratio"
        if threshold is None:
            threshold = self._transform(0.0) if transformed else 0.0
        result = {
            "scale": scale,
            "median": float(median),
            "lower": float(low),
            "upper": float(high),
            "probability_above": self.posterior_prob(threshold, transform=transform),
        }
        if not transformed:
            result.update(mean=self.mean, sd=self.sd)
        return result

    def two_arm_superiority(
        self, treatment_mean, treatment_precision, *, direction="greater"
    ):
        """Compare an independent Gaussian treatment posterior with this posterior."""
        mean = float(treatment_mean)
        if not np.isfinite(mean):
            raise ValueError("treatment_mean must be finite")
        precision = _positive(treatment_precision, "treatment_precision")
        prob = self._fit._moment(
            lambda x: ndtr(np.sqrt(precision) * (mean - self._origin - self._scale * x))
        )
        return _directed_probability(prob, direction)


def _directed_probability(probability, direction):
    probability = float(np.clip(probability, 0, 1))
    if direction == "greater":
        return probability
    if direction == "less":
        return 1 - probability
    raise ValueError("direction must be greater or less")


def posterior_from_prior_grid(
    grid, prior_density, log_likelihood, *, outcome="normal", backend="auto"
):
    """Update a tabulated density with a vectorized log likelihood on its support."""
    resolve_backend(backend)
    grid = _grid_vector(grid)
    density = np.asarray(prior_density, dtype=float)
    if density.shape != grid.shape or np.any(~np.isfinite(density) | (density < 0)):
        raise ValueError(
            "prior density must be finite, nonnegative, and aligned with grid"
        )
    prior = _TabulatedPrior(grid, density)
    fit = IntegratedPosterior(prior, log_likelihood, (None, None), 0)
    return Posterior(fit, outcome=_outcome_name(outcome))


def gaussian_posterior_from_prior(grid, prior_density, y, J_cur, *, backend="auto"):
    """Update a tabulated density with a Gaussian likelihood of precision J_cur."""
    precision = _positive(J_cur, "J_cur")
    return posterior_from_prior_grid(
        grid, prior_density, lambda x: -0.5 * precision * (x - y) ** 2, backend=backend
    )


def two_arm_superiority_prob(
    grid, prior_density, y_c, J_c, y_a, J_a, *, direction="greater", backend="auto"
):
    """Return a scalar two-arm Gaussian superiority probability."""
    prob = two_arm_superiority_batch(
        grid, prior_density, [y_c], J_c, [y_a], J_a, backend
    )[0]
    return _directed_probability(prob, direction)


def evaluate_prior_density(prior, x, *, backend="auto"):
    """Evaluate the total density of a standardized PriorGrid at x."""
    resolve_backend(backend)
    return prior.evaluate(x)[0]


def nip_prior_density(grid, *, outcome="normal", backend="auto"):
    """Return the flat analysis-scale or binomial Jeffreys prior density."""
    resolve_backend(backend)
    grid = np.asarray(grid, dtype=float)
    if _outcome_name(outcome) == "binomial":
        return np.exp(-0.5 * (np.logaddexp(0, grid) + np.logaddexp(0, -grid))) / np.pi
    return np.ones_like(grid)


def calibrate_rmap_weight(
    h,
    J,
    n,
    grid,
    target_ess,
    unit_information,
    *,
    vague_df=None,
    tau_scale=None,
    backend="auto",
):
    """Match ELIR ESS by varying the MAP weight over [0.005, 0.995]."""
    backend = resolve_backend(backend)
    target_ess = _ess_target(target_ess)
    if vague_df is None:
        _, predictive, center, variance = _map_predictive_components(
            h, J, n, grid, 48, 6.0, tau_scale
        )
        vague = _norm_pdf(grid, center, variance)
    else:
        _, predictive, center, variance = _map_predictive_components(
            h, J, n, grid, 40, 8.0, tau_scale
        )
        vague = t.pdf(
            grid,
            df=_positive(vague_df, "vague_df"),
            loc=center,
            scale=np.sqrt(variance),
        )

    def deviation(weight):
        density = weight * predictive + (1 - weight) * vague
        return elir_ess(grid, density, unit_information, backend) - target_ess

    return _calibrate(deviation, 0.005, 0.995)


def calibrate_mem_exchangeability(
    h,
    J,
    n,
    grid,
    target_ess,
    unit_information,
    *,
    prior_mean=None,
    center_mode="zero",
    backend="auto",
):
    """Match ELIR ESS by varying MEM exchangeability over [1e-6, 0.9999]."""
    backend = resolve_backend(backend)
    target_ess = _ess_target(target_ess)

    def deviation(probability):
        density = mem_prior_density(
            h,
            J,
            n,
            grid,
            prior_exch=probability,
            prior_mean=prior_mean,
            center_mode=center_mode,
            backend=backend,
        )
        return elir_ess(grid, density, unit_information, backend) - target_ess

    return _calibrate(deviation, 1e-6, 0.9999)


def _calibrate(deviation, low, high):
    a, b = deviation(low), deviation(high)
    if a * b < 0:
        return float(brentq(deviation, low, high, xtol=1e-9))
    if a > 0 and b > 0:
        # ELIR of a density mixture can have an interior minimum. Bracket
        # the first match when the endpoints both exceed the target.
        result = minimize_scalar(deviation, bounds=(low, high), method="bounded")
        if result.fun < 0:
            return float(brentq(deviation, low, result.x, xtol=1e-9))
        if result.fun < min(a, b):
            return float(result.x)
    return low if abs(a) <= abs(b) else high


ruip_prior_on_grid = prior_density_on_grid
horseshoe_pb_prior_density = hs_pb_prior_density
mem_exact_two_arm_batch = mem_two_arm_superiority_batch


# Scikit-learn entry points


@dataclass(frozen=True)
class _Design:
    history: HistoricalData
    outcome: str
    backend: str
    unit: float
    current_unit: float

    @property
    def center(self):
        return float(np.average(self.history.h, weights=self.history.J))

    @property
    def scale(self):
        return self.unit**-0.5

    def ess_grid(self, *, ruip=False):
        radius = 15.0 * self.scale
        narrow = np.sum(self.history.J) ** -0.5
        if ruip:
            narrow = min(narrow, (self.history.n_design * self.unit) ** -0.5)
            step = max(radius / 15_000, min(narrow / 8, self.scale / 150))
            count = int(np.clip(np.ceil(2 * radius / step) + 1, 4001, 30001))
        else:
            step = max(radius / 6000, min(narrow / 5, self.scale / 120))
            count = int(np.clip(np.ceil(2 * radius / step) + 1, 3001, 12001))
        return np.linspace(self.center - radius, self.center + radius, count)


def _with_design(history, current):
    if history.n_design is not None:
        return history
    if current is not None and current.n is not None:
        enrollment = current.n
    elif current is not None and current.treatment is not None:
        enrollment = len(current.treatment)
    else:
        enrollment = math.ceil(np.median(history.n))
    return replace(history, n_design=int(_n_scalar(enrollment, "n_design")))


def _posterior_nodes(design, grid, likelihood, tail_width):
    h, J = design.history.h, design.history.J
    extra = [grid]
    for center, sd in zip(h, J**-0.5, strict=True):
        extra.append(center + sd * np.linspace(-10, 10, 161))
    if likelihood.location is not None:
        width = likelihood.width if likelihood.width is not None else design.scale
        extra.append(likelihood.location + width * np.linspace(-14, 14, 1401))
    radius = 15 * design.scale
    if tail_width > radius:
        wing = np.geomspace(radius, tail_width, 321)
        extra.extend((design.center - wing, design.center + wing))
    return np.unique(np.concatenate(extra))


class BaseBorrowingPrior(_Estimator):
    """Common fit and posterior analysis interface for borrowing priors.

    fit accepts historical summaries and an optional current likelihood.
    n_design defaults to current enrollment when supplied, or the ceiling of
    the median historical enrollment. unit_information overrides the
    historical median as the design reference for ELIR ESS.
    """

    def __init__(self, outcome="normal", backend="auto"):
        self.outcome = outcome
        self.backend = backend

    def fit(self, history, current=None, *, n_design=None, unit_information=None):
        """Fit a prior and, when current is supplied, update it with that likelihood."""
        outcome, backend = _outcome_name(self.outcome), resolve_backend(self.backend)
        current = _as_current(current, outcome)
        history = _with_design(_as_history(history, outcome, n_design), current)
        unit = weighted_median_unit_information(history.J, history.n)
        current_unit = (
            unit
            if unit_information is None
            else _positive(unit_information, "unit_information")
        )
        design = _Design(history, outcome, backend, unit, current_unit)
        likelihood = (
            None
            if current is None
            else _current_likelihood(current, history, outcome, backend)
        )
        fitted = self._fit_prior(design, likelihood)
        fitted.update(
            history_=history,
            n_sources_=len(history.h),
            n_design_=history.n_design,
            backend_=backend,
        )
        if likelihood is not None:
            posterior = fitted["posterior_"]
            low, median, high = posterior.quantile([0.025, 0.5, 0.975])
            fitted.update(
                current_=current,
                mean_=posterior.mean,
                sd_=posterior.sd,
                median_=float(median),
                ci_=(float(low), float(high)),
                diagnostics_=posterior.numerical_checks.copy(),
            )
        # A prior-only refit clears stale posterior results after the new fit succeeds.
        for name in (
            "current_",
            "posterior_",
            "mean_",
            "sd_",
            "median_",
            "ci_",
            "diagnostics_",
            "global_conflict_prob_",
            "local_conflict_probs_",
        ):
            self.__dict__.pop(name, None)
        self.__dict__.update(fitted)
        return self

    def _fit_prior(self, design, likelihood):
        grid = design.ess_grid()
        params, attributes = self._density_parameters(design, grid)
        density = self._density(design, grid, **params)
        attributes.update(
            prior_grid_=grid,
            prior_density_=density,
            prior_ess_=self._prior_ess(design, grid, density),
        )
        if likelihood is not None:
            prior, degrees = self._posterior_prior(design, grid, likelihood, params)
            fit = IntegratedPosterior(
                prior,
                likelihood.evaluate,
                (None, None),
                0,
                tail_degrees=degrees,
                flat_tails=likelihood.flat_tails,
            )
            attributes["posterior_"] = Posterior(
                fit,
                outcome=design.outcome,
                diagnostics={
                    "backend": design.backend,
                    "log_normalizing_integral": fit.log_normalizing_integral,
                },
            )
        return attributes

    def _prior_ess(self, design, grid, density):
        return elir_ess(grid, density, design.current_unit, design.backend)

    def _density_parameters(self, design, grid):
        return {}, {}

    def _posterior_prior(self, design, grid, likelihood, params):
        nodes = _posterior_nodes(design, grid, likelihood, self._tail_width(design))
        return _TabulatedPrior(nodes, self._density(design, nodes, **params)), np.inf

    def _tail_width(self, design):
        return 15 * design.scale + abs(design.center)

    def _posterior(self):
        if not hasattr(self, "posterior_"):
            raise RuntimeError("call fit with current data before posterior analysis")
        return self.posterior_

    def summary(self, transform=False):
        """Return prior ESS and, after a current update, posterior summaries."""
        if not hasattr(self, "prior_ess_"):
            raise RuntimeError("call fit before requesting a summary")
        result = {
            "prior_ess": self.prior_ess_,
            "n_design": self.n_design_,
            "n_sources": self.n_sources_,
        }
        if hasattr(self, "posterior_"):
            result.update(self.posterior_.summary(transform=transform))
        return result

    def predict(self, X=None, *, transform=False) -> float:
        """Return the posterior mean, or the natural-scale median if transformed."""
        posterior = self._posterior()
        if transform and posterior._outcome in ("binomial", "cox"):
            return posterior.quantile(0.5, transform=True)
        return posterior.mean

    def quantile(self, q, *, transform=False):
        """Return posterior quantiles at probabilities in [0, 1]."""
        return self._posterior().quantile(q, transform=transform)

    def sample(self, size, *, random_state=None, transform=False):
        """Draw from the fitted posterior."""
        return self._posterior().sample(
            size, random_state=random_state, transform=transform
        )

    def posterior_prob(
        self, threshold, *, direction="greater", transform=False
    ) -> float:
        """Return posterior probability above or below a threshold."""
        return self._posterior().posterior_prob(
            threshold, direction=direction, transform=transform
        )

    def two_arm_superiority(
        self, treatment_mean, treatment_precision, *, direction="greater"
    ) -> float:
        """Return superiority probability for an independent Gaussian treatment arm."""
        return self._posterior().two_arm_superiority(
            treatment_mean, treatment_precision, direction=direction
        )


def _fit_integrated_posterior(
    make_prior, likelihood, center, scale, nu, outcome, backend, tolerance=5e-4
):
    """Refine through level four and raise if the final checks exceed tolerance."""
    hint = (None, None)
    if likelihood.location is not None:
        width = likelihood.width if likelihood.width is not None else scale
        hint = (likelihood.location - center) / scale, width / scale

    def standard_likelihood(x):
        return likelihood.evaluate(center + scale * x)

    last = None
    for level in range(5):
        prior = make_prior(level)
        if prior.coefficients[0] > 0:
            degrees = prior.tail_power - 1
        else:
            degrees = np.inf
        fit = IntegratedPosterior(
            prior,
            standard_likelihood,
            hint,
            level,
            tail_degrees=degrees,
            flat_tails=likelihood.flat_tails,
        )
        if (
            degrees <= 1
            and any(likelihood.flat_tails)
            and prior.transport_coefficient > 0
        ):
            left, right = likelihood.flat_tails
            fit.transport_mean = (
                np.nan if left and right else (np.inf if left else -np.inf)
            )
        if last is not None:
            qs = [0.025, 0.5, 0.975]
            quantiles = fit.quantile(qs)
            changes = list(np.abs(quantiles - last.quantile(qs)))
            interval_width = max(quantiles[-1] - quantiles[0], 1e-6)
            moment_degrees = degrees if any(likelihood.flat_tails) else np.inf
            moment_deltas = {}
            for name, order in (("mean", 1), ("sd", 2)):
                if moment_degrees > order:
                    current, previous = getattr(fit, name), getattr(last, name)
                    if not np.isfinite([current, previous]).all():
                        raise NumericalError(f"posterior {name} should be finite")
                    delta = abs(current - previous)
                    changes.append(delta)
                    moment_deltas[f"{name}_delta_in_95pct_interval"] = float(
                        delta / interval_width
                    )
            deviation = max(changes) / interval_width
            resolution = max(changes) / fit.sd if moment_degrees > 2 else deviation
            checks = {
                "refinement_level": level,
                "max_summary_delta_in_95pct_interval": float(deviation),
                **moment_deltas,
                "max_local_slab_probability_delta": float(
                    np.max(np.abs(fit.slab_probability - last.slab_probability))
                ),
                "global_conflict_probability_delta": abs(
                    fit.global_conflict_probability - last.global_conflict_probability
                ),
                "log_integral_delta": abs(
                    fit.log_normalizing_integral - last.log_normalizing_integral
                ),
                "shared_discrepancy_delta_in_transport_scale": (
                    abs(fit.transport_mean - last.transport_mean)
                    if np.isfinite(fit.transport_mean)
                    and np.isfinite(last.transport_mean)
                    else 0.0
                ),
            }
            transport_delta = checks["shared_discrepancy_delta_in_transport_scale"]
            if nu <= 2:
                transport_delta /= max(interval_width, 1.0)
            if (
                max(
                    deviation,
                    resolution,
                    checks["max_local_slab_probability_delta"],
                    checks["global_conflict_probability_delta"],
                    checks["log_integral_delta"],
                    transport_delta,
                )
                <= tolerance
            ):
                checks.update(
                    backend=backend,
                    tolerance=tolerance,
                    log_normalizing_integral=fit.log_normalizing_integral,
                )
                return Posterior(fit, center, scale, outcome, checks)
        last = fit
    raise NumericalError(
        f"posterior integration did not converge by level 4 "
        f"at tolerance {tolerance}: {checks}"
    )


class RUIP(BaseBorrowingPrior):
    """Robust unit information prior with local and global spike-and-slab layers.

    local_prior specifies the Beta shapes for the shared local slab probability.
    global_layer=False fixes the shared discrepancy at zero. The slab scale is
    kappa times the reference standard error. k1_disable_local fixes the local
    discrepancy at zero when there is one historical source.

    ess_bound_ uses the Fisher information of the transport kernel.
    ess_bound_uniform_ uses the explicit upper bound in the supplement.
    The local-only fit uses the sum of historical precisions for both bounds.
    """

    def __init__(
        self,
        outcome="normal",
        pi0=0.5,
        nu=3.0,
        kappa=5.0,
        local_prior=(1.0, 1.0),
        global_layer=True,
        backend="auto",
        k1_disable_local=False,
    ):
        super().__init__(outcome, backend)
        self.pi0 = pi0
        self.nu = nu
        self.kappa = kappa
        self.local_prior = local_prior
        self.global_layer = global_layer
        self.k1_disable_local = k1_disable_local

    def _fit_prior(self, design, likelihood):
        history = design.history
        center, scale = float(np.median(history.h)), design.scale
        h, sd = (history.h - center) / scale, history.J**-0.5 / scale
        ref = history.n_design**-0.5
        a, b = _beta_shapes(self.local_prior, "local_prior")
        pi0, nu, kappa = (
            _global_probability(self.pi0),
            _degrees_of_freedom(self.nu),
            _positive(self.kappa, "kappa"),
        )
        if not isinstance(self.global_layer, (bool, np.bool_)) or not isinstance(
            self.k1_disable_local, (bool, np.bool_)
        ):
            raise ValueError("global_layer and k1_disable_local must be boolean")

        @lru_cache(maxsize=3)
        def make_prior(level):
            return prior_grid(
                h,
                sd,
                ref,
                level,
                design.backend,
                pi0=pi0,
                nu=nu,
                kappa=kappa,
                p_alpha=a,
                p_beta=b,
                global_layer=self.global_layer,
                k1_disable_local=self.k1_disable_local,
            )

        grid = design.ess_grid(ruip=True)
        values = make_prior(1).evaluate((grid - center) / scale)[0] / scale
        ess = elir_ess(grid, values, design.current_unit, design.backend)
        reference_ess = history.n_design * design.unit / design.current_unit
        if self.global_layer:
            # Fisher information of the convolved transport kernel bounds the
            # marginal prior information. Convexity gives the explicit bound.
            relative_scale = max(1.0, kappa)
            radius = 60 * relative_scale
            step = radius / 6000
            kernel_grid = np.linspace(-radius, radius, 12001)
            if step > 0.01:
                kernel_grid = np.linspace(
                    -radius, radius, min(240001, int(2 * radius / 0.01) + 1)
                )
            kernel = transport_kernel_density(
                kernel_grid, 1.0, kappa, nu=nu, pi0=pi0, backend=design.backend
            )
            # ELIR normalizes density on the grid. Restore the kernel mass
            # when approximating its whole-line Fisher information.
            bound = reference_ess * elir_ess(kernel_grid, kernel, 1.0, design.backend)
            bound *= trapezoid(kernel, kernel_grid)
            uniform = sharp_elir_bound(
                design.unit,
                design.current_unit,
                history.n_design,
                pi0=pi0,
                nu=nu,
                kappa=kappa,
            )
        else:
            bound = uniform = float(np.sum(history.J)) / design.current_unit
        attributes = {
            "prior_grid_": grid,
            "prior_density_": _normalized(grid, values),
            "prior_ess_": ess,
            "unit_information_": design.unit,
            "slab_scale_": kappa * ref * scale if self.global_layer else 0.0,
            "design_variance_": (ref * scale) ** 2 if self.global_layer else 0.0,
            "ess_bound_": bound,
            "ess_bound_uniform_": uniform,
        }
        if likelihood is not None:
            posterior = _fit_integrated_posterior(
                make_prior,
                likelihood,
                center,
                scale,
                nu,
                design.outcome,
                design.backend,
            )
            posterior.numerical_checks["mean_shared_discrepancy"] = float(
                scale * posterior._fit.transport_mean
            )
            attributes.update(
                posterior_=posterior,
                global_conflict_prob_=posterior._fit.global_conflict_probability,
                local_conflict_probs_=posterior._fit.slab_probability.copy(),
            )
        return attributes


class NonInformativePrior(BaseBorrowingPrior):
    """Current-only flat prior, or Jeffreys Beta(1/2, 1/2) for binomial outcomes."""

    def _density(self, design, grid):
        return nip_prior_density(grid, outcome=design.outcome, backend=design.backend)

    def _prior_ess(self, design, grid, density):
        return 0.125 / design.current_unit if design.outcome == "binomial" else 0.0

    def _posterior_prior(self, design, grid, likelihood, params):
        if design.outcome != "binomial" and any(likelihood.flat_tails):
            raise NumericalError(
                "the flat prior with this likelihood has no proper posterior"
            )
        nodes = _posterior_nodes(design, grid, likelihood, self._tail_width(design))

        def evaluate(x):
            return self._density(design, x)

        return _TabulatedPrior(nodes, evaluate(nodes), evaluate), np.inf


class RMAPPrior(BaseBorrowingPrior):
    """Robust MAP with Gaussian or Student-t vague component and optional ESS matching.

    Pass a fixed weight for agreement-calibrated analyses, or target_ess to
    recalibrate for the supplied history. tau_scale sets the half-normal
    heterogeneity scale and defaults to half the pooled unit SD.
    """

    def __init__(
        self,
        outcome="normal",
        weight=0.8,
        target_ess=None,
        vague_df=None,
        tau_scale=None,
        backend="auto",
    ):
        super().__init__(outcome, backend)
        self.weight = weight
        self.target_ess = target_ess
        self.vague_df = vague_df
        self.tau_scale = tau_scale

    def _density_parameters(self, design, grid):
        weight = _probability(self.weight, "weight")
        if self.vague_df is not None:
            _positive(self.vague_df, "vague_df")
        if self.target_ess is not None:
            h = design.history
            weight = calibrate_rmap_weight(
                h.h,
                h.J,
                h.n,
                grid,
                self.target_ess,
                design.current_unit,
                vague_df=self.vague_df,
                tau_scale=self.tau_scale,
                backend=design.backend,
            )
        return {"w_map": weight}, {"calibrated_weight_": weight}

    def _density(self, design, grid, *, w_map):
        h = design.history
        if self.vague_df is None:
            return rmap_prior_density(
                h.h,
                h.J,
                h.n,
                grid,
                w_map=w_map,
                tau_scale=self.tau_scale,
                backend=design.backend,
            )
        return student_t_rmap_prior_density(
            h.h,
            h.J,
            h.n,
            grid,
            w_map=w_map,
            df=self.vague_df,
            tau_scale=self.tau_scale,
            backend=design.backend,
        )

    def _tail_width(self, design):
        history = design.history
        pooled_sd = np.sqrt(history.n.sum() / history.J.sum())
        tau_scale = pooled_sd / 2 if self.tau_scale is None else float(self.tau_scale)
        return max(15 * pooled_sd, 70 * tau_scale) + np.ptp(history.h)

    def _posterior_prior(self, design, grid, likelihood, params):
        prior, degrees = super()._posterior_prior(design, grid, likelihood, params)
        weight = params["w_map"]
        if self.vague_df is None or weight == 1:
            return prior, degrees
        history = design.history
        scale = np.sqrt(history.n.sum() / history.J.sum())

        def outside(x):
            return (1 - weight) * t.pdf(
                x, self.vague_df, loc=design.center, scale=scale
            )

        return replace(prior, outside=outside), float(self.vague_df)


class StudentTRMAPPrior(RMAPPrior):
    """Robust MAP with a Student-t vague component, with three degrees by default."""

    def __init__(
        self,
        outcome="normal",
        weight=0.8,
        target_ess=None,
        vague_df=3.0,
        tau_scale=None,
        backend="auto",
    ):
        super().__init__(outcome, weight, target_ess, vague_df, tau_scale, backend)


class CommensuratePrior(BaseBorrowingPrior):
    """Pooled commensurate prior with a precision spike and uniform slab."""

    def __init__(
        self,
        outcome="normal",
        spike_prob=0.01,
        spike_precision=200.0,
        slab_low=0.005,
        slab_high=2.0,
        backend="auto",
    ):
        super().__init__(outcome, backend)
        self.spike_prob = spike_prob
        self.spike_precision = spike_precision
        self.slab_low = slab_low
        self.slab_high = slab_high

    def _density(self, design, grid):
        h = design.history
        return commensurate_prior_density(
            h.h,
            h.J,
            h.n,
            grid,
            p_spike=self.spike_prob,
            spike_precision=self.spike_precision,
            slab_low=self.slab_low,
            slab_high=self.slab_high,
            backend=design.backend,
        )

    def _tail_width(self, design):
        h = design.history
        precision = min(float(self.spike_precision), float(self.slab_low))
        return 12 * np.sqrt((1 + h.n.sum() / precision) / h.J.sum())


class NormalizedPowerPrior(BaseBorrowingPrior):
    """Normalized power prior with independent Beta-distributed source powers."""

    def __init__(self, outcome="normal", alpha_prior=(1.0, 1.0), backend="auto"):
        super().__init__(outcome, backend)
        self.alpha_prior = alpha_prior

    def _density(self, design, grid):
        h = design.history
        return power_prior_density(
            h.h, h.J, h.n, grid, alpha_prior=self.alpha_prior, backend=design.backend
        )

    def _tail_width(self, design):
        h = design.history
        return 12 * np.sqrt(10 * h.n.sum() / h.J.sum()) + abs(design.center)


class MEMPrior(BaseBorrowingPrior):
    """Multisource exchangeability model with fixed or ESS-matched probabilities."""

    def __init__(
        self,
        outcome="normal",
        prior_exchangeability=0.5,
        target_ess=None,
        backend="auto",
    ):
        super().__init__(outcome, backend)
        self.prior_exchangeability = prior_exchangeability
        self.target_ess = target_ess

    def _density_parameters(self, design, grid):
        h = design.history
        value = _global_probability(self.prior_exchangeability)
        if self.target_ess is not None:
            value = calibrate_mem_exchangeability(
                h.h,
                h.J,
                h.n,
                grid,
                self.target_ess,
                design.current_unit,
                backend=design.backend,
            )
        return {"prior_exch": value}, {"calibrated_exchangeability_": value}

    def _density(self, design, grid, *, prior_exch):
        h = design.history
        return mem_prior_density(
            h.h, h.J, h.n, grid, prior_exch=prior_exch, backend=design.backend
        )

    def _tail_width(self, design):
        return 12 * np.sqrt(10) * design.scale + abs(design.center)


class HorseshoePBPrior(BaseBorrowingPrior):
    """Horseshoe potential-bias prior with global half-Cauchy scale s_star."""

    def _density(self, design, grid):
        h = design.history
        return horseshoe_pb_prior_density(h.h, h.J, h.n, grid, backend=design.backend)

    def _tail_width(self, design):
        global_scale = _half_cauchy_gl(_HS_GLOBAL_GL_ORDER)[0][-1]
        local_scale = _half_cauchy_gl(_HS_LOCAL_GL_ORDER)[0][-1]
        return 12 * global_scale * local_scale * design.scale


class UIPPrior(BaseBorrowingPrior):
    """Capped Dirichlet unit information prior of Jin and Yin."""

    def __init__(
        self, outcome="normal", n_dirichlet=512, random_state=20261209, backend="auto"
    ):
        super().__init__(outcome, backend)
        self.n_dirichlet = n_dirichlet
        self.random_state = random_state

    def _density(self, design, grid):
        h = design.history
        return uip_prior_density(
            h.h,
            h.J,
            h.n,
            h.n_design,
            grid,
            n_draws=self.n_dirichlet,
            seed=deepcopy(self.random_state),
            backend=design.backend,
        )

    def _tail_width(self, design):
        h = design.history
        cap = min(h.n_design, h.n.sum())
        smallest_information = cap * np.min(h.J / h.n)
        smallest_fraction = (1 + np.polynomial.legendre.leggauss(16)[0][0]) / 2
        return 12 / np.sqrt(smallest_information * smallest_fraction) + np.ptp(h.h)


NIP = NonInformativePrior
RMAP = RMAPPrior
TRMAP = StudentTRMAPPrior
CP = CommensuratePrior
PP = NormalizedPowerPrior
MEM = MEMPrior
HSPB = HorseshoePBPrior
UIP = UIPPrior
