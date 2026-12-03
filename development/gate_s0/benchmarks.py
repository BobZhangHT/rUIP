"""Private S0 benchmark adapters. See comparator_manifest.json for scope.

Dataset attributes: endpoint, h, info, n_hist, n_current, current, history.
Gaussian data additionally provide y and j_actual. A mapping is also accepted.
No comparator reads the simulation truth or another method's output.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from functools import cache, lru_cache

import numpy as np
from scipy.integrate import cumulative_trapezoid, quad, trapezoid
from scipy.optimize import brentq
from scipy.special import (
    betaln,
    digamma,
    erfinv,
    expit,
    gammainc,
    gammaln,
    logit,
    logsumexp,
    polygamma,
    roots_hermitenorm,
    roots_legendre,
    stdtr,
)
from scipy.stats import beta, norm

CANONICAL = ("NIP", "PP", "rMAP", "CP", "UIP")
MATCHED_RMAP = "rMAP + resolution"
PB_BINARY = "PBM-SS (binomial)"
PB_SUMMARY = "PBM-SS (summary)"
SUPPLEMENTARY_GAUSSIAN = ("MEM", "HorseshoePB")
_T7_CONSTANT = np.exp(gammaln(4) - gammaln(3.5)) / np.sqrt(7 * np.pi)


class ImproperReferenceError(ValueError):
    """The current-only flat reference leaves an improper posterior."""


class BenchmarkNumericalError(RuntimeError):
    """Deterministic integration did not meet its convergence criterion."""


def roster(endpoint):
    endpoint = _endpoint(endpoint)
    if endpoint == "normal":
        return (*CANONICAL, *SUPPLEMENTARY_GAUSSIAN, PB_SUMMARY, MATCHED_RMAP)
    return (
        *CANONICAL,
        PB_BINARY if endpoint == "binomial" else PB_SUMMARY,
        MATCHED_RMAP,
    )


def _value(data, name):
    return data[name] if isinstance(data, Mapping) else getattr(data, name)


def _endpoint(name):
    outcome = {"continuous": "normal", "binary": "binomial", "survival": "cox"}.get(
        name, name
    )
    if outcome not in ("normal", "binomial", "cox"):
        raise ValueError(f"unknown endpoint {name}")
    return outcome


@cache
def _unit_nodes(order):
    x, w = roots_legendre(order)
    return (x + 1) / 2, w / 2


@cache
def _normal_nodes(order):
    x, w = roots_hermitenorm(order)
    return x, w / np.sqrt(2 * np.pi)


@cache
def _rmap_rule():
    return _unit_nodes(256)


def _rmap_components(h, information, subjects):
    """Frozen rMAP law with variance-grid normalization against historical data."""
    posterior_nodes, base_mass = _rmap_rule()
    reference_variance = subjects.sum() / information.sum()
    tau = np.sqrt(reference_variance / 2) * erfinv(posterior_nodes)
    v = 1 / information + tau[:, None] ** 2
    inv = 1 / v
    total_precision = inv.sum(axis=1)
    means = (inv @ h) / total_precision
    # Center before squaring to keep translation invariance in finite precision.
    log_evidence = -0.5 * (
        np.log(v).sum(axis=1)
        + np.log(total_precision)
        + np.sum((h - means[:, None]) ** 2 * inv, axis=1)
    )
    map_log_mass = np.log(base_mass) + log_evidence
    map_log_mass -= logsumexp(map_log_mass)
    pooled = (h @ information) / information.sum()
    return (
        np.r_[means, pooled],
        np.r_[tau**2 + 1 / total_precision, reference_variance],
        np.r_[map_log_mass + math.log(0.8), math.log(0.2)],
    )


def _components(method, data):
    """Analytical priors defined only from historical inputs and design."""
    h = np.asarray(_value(data, "h"), dtype=float)
    j = np.asarray(_value(data, "info"), dtype=float)
    n = np.asarray(_value(data, "n_hist"), dtype=float)
    n_d = float(_value(data, "n_current"))
    if method in ("rMAP", MATCHED_RMAP):
        means, variances, log_weights = _rmap_components(h, j, n)
        if method == MATCHED_RMAP:
            variances = variances + 1 / (n_d * np.median(j / n))
        return means, variances, log_weights

    # These rules are the archived Main3 rules. Reuse the frozen PP/UIP
    # quadrature constructors, including their seed and numerical resolution.
    from development.gatea import bench

    if method == "PP":
        powers, log_weights = _power_rule(len(h))
        precision = bench.PP_BASE_PRECISION + powers @ j
        return (powers @ (j * h)) / precision, 1 / precision, log_weights
    if method == "UIP":
        weights, precision, log_weights = _uip_rule(tuple(j), tuple(j / n), n_d)
        return weights @ h, 1 / precision, log_weights
    if method == "CP":
        unit_nodes, unit_weights = _unit_nodes(bench.CP_ORDER)
        kappa = bench.CP_LOWER + (bench.CP_UPPER - bench.CP_LOWER) * unit_nodes
        kappa = np.r_[kappa, bench.CP_SPIKE]
        variance = 1 / j.sum() + (n.sum() / j.sum()) / kappa
        weights = np.r_[bench.CP_UNIFORM_WEIGHT * unit_weights, bench.CP_SPIKE_WEIGHT]
        return np.full(len(kappa), (j @ h) / j.sum()), variance, np.log(weights)
    raise ValueError(f"{method} does not use Gaussian-mixture increments")


@cache
def _power_rule(k):
    from development.gatea import bench

    return bench._power_nodes(k)


@lru_cache(maxsize=48)
def _uip_rule(info, units, n_d):
    from development.gatea import bench

    return bench._uip_nodes(np.asarray(info), np.asarray(units), n_d)


def _normal_mix_logpdf(grid, components):
    means, variances, log_weights = components
    terms = log_weights - 0.5 * np.log(2 * np.pi * variances)
    ans = np.empty(grid.size)
    for begin in range(0, len(grid), 128):
        sl = slice(begin, begin + 128)
        values = terms[:, None] - (grid[sl] - means[:, None]) ** 2 / (
            2 * variances[:, None]
        )
        ans[sl] = logsumexp(values, axis=0)
    return ans


def _binomial_loglik(theta, events, n):
    # The sign-separated form avoids cancellation in rare-event tails.
    return -events * np.logaddexp(0.0, -theta) - (n - events) * np.logaddexp(0.0, theta)


def _cox_terms(current):
    time = np.asarray(current["time"], dtype=float)
    event = np.asarray(current["event"])
    treatment = np.asarray(current["treatment"])
    if (
        time.ndim != 1
        or len(time) == 0
        or event.shape != time.shape
        or treatment.shape != time.shape
        or np.any(~np.isfinite(time) | (time < 0))
        or not np.isin(event, [0, 1]).all()
        or not np.isin(treatment, [0, 1]).all()
    ):
        raise ValueError("invalid Cox subject records")
    order = np.argsort(time, kind="stable")
    t0, e0, z0 = time[order], event[order], treatment[order].astype(float)
    risk1 = np.cumsum(z0[::-1])[::-1]
    risk0 = np.arange(len(t0), 0, -1) - risk1
    failed = e0 == 1
    dates, inverse = np.unique(t0[failed], return_inverse=True)
    starts = np.searchsorted(t0, dates)
    n1 = np.bincount(inverse, weights=z0[failed], minlength=len(dates))
    n0 = np.bincount(inverse, weights=1 - z0[failed], minlength=len(dates))
    mixed = (risk0[starts] > 0) & (risk1[starts] > 0)
    return (
        np.log(risk0[starts][mixed]),
        np.log(risk1[starts][mixed]),
        n0[mixed],
        n1[mixed],
    )


def _likelihood(data, outcome):
    """Return exact current log likelihood, mode hints, and NIP propriety."""
    d = _value(data, "current")
    if outcome == "normal":
        y = float(_value(data, "y"))
        j = float(_value(data, "j_actual"))
        return lambda theta: -0.5 * j * (theta - y) ** 2, y, 1 / np.sqrt(j), True
    if outcome == "binomial":
        events, n = int(d["events"]), int(d["n"])
        if n <= 0 or not 0 <= events <= n:
            raise ValueError("invalid current binomial counts")
        p = (events + 0.5) / (n + 1)
        return (
            lambda theta: _binomial_loglik(theta, events, n),
            float(logit(p)),
            1 / np.sqrt(n * p * (1 - p)),
            0 < events < n,
        )
    lr0, lr1, d0, d1 = _cox_terms(d)

    def ll(theta):
        shape = np.shape(theta)
        x = np.asarray(theta).reshape(-1)
        result = np.zeros_like(x, dtype=float)
        for start in range(0, len(x), 192):
            part = slice(start, start + 192)
            a = x[part, None]
            result[part] = -(
                np.logaddexp(lr0, a + lr1) * d0 + np.logaddexp(lr0 - a, lr1) * d1
            ).sum(axis=1)
        return result.reshape(shape)

    proper = bool(d0.sum() > 0 and d1.sum() > 0)
    if not proper:
        return ll, 0.0, 1.0, False
    total = d0 + d1

    def score(theta):
        p = expit(theta + lr1 - lr0)
        return d1.sum() - total @ p

    mode = brentq(score, -64, 64)
    p = expit(mode + lr1 - lr0)
    return ll, mode, 1 / np.sqrt(total @ (p * (1 - p))), True


def _summary(density, centers, widths, broad):
    """Integrate a scalar posterior on subdivided, expanding supports.

    Each consecutive grid comparison checks normalizing mass, moments and
    equal-tail limits. Endpoint tail checks use the scaled density on the
    adjacent outer intervals. A failed comparison is an explicit failure.
    """
    c = np.asarray(centers, dtype=float)
    s = np.asarray(widths, dtype=float)
    # Include the current-likelihood neighborhood, each source's neighborhood,
    # and enough support for broad proper mixtures or one-sided data.
    previous = None
    for level in range(5):
        span = broad * (1 + level / 3)
        nodes = 65 * (2**level) + 1
        core = c[:, None] + s[:, None] * np.linspace(-10, 10, nodes)
        pivot = c[-1]
        unit = np.min(s)
        low, high = np.arcsinh(
            (np.array([c.min() - span, c.max() + span]) - pivot) / unit
        )
        tail_grid = pivot + unit * np.sinh(np.linspace(low, high, 2 * nodes))
        x = np.unique(np.r_[core.ravel(), tail_grid])
        log_kernel = density(x, level)
        peak = np.max(log_kernel)
        if not np.isfinite(peak):
            raise BenchmarkNumericalError("no finite benchmark posterior mass")
        f = np.exp(log_kernel - peak)
        cdf = cumulative_trapezoid(f, x=x, initial=0.0)
        total = cdf[-1]
        if not np.isfinite(total) or total <= 0:
            raise BenchmarkNumericalError("invalid benchmark normalizing constant")
        mean = trapezoid(f * x, x=x) / total
        sd = np.sqrt(trapezoid(f * (x - mean) ** 2, x=x) / total)
        q = np.interp([0.025, 0.975], cdf / total, x)
        tail = (f[0] * (x[1] - x[0]) + f[-1] * (x[-1] - x[-2])) / total
        mass = float(peak + np.log(total))
        values = np.array([mean, sd, *q])
        if previous is not None and sd > 0:
            old, old_mass = previous
            if (
                max(abs(mass - old_mass), np.max(np.abs(values - old)) / sd) <= 5e-4
                and tail <= 1e-10
            ):
                return dict(
                    zip(
                        ("mean", "sd", "lower", "upper"),
                        map(float, values),
                        strict=True,
                    )
                )
        previous = values, mass
    raise BenchmarkNumericalError(
        "benchmark grid or support refinement did not converge"
    )


def _gaussian_archive(method, data):
    h = np.asarray(_value(data, "h"), dtype=float)
    j = np.asarray(_value(data, "info"), dtype=float)
    subjects = np.asarray(_value(data, "n_hist"), dtype=float)
    args = (
        h[None, :],
        j,
        j / subjects,
        np.array([_value(data, "y")]),
        _value(data, "j_actual"),
        _value(data, "n_current"),
        method,
    )
    if method in ("MEM", "HorseshoePB", "rMAP"):
        from development.gatea_resolution import comparators

        fit = comparators.evaluate(*args)
    else:
        from development.gatea import bench

        fit = bench.evaluate(*args)
    return {
        "mean": float(fit["mean"][0]),
        "sd": float(fit["sd"][0]),
        "lower": float(fit["lo"][0]),
        "upper": float(fit["hi"][0]),
    }


def _analytic_gaussian(data, means, variances, log_weights):
    from development.gatea_resolution import comparators

    j = float(_value(data, "j_actual"))
    y = float(_value(data, "y"))
    post_variance = 1 / (1 / variances + j)
    post_mean = post_variance * (means / variances + j * y)
    vd = variances + 1 / j
    log_mass = log_weights - 0.5 * (np.log(vd) + (y - means) ** 2 / vd)
    output = comparators._mixture_summary(
        log_mass[None, :], post_mean[None, :], post_variance[None, :]
    )
    return {
        "mean": float(output["mean"][0]),
        "sd": float(output["sd"][0]),
        "lower": float(output["lo"][0]),
        "upper": float(output["hi"][0]),
    }


def _historical_counts(data):
    n = np.asarray(_value(data, "n_hist"))
    history = _value(data, "history")
    # Audit wrappers may supply a column dict or one raw count record per source.
    if isinstance(history, Mapping):
        counts = np.asarray(history["events"])
    else:
        counts = np.asarray(
            [
                row["events"] if isinstance(row, Mapping) else getattr(row, "events")
                for row in history
            ]
        )
    if counts.shape != n.shape or np.any(
        ~np.isfinite(counts)
        | (counts < 0)
        | (counts > n)
        | (counts != np.floor(counts))
    ):
        raise ValueError(
            "raw historical counts required for author-native binomial PBM-SS"
        )
    return counts.astype(int), n.astype(int)


def _t7_density(x):
    return _T7_CONSTANT * (1 + x**2 / 7) ** -4


@lru_cache(maxsize=96)
def _beta_logit_nodes(a, b, order):
    u, w = _unit_nodes(order)
    return logit(beta.ppf(u, a, b)), w


def _pb_binary_log_factor(grid, events, n, order):
    """Integrate the author Stan source's single-source conditional model.

    Each independent Uniform spike-weight integrates to 1/2. For the slab
    with interior counts, a change of variable to a Beta density integrates
    over the historical latent logit. Boundary factors use the corresponding
    Beta order-statistic identity, with no continuity correction.
    """
    z, gaussian_mass = _normal_nodes(24)
    spike = logsumexp(
        _binomial_loglik(grid[:, None] + 0.01 * z, events, n) + np.log(gaussian_mass),
        axis=1,
    )
    if events in (0, n):
        latent, w = _beta_logit_nodes(max(events, 1), max(n - events, 1), order)
        x = (latent[None, :] - grid[:, None]) / 2.5
        if events == n:
            x = -x
        with np.errstate(divide="ignore"):
            log_slab = np.log(np.sum(stdtr(7, x) * w, axis=1))
        return np.logaddexp(spike, log_slab) - math.log(2)
    a, b = events, n - events
    latent, w = _beta_logit_nodes(a, b, order)
    slab = (
        np.sum(_t7_density((latent[None, :] - grid[:, None]) / 2.5) * w, axis=1) / 2.5
    )
    with np.errstate(divide="ignore"):
        log_slab = betaln(a, b) + np.log(slab)
    return np.logaddexp(spike, log_slab) - math.log(2)


def _pb_summary_log_factor(grid, h, j, resolution):
    """Adapt the author PBM law to historical Gaussian log-scale summaries."""
    z, w = _normal_nodes(resolution)
    sd = 1 / np.sqrt(j)
    spike = norm.logpdf(grid, loc=h, scale=np.hypot(sd, 0.01))
    slab = np.sum(_t7_density(((h - grid[:, None]) - sd * z) / 2.5) * w, axis=1) / 2.5
    return np.logaddexp(spike, np.log(slab)) - math.log(2)


def _pb_fit(data, outcome, current):
    x, m, sd, _ = current
    h = np.asarray(_value(data, "h"), dtype=float)
    j = np.asarray(_value(data, "info"), dtype=float)
    if outcome == "binomial":
        counts, subjects = _historical_counts(data)

        def kernel(grid, level):
            return (
                norm.logpdf(grid, scale=100)
                + x(grid)
                + np.sum(
                    [
                        _pb_binary_log_factor(grid, count, n, 48 * 2**level)
                        for count, n in zip(counts, subjects, strict=True)
                    ],
                    axis=0,
                )
            )
    else:

        def kernel(grid, level):
            return (
                norm.logpdf(grid, scale=100)
                + x(grid)
                + np.sum(
                    [
                        _pb_summary_log_factor(grid, hh, jj, 12 * 2**level)
                        for hh, jj in zip(h, j, strict=True)
                    ],
                    axis=0,
                )
            )

    return _summary(kernel, np.r_[0.0, h, m], np.r_[2.5, 1 / np.sqrt(j), sd], 1200.0)


def _uip_boundary(data, ll):
    """Integrate the continuous Uniform borrowing size under a boundary likelihood.

    The canonical prior has cubic density tails. With a likelihood approaching
    a positive constant in at least one tail, its posterior SD is infinite.
    Numerical quadrature over borrowing size would mask this property.
    """
    h = np.asarray(_value(data, "h"))
    j = np.asarray(_value(data, "info"))
    n = np.asarray(_value(data, "n_hist"))
    n_d = _value(data, "n_current")
    weight, _, logmass = _uip_rule(tuple(j), tuple(j / n), n_d)
    means = weight @ h
    precision_max = min(n_d, n.sum()) * (weight @ (j / n))
    coefficients = np.exp(logmass) * np.sqrt(precision_max / (2 * np.pi))
    gamma = math.gamma(1.5)

    def log_prior(x):
        z = 0.5 * precision_max * (x - means) ** 2
        small = z < 1e-3
        factor = np.empty_like(z)
        zz = z[small]
        factor[small] = 2 / 3 - 2 * zz / 5 + zz**2 / 7 - zz**3 / 27
        zz = z[~small]
        factor[~small] = gamma * gammainc(1.5, zz) / zz**1.5
        return np.log(coefficients @ factor)

    shift = float(np.max(ll(np.r_[h, -100.0, 100.0])))

    def density(x):
        return np.exp(log_prior(x) + float(ll(np.asarray(x))) - shift)

    # Split near the mixture support and range of one-dimensional observation.
    edges = np.unique(np.r_[-np.inf, np.min(h) - 12, h, np.max(h) + 12, np.inf])
    opts = dict(epsabs=2e-9, epsrel=2e-7, limit=160)
    pieces = np.array(
        [
            quad(density, a, b, **opts)[0]
            for a, b in zip(edges[:-1], edges[1:], strict=True)
        ]
    )
    total = float(pieces.sum())
    cumulative = np.r_[0.0, np.cumsum(pieces)]
    numerator = sum(
        quad(lambda x: x * density(x), a, b, **opts)[0]
        for a, b in zip(edges[:-1], edges[1:], strict=True)
    )

    def quantile(p):
        target = total * p
        index = np.searchsorted(cumulative, target, side="right") - 1
        left, right = edges[index : index + 2]
        a = left if np.isfinite(left) else edges[1] - 100
        b = right if np.isfinite(right) else edges[-2] + 100
        base = cumulative[index]

        def f(x):
            return base + quad(density, left, x, **opts)[0] - target

        while f(a) > 0:
            a -= max(100, abs(a))
        while f(b) < 0:
            b += max(100, abs(b))
        return float(brentq(f, a, b, xtol=1e-9))

    return {
        "mean": numerator / total,
        "sd": math.inf,
        "lower": quantile(0.025),
        "upper": quantile(0.975),
    }


def evaluate(method, data):
    """Evaluate one registered comparator and return its scalar posterior."""
    outcome = _endpoint(_value(data, "endpoint"))
    if method not in roster(outcome):
        raise ValueError(f"{method} has no registered implementation for {outcome}")
    if outcome == "normal" and method in (*CANONICAL, *SUPPLEMENTARY_GAUSSIAN):
        return _gaussian_archive(method, data)
    if outcome == "normal" and method == MATCHED_RMAP:
        return _analytic_gaussian(data, *_components(method, data))

    current = _likelihood(data, outcome)
    ll, center, width, proper = current
    if method == "NIP":
        if not proper:
            raise ImproperReferenceError(
                "canonical flat NIP improper for this current likelihood"
            )
        if outcome == "binomial":
            observed = _value(data, "current")
            a = int(observed["events"])
            b = int(observed["n"]) - a
            lower, upper = logit(beta.ppf([0.025, 0.975], a, b))
            return {
                "mean": float(digamma(a) - digamma(b)),
                "sd": float(np.sqrt(polygamma(1, a) + polygamma(1, b))),
                "lower": float(lower),
                "upper": float(upper),
            }
        return _summary(
            lambda grid, _: ll(grid), [center], [width], max(40, 16 * width)
        )
    if method in (PB_BINARY, PB_SUMMARY):
        return _pb_fit(data, outcome, current)
    if method == "UIP" and not proper:
        return _uip_boundary(data, ll)

    components = _components(method, data)
    h = np.asarray(_value(data, "h"), dtype=float)
    j = np.asarray(_value(data, "info"), dtype=float)
    # If the current likelihood has two decaying tails, the archived UIP
    # nodes represent the mixing law on the region carrying posterior mass.
    broad = max(12 * np.sqrt(np.max(components[1])), 16 * width, 20.0)
    return _summary(
        lambda grid, _: ll(grid) + _normal_mix_logpdf(grid, components),
        np.r_[h, center],
        np.r_[1 / np.sqrt(j), width],
        broad,
    )
