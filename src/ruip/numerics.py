"""Deterministic SB-U0R convolution and scalar posterior quadrature."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.integrate import cumulative_trapezoid, trapezoid
from scipy.signal import fftconvolve
from scipy.special import gammaln, ndtr, roots_hermitenorm, wofz

SQRT3 = np.sqrt(3.0)
SQRT_2PI = np.sqrt(2.0 * np.pi)
TRANSPORT_TAIL_COEFFICIENT = 3 * SQRT3 / (2 * np.pi)
GRID_LIMIT = 750_001
TAIL_DEPTH = 1e-7


class NumericalError(RuntimeError):
    """A finite integration or refinement check failed."""


def _positive(value, name):
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be positive and finite")
    return value


def _transport_tail(r):
    """Upper-tail mass at |x|/(sqrt(3)*scale), using both limiting series."""
    r = np.asarray(r, dtype=float)
    out = np.full_like(r, np.nan)
    out[r == 0] = 0.5
    near = (r > 0) & (r < 8)
    t = r[near]
    smaller = t < 1
    log_term = np.empty_like(t)
    log_term[smaller] = np.log1p(t[smaller] ** 2) - 2 * np.log(t[smaller])
    log_term[~smaller] = np.log1p((1 / t[~smaller]) ** 2)
    out[near] = 0.5 - (t * log_term + np.arctan(t)) / np.pi
    far = r >= 8
    inverse = 1 / r[far]
    square = inverse**2
    # Coefficient of r^(-2k-1) in the CDF upper tail for k >= 1.
    series = np.zeros_like(square)
    for k in range(8, 0, -1):
        series = (-1) ** (k + 1) * k / ((k + 1) * (2 * k + 1)) + square * series
    out[far] = inverse**3 * series / np.pi
    return out


def transport_cdf(x, scale):
    """CDF of A*T for A ~ Uniform(0, scale), T ~ standard Student t3."""
    scale = _positive(scale, "scale")
    x = np.asarray(x, dtype=float)
    with np.errstate(over="ignore", under="ignore"):
        r = (np.abs(x) / scale) / SQRT3
        tail = _transport_tail(r)
    return np.where(x < 0, tail, 1 - tail)


def _transport_bin_density(x, step):
    left, right = (x - step / 2) / SQRT3, (x + step / 2) / SQRT3
    result = np.empty_like(x)
    positive = left >= 0
    result[~positive] = (
        1 - _transport_tail(-left[~positive]) - _transport_tail(right[~positive])
    )
    middle = positive & (left < 8)
    result[middle] = _transport_tail(left[middle]) - _transport_tail(right[middle])
    far = left >= 8
    lo = left[far]
    ratio = np.log1p(step / (SQRT3 * lo))
    terms = np.zeros_like(lo)
    for k in range(1, 9):
        power = 2 * k + 1
        coefficient = (-1) ** (k + 1) * k / ((k + 1) * power)
        terms += coefficient * lo**-power * -np.expm1(-power * ratio)
    result[far] = terms / np.pi
    return result / step


@lru_cache
def _hermite():
    z, weight = roots_hermitenorm(12)
    return z, weight / SQRT_2PI


def slab_density(x, sd, scale):
    """Density of Normal(0, sd²) + Student t3(0, scale)."""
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


def _log_weights(k):
    m = np.arange(k + 1)
    return gammaln(m + 1) + gammaln(k - m + 1) - gammaln(k + 1) - np.log(k + 1.0)


@lru_cache
def _load_core():
    try:
        from . import _core
    except ImportError as failure:
        return None, failure
    return _core, None


def resolve_backend(backend):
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


def local_evidence(log_spike, log_slab, backend="auto"):
    """Return log marginal evidence and log joint evidence for each slab indicator."""
    spike = np.ascontiguousarray(log_spike, dtype=np.float64)
    slab = np.ascontiguousarray(log_slab, dtype=np.float64)
    if slab.shape != spike.shape or spike.ndim != 2 or min(spike.shape) < 1:
        raise ValueError("local log densities must be aligned, nonempty (K, N) arrays")
    if any(np.isnan(x).any() or np.isposinf(x).any() for x in (spike, slab)):
        raise ValueError("local log densities must be finite or negative infinity")
    k, n = spike.shape
    weights = _log_weights(k)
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
    # Backward messages are conditional on the number of earlier slabs.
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


def _foreground_history(grid, step, h, sd, backend):
    """Integrate narrow history peaks on extra nodes and linearly bin their masses."""
    extras = [
        center + sigma * np.linspace(-12, 12, 241)
        for center, sigma in zip(h, sd, strict=True)
        if sigma < 5 * step
    ]
    x = np.unique(np.concatenate([grid, *extras])) if extras else grid
    x = x[(x >= grid[0]) & (x <= grid[-1])]
    residual = h[:, None] - x
    spike = -0.5 * (residual / sd[:, None]) ** 2 - np.log(SQRT_2PI * sd[:, None])
    slab = np.log(
        np.stack([slab_density(a, b, 1) for a, b in zip(residual, sd, strict=True)])
    )
    log_mass, log_joint = local_evidence(spike, slab, backend)
    shift = np.max(log_mass)
    widths = _integration_weights(x)
    weights = np.exp(np.vstack((log_mass, log_joint)) - shift) * widths
    norm = weights[0].sum()
    if not np.isfinite(norm) or norm <= 0:
        raise NumericalError("historical evidence has no finite positive mass")
    weights /= norm
    if not extras:
        return weights, weights[1:].sum(axis=1)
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
    return hist, weights[1:].sum(axis=1)


@dataclass(frozen=True)
class PriorGrid:
    """Density and local slab numerator for the same normalized historical prior."""

    x: np.ndarray
    density: np.ndarray
    coefficients: np.ndarray
    transport_moment: np.ndarray
    history_mean: float

    def evaluate(self, x):
        evaluated = np.vstack([np.interp(x, self.x, row) for row in self.density])
        transport_moment = np.interp(x, self.x, self.transport_moment)
        # Match the FFT boundary and the analytically known |x|^-4 coefficient.
        # Convergence is checked on an expanded domain, including its moments.
        for j, outside in ((0, x < self.x[0]), (-1, x > self.x[-1])):
            if np.any(outside):
                edge = abs(self.x[j])
                a = edge / np.abs(x[outside])
                leading = self.coefficients[:, None] / edge**4
                evaluated[:, outside] = a**4 * (
                    (1 - a**2) * leading + a**2 * self.density[:, [j]]
                )
                # Through the tails G supplies the transport share of the movement.
                # Work with its conditional mean to retain the cancellation of the
                # same marginal prior density in the signed moment numerator.
                share = TRANSPORT_TAIL_COEFFICIENT / self.coefficients[0]
                anchor = self.transport_moment[j] / self.density[0, j]
                offset = anchor - share * (self.history_mean - self.x[j])
                transport_moment[outside] = evaluated[0, outside] * (
                    share * (self.history_mean - x[outside]) + a * offset
                )
        return np.vstack((evaluated, transport_moment))


def prior_grid(h, sd, transport_sd, level, backend):
    """Compute the prior using only standardized historical and design inputs."""
    radius = (24 + 8 * level) * max(1.0, transport_sd, min(float(np.max(sd)), 4))
    lo, hi = min(0.0, h.min()) - radius, max(0.0, h.max()) + radius
    narrow = 1 / np.sqrt(np.sum(1 / sd**2))
    step = min(0.08, max(transport_sd / 4, narrow / 6)) / 2**level
    edges = int(np.ceil((hi - lo) / step))
    step = (hi - lo) / edges
    # Extra history nodes prevent half of the local tail from being discarded
    # at the convolution boundary, especially for a single historical study.
    buffer = int(np.ceil(max(12.0 if len(h) == 1 else 4.0, 8 * transport_sd) / step))
    n_history = edges + 1 + 2 * buffer
    if n_history > GRID_LIMIT or n_history * len(h) > 8_000_000:
        raise NumericalError(
            "historical grid exceeds node budget at required resolution"
        )
    x = np.linspace(lo, hi, edges + 1)
    extended_x = lo + np.arange(-buffer, edges + buffer + 1) * step
    hist, slab_probability = _foreground_history(extended_x, step, h, sd, backend)
    history_mean = np.dot(hist[0], extended_x)

    padding = int(np.ceil(9 * transport_sd / step))
    max_lag = edges + buffer
    if 2 * (max_lag + padding) + 1 > 4 * GRID_LIMIT:
        raise NumericalError("transport convolution exceeds node budget")
    lag = np.arange(max_lag + padding + 1) * step
    right = _transport_bin_density(lag, step)
    kernel = np.r_[right[:0:-1], right]
    if padding:
        i = np.arange(-padding, padding + 1, dtype=float)
        sd_steps = transport_sd / step
        gaussian = ndtr((-0.5 + np.abs(i)) / -sd_steps) - ndtr(
            (0.5 + np.abs(i)) / -sd_steps
        )
        kernel = fftconvolve(kernel, gaussian, mode="same")[padding:-padding]
    density = fftconvolve(hist, kernel[None, :], axes=-1, mode="same")[
        :, buffer:-buffer
    ]
    roundoff = 64 * np.finfo(float).eps * np.max(density[0])
    if np.min(density) < -roundoff or np.any(density[0] <= 0):
        raise NumericalError("FFT returned invalid prior masses")
    density = np.maximum(density, 0)
    if np.any(density[1:] > density[0] + roundoff):
        raise NumericalError("local slab numerators exceed total prior evidence")
    offsets = np.arange(-max_lag, max_lag + 1) * step
    transport_moment = fftconvolve(hist[0], -offsets * kernel, mode="same")[
        buffer:-buffer
    ]
    coefficient = TRANSPORT_TAIL_COEFFICIENT * np.r_[1.0, slab_probability]
    if len(h) == 1:
        # For K=1 the history density itself also has a t3 tail.
        coefficient += 3 * SQRT3 / np.pi
    return PriorGrid(x, density, coefficient, transport_moment, history_mean)


@dataclass(frozen=True)
class _Segment:
    coord: np.ndarray
    x: np.ndarray
    jacobian: np.ndarray | float
    edge: float = 0.0
    radius: float = 0.0
    side: int = 0

    def transform(self, coordinate):
        if self.side == 0:
            return coordinate
        return self.edge + self.side * self.radius * (
            1 / (1 - self.side * coordinate) - 1
        )


def _segments(prior, center, width, level):
    lo, hi = prior.x[0], prior.x[-1]
    hint = np.asarray([], dtype=float)
    if center is not None:
        hint = center + width * np.linspace(-12, 12, 193 * 2**level)
    inside = np.unique(np.r_[prior.x, hint[(hint > lo) & (hint < hi)]])
    tails = []
    for edge, side in ((lo, -1), (hi, 1)):
        radius = abs(edge)
        beyond = hint[side * (hint - edge) > 0]
        extra = side * (1 - 1 / (1 + np.abs(beyond - edge) / radius))
        edge_extra = side * np.linspace(0, 1 - TAIL_DEPTH, 161 * 2**level)
        coord = np.unique(np.r_[edge_extra, extra])
        denom = 1 - side * coord
        x = edge + side * radius * (1 / denom - 1)
        tails.append(_Segment(coord, x, radius / denom**2, edge, radius, side))
    return [tails[0], _Segment(inside, inside, 1.0), tails[1]]


class IntegratedPosterior:
    """Posterior evaluation on a core grid and two inverse-distance tail grids."""

    def __init__(self, prior, likelihood, hint, level):
        self.segments = _segments(prior, *hint, level)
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
        self.mean = float(self._moment(lambda x: x))
        self.sd = float(np.sqrt(self._moment(lambda x: (x - self.mean) ** 2)))
        slabs = (
            sum(
                trapezoid(d[1:-1], x=s.coord, axis=1)
                for d, s in zip(detail, self.segments, strict=True)
            )
            / total
        )
        self.transport_mean = float(
            sum(
                trapezoid(d[-1], x=s.coord)
                for d, s in zip(detail, self.segments, strict=True)
            )
            / total
        )
        if (
            not np.isfinite(self.sd)
            or self.sd <= 0
            or np.any((slabs < -1e-12) | (slabs > 1 + 1e-12))
        ):
            raise NumericalError("invalid posterior scale or local probability")
        if not np.isfinite(self.transport_mean):
            raise NumericalError("invalid posterior shared discrepancy")
        self.slab_probability = np.clip(slabs, 0, 1)

    def _moment(self, function):
        return sum(
            trapezoid(function(s.x) * f, x=s.coord)
            for s, f in zip(self.segments, self.pdfs, strict=True)
        )

    def cdf(self, value):
        for s, f, cumulative in zip(self.segments, self.pdfs, self._cdf, strict=True):
            if value < s.x[0]:
                return float(cumulative[0])
            if value <= s.x[-1]:
                x = (
                    value
                    if s.side == 0
                    else s.side * (1 - 1 / (1 + abs(value - s.edge) / s.radius))
                )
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
