"""The fixed SB-U0R model and its historical-fit / current-update interface."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from .numerics import (
    IntegratedPosterior,
    NumericalError,
    _positive,
    prior_grid,
    resolve_backend,
)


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


@dataclass(frozen=True)
class _ReferenceInformation:
    sample_size: int
    unit_information: float
    reference_information: float
    provenance: str
    automatic: bool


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

    def __init__(self, time, event, treatment):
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
        self.log0 = np.log(risk0[starts][both])
        self.log1 = np.log(risk1[starts][both])
        self.d0, self.d1 = d0[both], d1[both]

    def __call__(self, x):
        x = np.atleast_1d(x)
        result = np.zeros_like(x, dtype=float)
        for start in range(0, len(x), 256):
            t = x[start : start + 256, None]
            a = np.logaddexp(self.log0, t + self.log1)
            b = np.logaddexp(self.log0 - t, self.log1)
            result[start : start + 256] = -(a * self.d0 + b * self.d1).sum(axis=1)
        return result

    def estimate(self):
        d = self.d0 + self.d1

        def score(theta):
            return np.sum(self.d1 - d * expit(theta + self.log1 - self.log0))

        if score(-40.0) <= 0 or score(40.0) >= 0:
            return None
        mean = brentq(score, -40.0, 40.0, xtol=1e-12)
        p = expit(mean + self.log1 - self.log0)
        return mean, float(np.sum(d * p * (1 - p)))


class Posterior:
    """A scalar posterior with analysis-scale summaries and inverse-CDF draws."""

    def __init__(
        self, computation, origin, scale, family, history_fit, actual_j, check
    ):
        self._fit = computation
        self._origin = origin
        self._scale = scale
        self._family = family
        self._history_fit = history_fit
        self._actual_information = actual_j
        self.numerical_checks = check

    def _on_natural_scale(self, value):
        if self._family == "binomial":
            return expit(value)
        if self._family == "cox":
            with np.errstate(over="ignore"):
                return np.exp(value)
        return value

    def summary(self, level=0.95, threshold=0.0):
        """Report mean, SD, median, equal-tail interval and P(theta > threshold)."""
        level = float(level)
        if not 0 < level < 1 or not np.isfinite(threshold):
            raise ValueError("interval level must be in (0,1) and threshold finite")
        a = (1 - level) / 2
        low, median, high = self.quantile([a, 0.5, 1 - a])
        return {
            "scale": {
                "normal": "mean",
                "binomial": "log odds",
                "cox": "log hazard ratio",
                "custom": "input analysis scale",
            }[self._family],
            "mean": float(self._origin + self._scale * self._fit.mean),
            "sd": float(self._scale * self._fit.sd),
            "median": float(median),
            "lower": float(low),
            "upper": float(high),
            "probability_above": 1
            - self._fit.cdf((float(threshold) - self._origin) / self._scale),
        }

    def quantile(self, probability, *, transform=False):
        value = self._origin + self._scale * self._fit.quantile(probability)
        return self._on_natural_scale(value) if transform else value

    def sample(self, size, random_state=None, *, transform=False):
        """Draw from the inverse CDF using an integer seed or NumPy Generator."""
        size = int(_n_scalar(size, "size"))
        return self.quantile(
            np.random.default_rng(random_state).random(size), transform=transform
        )

    def borrowing_summary(self):
        """Report posterior borrowing diagnostics on their explicitly labeled scales."""
        result = {
            "reference_information": self._history_fit.design.reference_information,
            "design_sample_size": self._history_fit.design.sample_size,
            "historical_median_unit_information": self._history_fit.design.unit_information,
            "local_spike_probability": 1 - self._fit.slab_probability.copy(),
            "local_slab_probability": self._fit.slab_probability.copy(),
            "mean_shared_discrepancy": float(self._scale * self._fit.transport_mean),
        }
        if self._actual_information is not None:
            j = self._actual_information
            bound = self._history_fit.design.reference_information
            result.update(
                signed_variance_reduction=float(
                    1 - j * (self._scale * self._fit.sd) ** 2
                ),
                gaussian_latent_borrowing_fraction_upper_bound=float(
                    bound / (j + bound)
                ),
            )
        return result


@dataclass(frozen=True)
class _History:
    h: np.ndarray
    J: np.ndarray
    n: np.ndarray
    design: _ReferenceInformation | None
    unit_information: float
    s_star: float
    center: float
    common_known_variance: float | None


class RUIP:
    """Robust unit information prior with fixed SB-U0R borrowing laws.

    Fit a history and planned design before updating with current outcomes.
    Family may be normal, binomial, cox, or custom. Backend and tolerance control
    numerical evaluation of the same model.
    """

    def __init__(
        self, family="normal", *, adaptive=False, backend="auto", tolerance=5e-4
    ):
        family = {"gaussian": "normal", "binary": "binomial", "survival": "cox"}.get(
            family, family
        )
        if family not in ("normal", "binomial", "cox", "custom"):
            raise ValueError("family must be normal, binomial, cox, or custom")
        if backend not in ("auto", "python", "c"):
            raise ValueError("backend must be auto, python, or c")
        if not isinstance(adaptive, bool):
            raise ValueError("adaptive must be True or False")
        self.family = family
        self.adaptive = adaptive
        self.requested_backend = backend
        self.backend = resolve_backend(backend)
        self.tolerance = _positive(tolerance, "tolerance")
        if self.tolerance >= 0.05:
            raise ValueError("tolerance must be below .05")
        self._state = None

    def _fitted_state(self):
        state = self._state
        if state is None:
            raise RuntimeError("call fit_history first")
        return state

    @property
    def design(self):
        design = self._fitted_state()[0].design
        if design is None:
            raise RuntimeError("reference information awaits the fixed cohort size")
        return design

    @property
    def transport_scale(self):
        return self._fitted_state()[0].s_star

    def history_fingerprint(self):
        """Hash the statistical prior inputs in their supplied source order."""
        history, _ = self._fitted_state()
        design = self.design
        metadata = {
            "model": "SB-U0R automatic reference v1",
            "family": self.family,
            "n_D": design.sample_size,
            "J_ref": design.reference_information,
            "provenance": design.provenance,
            "sources": len(history.h),
        }
        sha = hashlib.sha256(json.dumps(metadata, sort_keys=True).encode("utf-8"))
        for value in (history.h, history.J, history.n):
            sha.update(np.asarray(value, dtype="<f8").tobytes())
        return sha.hexdigest()

    def fit_history(
        self, *, n, means=None, variance=None, events=None, h=None, J=None, design=None
    ):
        """Fit historical summaries and, when available, the frozen cohort design."""
        n = _n_vector(n, integer=self.family != "custom")
        common_variance = None
        if self.family == "normal":
            if any(x is not None for x in (events, h, J)):
                raise ValueError("normal history takes means, n and known variance")
            h = _vector(means, "means")
            v = np.asarray(variance, dtype=float)
            if v.ndim == 0:
                v = np.full_like(n, v)
            if v.shape != n.shape or np.any(~np.isfinite(v) | (v <= 0)):
                raise ValueError(
                    "historical variance must be positive, scalar or one per study"
                )
            J = n / v
            if np.all(v == v[0]):
                common_variance = float(v[0])
        elif self.family == "binomial":
            if any(x is not None for x in (means, variance, h, J)):
                raise ValueError("binomial history takes events and n")
            a = _vector(events, "events")
            if a.shape != n.shape:
                raise ValueError("historical events and n must have aligned shapes")
            a = _binomial(a, n)
            # Logits computed directly preserve the half-count boundary correction.
            h = np.log(a + 0.5) - np.log(n - a + 0.5)
            J = n * expit(h) * expit(-h)
        else:
            if any(x is not None for x in (means, variance, events)):
                raise ValueError("Cox and custom history take h, J and n")
            h, J = _vector(h, "h"), _vector(J, "J")
        if (
            h.shape != n.shape
            or J.shape != n.shape
            or np.any(~np.isfinite(J) | (J <= 0))
        ):
            raise ValueError(
                "h, J and n must have aligned shapes and positive finite information"
            )
        if design is not None and not isinstance(design, DesignInformation):
            raise ValueError(
                "design must be DesignInformation with an outcome-independent sample size"
            )
        if design is None and (self.adaptive or self.family == "custom"):
            raise ValueError(
                "adaptive and custom analyses require a pre-outcome cohort design"
            )
        unit = _positive(np.median(J / n), "historical median unit information")
        history = _History(
            h, J, n, None, unit, 1 / np.sqrt(unit), float(np.median(h)), common_variance
        )
        # Bind now for prospective metadata, or at update from the fixed cohort
        # denominator. No response values enter either binding path.
        grids = {}
        if design is not None:
            history, grids = self._bind_design(history, design, automatic=False)
        self._state = history, grids
        return self

    def _bind_design(self, history, design, *, automatic):
        reference = _ReferenceInformation(
            design.sample_size,
            history.unit_information,
            _positive(
                design.sample_size * history.unit_information,
                "derived reference information",
            ),
            design.provenance,
            automatic,
        )
        history = replace(history, design=reference)
        return history, {0: self._prepare_grid(history, 0)}

    def _fixed_cohort_design(self, data):
        if self.family == "cox":
            if "treatment" not in data:
                raise TypeError("Cox update requires enrolled treatment assignments")
            count = len(np.asarray(data["treatment"]).reshape(-1))
            provenance = "fixed enrolled two-arm cohort size from treatment assignments"
        else:
            if "n" not in data:
                raise TypeError(
                    "update requires the fixed estimand-specific cohort size n"
                )
            count = data["n"]
            provenance = (
                "fixed estimand-specific cohort size from the likelihood denominator"
            )
        return DesignInformation(count, provenance)

    def _prepare_grid(self, history, level):
        scale = history.s_star
        return prior_grid(
            (history.h - history.center) / scale,
            1 / (scale * np.sqrt(history.J)),
            1 / (scale * np.sqrt(history.design.reference_information)),
            level,
            self.backend,
        )

    def update(self, **data):
        """Apply the current likelihood once and return a Posterior."""
        history, grids = self._fitted_state()
        unbound = history.design is None
        if unbound:
            history, grids = self._bind_design(
                history, self._fixed_cohort_design(data), automatic=True
            )
        elif history.design.automatic:
            if (
                self._fixed_cohort_design(data).sample_size
                != history.design.sample_size
            ):
                raise ValueError(
                    "fixed cohort size changed; fit a new model or supply frozen design metadata"
                )
        likelihood, mode, width, j = self._current_likelihood(history, **data)
        center, scale = history.center, history.s_star
        hint = (
            (mode - center) / scale if mode is not None else None,
            width / scale if width is not None else None,
        )

        def standard_likelihood(x):
            return likelihood(center + scale * x)

        last = None
        for level in range(5):
            if level not in grids:
                grids[level] = self._prepare_grid(history, level)
            fit = IntegratedPosterior(grids[level], standard_likelihood, hint, level)
            if last is not None:
                qs = [0.025, 0.5, 0.975]
                deviation = (
                    np.max(
                        np.abs(
                            np.r_[fit.mean, fit.sd, fit.quantile(qs)]
                            - np.r_[last.mean, last.sd, last.quantile(qs)]
                        )
                    )
                    / fit.sd
                )
                probability_difference = float(
                    np.max(np.abs(fit.slab_probability - last.slab_probability))
                )
                log_integral_difference = abs(
                    fit.log_normalizing_integral - last.log_normalizing_integral
                )
                checks = {
                    "refinement_level": level,
                    "max_summary_delta_in_posterior_sd": float(deviation),
                    "max_local_slab_probability_delta": probability_difference,
                    "log_integral_delta": log_integral_difference,
                    "tolerance": self.tolerance,
                }
                transport_difference = abs(fit.transport_mean - last.transport_mean)
                checks["shared_discrepancy_delta_in_transport_scale"] = (
                    transport_difference
                )
                checks["backend"] = self.backend
                if (
                    max(
                        deviation,
                        probability_difference,
                        log_integral_difference,
                        transport_difference,
                    )
                    <= self.tolerance
                ):
                    if unbound:
                        self._state = history, grids
                    return Posterior(
                        fit, center, scale, self.family, history, j, checks
                    )
            last = fit
        raise NumericalError(f"posterior integration did not converge: {checks}")

    def _current_likelihood(self, history, **data):
        if self.family == "normal":
            if not {"mean", "n"} <= data.keys() <= {"mean", "n", "variance"}:
                raise TypeError("normal update takes mean, n and optional variance")
            mean = float(data["mean"])
            if not np.isfinite(mean):
                raise ValueError("current mean must be finite")
            variance = data.get("variance", history.common_known_variance)
            if variance is None:
                raise ValueError(
                    "supply the known current variance when historical variances differ"
                )
            v = _positive(variance, "current variance")
            j = _n_scalar(data["n"], "n") / v
            return lambda x: -0.5 * j * (x - mean) ** 2, mean, 1 / np.sqrt(j), j
        if self.family == "binomial":
            if data.keys() != {"events", "n"}:
                raise TypeError("binomial update takes events and n")
            n = _n_scalar(data["n"], "n")
            x = float(_binomial(data["events"], n))
            mode = np.log(x + 0.5) - np.log(n - x + 0.5)
            width = 1 / np.sqrt(n * expit(mode) * expit(-mode))
            return (
                lambda t: -x * np.logaddexp(0, -t) - (n - x) * np.logaddexp(0, t),
                mode,
                width,
                None,
            )
        if self.family == "cox":
            if data.keys() != {"time", "event", "treatment"}:
                raise TypeError("Cox update takes time, event and treatment")
            log_likelihood = _CoxLikelihood(**data)
            estimate = log_likelihood.estimate()
            mode, width = (
                (estimate[0], 1 / np.sqrt(estimate[1])) if estimate else (None, None)
            )
            return log_likelihood, mode, width, None
        if (
            not {"log_likelihood"}
            <= data.keys()
            <= {"log_likelihood", "location", "width"}
        ):
            raise TypeError(
                "custom update takes log_likelihood and optional location and width"
            )
        log_likelihood = data["log_likelihood"]
        if not callable(log_likelihood):
            raise ValueError("log_likelihood must be a vectorized callable")
        loc, width = data.get("location"), data.get("width")
        if loc is not None:
            loc = float(loc)
            if not np.isfinite(loc):
                raise ValueError("location must be finite")
            width = _positive(width, "width")
        elif width is not None:
            raise ValueError("width requires a location")
        return log_likelihood, loc, width, None

    @staticmethod
    def cox_history_summary(time, event, treatment):
        """Return (log HR, observed Breslow information, enrolled N) for a finite fit."""
        likelihood = _CoxLikelihood(time, event, treatment)
        estimates = likelihood.estimate()
        if estimates is None:
            raise ValueError(
                "historical Cox fit requires finite estimate and positive information"
            )
        return *estimates, len(time)
