"""Compute the marginal treatment OR for one frozen week-16 ASAS20 roster.

CLI: --input manifest.json --output results.json. Each current arm (active,
placebo) has integer events and n. The current trial and the two source
placebo groups have distinct trial_id values. The design count n_D is
separate from the observed placebo denominator. Use one manifest per analysis.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import (
    betainc,
    betaincc,
    betaincinv,
    betaln,
    expit,
    logit,
    logsumexp,
    roots_legendre,
)
from scipy.stats import beta

import ruip
from ruip import RUIP, DesignInformation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from development.gate_s0 import benchmarks  # noqa: E402
from development.gate_s1.freeze import METHODS  # noqa: E402


def counts(row, *, current):
    x, n = row["events"], row["n"]
    if type(x) is not int or type(n) is not int or n <= 0 or not 0 <= x <= n:
        raise ValueError("expected integer responses and a positive arm denominator")
    if current and x in (0, n):
        raise ValueError("the flat current log-odds reference requires interior counts")
    return x, n


def quadrature_on_intervals(order, edges):
    nodes, weights = roots_legendre(order)
    left, right = edges[:-1], edges[1:]
    half = (right - left)[:, None] / 2
    return ((left[:, None] + half * (1 + nodes)).ravel(), (half * weights).ravel())


def control_nodes(method, data, post, order):
    """Return log-odds nodes, normalized integration masses and a tail bound."""
    control = data["current"]
    x, n = control["events"], control["n"]
    if method in ("NIP", "rUIP"):
        # Integrate the inverse CDF of the analytical Beta or the wheel's
        # continuous piecewise-linear control posterior; no Monte Carlo draws.
        edges = np.array([0, 1e-5, 0.001, 0.025, 0.25, 0.75, 0.975, 0.999, 0.99999, 1])
        p, mass = quadrature_on_intervals(order, edges)
        eta = logit(betaincinv(x, n - x, p)) if method == "NIP" else post.quantile(p)
        return eta, mass, 0.0

    components = benchmarks._components(method, data)
    # Integrate the normalized frozen prior against the exact logit likelihood.
    # Under a flat logit reference the likelihood measure is exactly Beta(x,n-x).
    tail = 1e-12 if order == 32 else 1e-14
    dist = beta(x, n - x)
    bounds = [logit(dist.ppf(tail)), -logit(betaincinv(n - x, x, tail))]
    edges = np.unique(np.r_[bounds, logit(dist.ppf([0.001, 0.1, 0.5, 0.9, 0.999]))])
    eta, weights = quadrature_on_intervals(order, edges)
    log_prior = benchmarks._normal_mix_logpdf(eta, components)
    log_density = benchmarks._binomial_loglik(eta, x, n) - betaln(x, n - x)
    log_mass = np.log(weights) + log_density + log_prior
    log_total = logsumexp(log_mass)
    _, variances, log_mix = components
    log_max_prior = logsumexp(log_mix - 0.5 * np.log(2 * np.pi * variances))
    omitted = float(2 * tail * np.exp(log_max_prior - log_total))
    if not omitted < 1e-8:
        raise ArithmeticError(f"{method} omitted posterior mass bound {omitted:g}")
    return eta, np.exp(log_mass - log_total), omitted


def contrast(active, eta, mass):
    x, n = active
    a, b = x, n - x

    def cdf(delta):
        return float(mass @ betainc(a, b, expit(delta + eta)))

    # The extreme conditional quantiles bracket each mixture quantile.
    def quantile(p):
        active_q = logit(betaincinv(a, b, p))
        return brentq(
            lambda delta: cdf(delta) - p,
            active_q - eta.max() - 1,
            active_q - eta.min() + 1,
            xtol=1e-12,
        )

    lower, median, upper = (quantile(p) for p in (0.025, 0.5, 0.975))
    favorable = float(mass @ betaincc(a, b, expit(eta)))
    return np.array([lower, median, upper, favorable])


def analyze(manifest, backend="auto"):
    if ruip.__version__ != "0.3.0":
        raise RuntimeError("the locked ruip 0.3.0 wheel is required")
    current, histories = manifest["current"], manifest["sources"]
    if len(histories) != 2:
        raise ValueError("the frozen roster requires two separate historical trials")
    ids = [row["trial_id"] for row in [current, *histories]]
    if any(not isinstance(i, str) or not i.strip() for i in ids):
        raise ValueError("each trial needs a nonempty trial_id")
    if len({i.strip().casefold() for i in ids}) != len(ids):
        raise ValueError("the roster contains overlapping trial IDs")
    active = counts(current["active"], current=True)
    x, n = counts(current["placebo"], current=True)
    xs, ns = np.array([counts(s, current=False) for s in histories]).T
    design_n = manifest["n_D"]
    if type(design_n) is not int or design_n <= 0:
        raise ValueError("n_D must be a positive integer")
    design = DesignInformation(design_n, manifest["design_provenance"])
    p = (xs + 0.5) / (ns + 1)
    info = ns * p * (1 - p)
    data = dict(
        endpoint="binomial",
        h=logit(p),
        info=info,
        n_hist=ns,
        n_current=design_n,
        current=dict(events=x, n=n),
    )
    model = RUIP("binomial", backend=backend).fit_history(n=ns, events=xs, design=design)
    post = model.update(events=x, n=n)
    ref = float(design_n * np.median(info / ns))
    np.testing.assert_allclose(model.design.reference_information, ref, rtol=1e-13)
    np.testing.assert_allclose(post._history_fit.h, data["h"], rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(post._history_fit.J, info, rtol=1e-13)
    rows, errors = [], {}
    for method in METHODS:
        estimates = []
        for order in (32, 64):
            eta, mass, bound = control_nodes(method, data, post, order)
            estimates.append(contrast(active, eta, mass))
        lower, median, upper, favorable = estimates[-1]
        delta = abs(estimates[0] - estimates[1])
        if not np.all(np.isfinite(delta)) or max(delta[:3]) > 2e-6 or delta[3] > 2e-7:
            raise ArithmeticError(f"{method} contrast grid refinement failed: {delta}")
        errors[method] = dict(
            max_log_or_quantile_delta=float(max(delta[:3])),
            probability_delta=float(delta[3]),
            omitted_mass_bound=bound,
        )
        width = upper - lower
        if method == "NIP":
            nip_width = width
        rows.append(
            dict(
                method=method,
                lower_log_or=lower,
                median_log_or=median,
                upper_log_or=upper,
                lower_or=math.exp(lower),
                median_or=math.exp(median),
                upper_or=math.exp(upper),
                probability_or_above_one=favorable,
                width_reduction_fraction_log_or=1 - width / nip_width,
            )
        )
    slab = post.borrowing_summary()["local_slab_probability"]
    return dict(
        n_D=design_n,
        design_provenance=design.provenance,
        current=current,
        active_probability_beta_shapes=[active[0], active[1] - active[0]],
        sources=[
            dict(**s, historical_log_odds=float(h), historical_information=float(j))
            for s, h, j in zip(histories, data["h"], info, strict=True)
        ],
        reference_precision=ref,
        history_fingerprint=model.history_fingerprint(),
        methods=rows,
        ruip_diagnostics=dict(
            per_source=[
                dict(trial_id=s["trial_id"], posterior_local_slab_probability=float(w))
                for s, w in zip(histories, slab, strict=True)
            ]
        ),
        numerical_checks=dict(
            ruip_grid=post.numerical_checks, contrast_refinement=errors
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--backend", choices=("auto", "c", "python"), default="auto")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("input and output must use distinct paths")
    raw = args.input.read_bytes()
    result = analyze(json.loads(raw), backend=args.backend)
    result["input_sha256"] = hashlib.sha256(raw).hexdigest()
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
