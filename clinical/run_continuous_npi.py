"""Compare six priors for one observed-case NPI placebo mean and its active contrast.

Use the C1 environment with --input frozen.json --output posterior.json.
The manifest supplies n_D, design_provenance, external_working_sd, source and
current. The source carries trial_id, n_randomized, n_observed, mean_change and
sd. The current trial carries trial_id and active/placebo arm objects with
the same four numeric fields. One run reports external-SD and pooled-current-SD
likelihoods from identical historical priors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from run_survival_summary import (
    METHODS,
    RUIP,
    DesignInformation,
    Z,
    benchmarks,
    count,
    gaussian_weights,
    ruip,
)
from scipy.optimize import brentq
from scipy.special import logsumexp, ndtr, roots_hermitenorm


def update_gaussian_mixture(components, y, j):
    """Condition the frozen Gaussian prior components on one current summary."""
    means, variances, log_weights = components
    predictive_variance = variances + 1 / j
    log_mass = log_weights - 0.5 * (
        np.log(predictive_variance) + (y - means) ** 2 / predictive_variance
    )
    mass = np.exp(log_mass - logsumexp(log_mass))
    post_variance = 1 / (1 / variances + j)
    post_mean = post_variance * (means / variances + j * y)
    return mass, post_mean, post_variance


def arm(row):
    n, enrolled = (
        count(row["n_observed"], "n_observed"),
        count(row["n_randomized"], "n_randomized"),
    )
    mean, sd = float(row["mean_change"]), float(row["sd"])
    if n < 2 or n > enrolled or not math.isfinite(mean) or not 0 < sd < math.inf:
        raise ValueError("invalid observed-case sample size, mean or SD")
    se = sd / math.sqrt(n)
    return dict(
        n_observed=n,
        n_randomized=enrolled,
        mean_change=mean,
        sd=sd,
        se_sample_mean=se,
        normal_95_lower=mean - Z * se,
        normal_95_upper=mean + Z * se,
    )


def contrast(cdf, mean, sd):
    # Chebyshev bounds both 2.5% tails within eight SDs.
    def q(p):
        return brentq(lambda d: cdf(d) - p, mean - 8 * sd, mean + 8 * sd)

    return dict(
        mean_difference=mean,
        sd_difference=sd,
        lower_difference=q(0.025),
        median_difference=q(0.5),
        upper_difference=q(0.975),
        probability_difference_below_zero=float(cdf(0)),
    )


def ruip_contrast(post, active, active_var, control_summary):
    # Integrate F_A(d+c) against the normalized wheel posterior for C.
    scale, origin, grid = post._scale, post._origin, post._fit
    a_sd = math.sqrt(active_var)

    def cdf(d):
        return float(
            grid._moment(lambda x: ndtr((d - active + origin + scale * x) / a_sd))
        )

    mean = active - control_summary["mean"]
    sd = math.sqrt(active_var + control_summary["sd"] ** 2)
    diff = contrast(cdf, mean, sd)
    # Independent direction of integration: integrate 1-F_C(a-d) against A.
    points = [
        diff["lower_difference"],
        diff["median_difference"],
        diff["upper_difference"],
        0.0,
    ]
    expected = np.array([0.025, 0.5, 0.975, diff["probability_difference_below_zero"]])
    for order in (48, 96, 192, 384):
        nodes, weights = roots_hermitenorm(order)
        weights = weights / math.sqrt(2 * math.pi)
        a = active + a_sd * nodes
        values = [
            weights @ np.array([1 - grid.cdf((v - d - origin) / scale) for v in a])
            for d in points
        ]
        error = float(np.max(np.abs(values - expected)))
        if error < 5e-4:
            return diff, dict(active_hermite_order=order, contrast_cdf_max_error=error)
    raise ArithmeticError(
        f"independent active/control integrations disagree ({error:g})"
    )


def scenario(name, current_var, active, placebo, data, model, priors):
    j = placebo["n_observed"] / current_var
    a, a_var = active["mean_change"], current_var / active["n_observed"]
    y = placebo["mean_change"]
    rows = []
    for method in METHODS:
        if method == "rUIP":
            post = model.update(mean=y, n=placebo["n_observed"], variance=current_var)
            np.testing.assert_allclose(post._actual_information, j, rtol=1e-13)
            summary = post.summary()
            diff, checks = ruip_contrast(post, a, a_var, summary)
        else:
            summary = benchmarks.evaluate(method, dict(data, y=y, j_actual=j))
            if method == "NIP":
                mass, means, variances = (
                    np.array([1.0]),
                    np.array([y]),
                    np.array([1 / j]),
                )
            else:
                mass, means, variances = update_gaussian_mixture(priors[method], y, j)
            # Independent Normal active posterior minus each Normal control component.
            centers = a - means
            sds = np.sqrt(a_var + variances)
            mean = float(mass @ centers)
            sd = math.sqrt(float(mass @ (sds**2 + (centers - mean) ** 2)))
            np.testing.assert_allclose(
                [mean, sd],
                [a - summary["mean"], math.sqrt(a_var + summary["sd"] ** 2)],
                rtol=1e-8,
                atol=1e-10,
            )
            diff = contrast(lambda d: float(mass @ ndtr((d - centers) / sds)), mean, sd)
        rows.append(
            dict(
                method=method,
                control_mean=summary["mean"],
                control_sd=summary["sd"],
                control_lower=summary["lower"],
                control_upper=summary["upper"],
                **diff,
            )
        )
    nip_width = rows[0]["upper_difference"] - rows[0]["lower_difference"]
    for row in rows:
        row["width_reduction_fraction_npi"] = (
            1 - (row["upper_difference"] - row["lower_difference"]) / nip_width
        )
    w = gaussian_weights(post._history_fit, j, y)
    gap = abs(w["reconstructed_mean"] - rows[-1]["control_mean"]) * math.sqrt(j)
    if not w["qualified"] or gap > 0.005:
        raise ArithmeticError(
            f"control posterior mean reconstruction failed ({gap:g} SE)"
        )
    return dict(
        analysis=name,
        current_working_variance=current_var,
        current_placebo_information=j,
        active_posterior_mean=a,
        active_posterior_variance=a_var,
        methods=rows,
        ruip_diagnostics=dict(
            W_k=float(w["source_weights"][0]),
            W_total=w["aggregate_weight"],
            strict_upper_bound=w["strict_upper_bound"],
            posterior_local_slab_probability=float(
                post.borrowing_summary()["local_slab_probability"][0]
            ),
        ),
        numerical_checks=dict(
            **checks,
            ruip_grid=post.numerical_checks,
            weight_refinement=w["weight_refinement"],
            mean_reconstruction_error_current_se=gap,
        ),
    )


def analyze(manifest, backend="auto"):
    if ruip.__version__ != "0.3.0":
        raise RuntimeError("the locked ruip 0.3.0 wheel is required")
    source, current = manifest["source"], manifest["current"]
    source_id, current_id = source["trial_id"], current["trial_id"]
    if (
        not all(isinstance(v, str) and v.strip() for v in (source_id, current_id))
        or source_id.strip().casefold() == current_id.strip().casefold()
    ):
        raise ValueError("distinct source and target trials are required")
    source, active, placebo = (
        arm(source),
        arm(current["active"]),
        arm(current["placebo"]),
    )
    n_d = count(manifest["n_D"], "n_D")
    if n_d != placebo["n_randomized"]:
        raise ValueError(
            "n_D must equal the baseline randomized placebo subgroup count"
        )
    external = float(manifest["external_working_sd"])
    if not 0 < external < math.inf or external != source["sd"]:
        raise ValueError("the frozen external working SD is the historical placebo SD")
    n = source["n_observed"]
    j_hist = n / source["sd"] ** 2
    design = DesignInformation(n_d, manifest["design_provenance"])
    model = RUIP("normal", backend=backend).fit_history(
        n=[n], means=[source["mean_change"]], variance=source["sd"] ** 2, design=design
    )
    np.testing.assert_allclose(
        model.design.reference_information, n_d / source["sd"] ** 2, rtol=1e-13
    )
    data = dict(
        endpoint="normal",
        h=np.array([source["mean_change"]]),
        info=np.array([j_hist]),
        n_hist=np.array([n]),
        n_current=n_d,
    )
    priors = {method: benchmarks._components(method, data) for method in METHODS[1:-1]}
    pooled = sum((r["n_observed"] - 1) * r["sd"] ** 2 for r in (active, placebo)) / (
        active["n_observed"] + placebo["n_observed"] - 2
    )
    analyses = [
        scenario(name, v, active, placebo, data, model, priors)
        for name, v in (
            ("external_working_sd", external**2),
            ("pooled_current_sd", pooled),
        )
    ]
    return dict(
        n_D=n_d,
        design_provenance=design.provenance,
        source=dict(trial_id=source_id, information=j_hist, **source),
        current=dict(trial_id=current_id, active=active, placebo=placebo),
        history_fingerprint=model.history_fingerprint(),
        reference_precision=model.design.reference_information,
        analyses=analyses,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("auto", "c", "python"), default="auto")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("input and output paths must be distinct")
    raw = args.input.read_bytes()
    result = analyze(json.loads(raw), backend=args.backend)
    result["input_sha256"] = hashlib.sha256(raw).hexdigest()
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
