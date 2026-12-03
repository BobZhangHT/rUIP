"""Analyze an assessor-frozen roster of independent adjusted HR summaries.

Use the C1 wheel environment. CLI: --input frozen.json --output posterior.json.
Required JSON keys are n_D, design_provenance, sources (one or two trial
rows), and current (one trial row). Each row has trial_id, cohort_ids (one
underlying independent randomization), hr, lower, upper (published 95% CI).
Each source needs n_enrolled, the randomized count in the selected arms.
The target needs n_analysis, the actual denominator for the reported HR.
One invocation uses precisely the supplied roster. Use a second frozen
manifest for the replicate-only sensitivity. Construct no pooled rows.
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
from scipy.special import logsumexp, ndtr, ndtri

import ruip
from ruip import RUIP, DesignInformation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from development.gate_s0 import benchmarks  # noqa: E402
from development.gate_s0.diagnostics import gaussian_weights  # noqa: E402
from development.gate_s1.freeze import METHODS  # noqa: E402

Z = float(ndtri(0.975))


def count(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def transform(row, denominator):
    trial = row["trial_id"]
    cohort = row["cohort_ids"]
    if not isinstance(trial, str) or not trial.strip():
        raise ValueError("trial_id must be a nonempty string")
    if (
        not isinstance(cohort, list)
        or len(cohort) != 1
        or not isinstance(cohort[0], str)
        or not cohort[0].strip()
    ):
        raise ValueError("each row must identify exactly one underlying randomization")
    lower, hr, upper = (float(row[key]) for key in ("lower", "hr", "upper"))
    if not 0 < lower < hr < upper < math.inf:
        raise ValueError("expected positive, ordered finite HR confidence limits")
    log_lower, log_upper = math.log(lower), math.log(upper)
    se = (log_upper - log_lower) / (2 * Z)
    return dict(
        trial_id=trial.strip(),
        cohort_id=cohort[0].strip(),
        **{denominator: count(row[denominator], denominator)},
        hr=hr,
        lower_hr=lower,
        upper_hr=upper,
        log_hr=math.log(hr),
        lower_log_hr=log_lower,
        upper_log_hr=log_upper,
        se_log_hr=se,
        precision_log_hr=1 / se**2,
    )


def mixture_extras(components, y, j, summary):
    """Evaluate the CDF of the conjugate update for the same frozen S1 nodes."""
    means, variances, log_weights = components
    predictive_variance = variances + 1 / j
    log_mass = log_weights - 0.5 * (
        np.log(predictive_variance) + (y - means) ** 2 / predictive_variance
    )
    mass = np.exp(log_mass - logsumexp(log_mass))
    post_variance = 1 / (1 / variances + j)
    post_mean = post_variance * (means / variances + j * y)
    post_sd = np.sqrt(post_variance)

    def cdf(x):
        return float(mass @ ndtr((x - post_mean) / post_sd))

    lower, upper = summary["lower"], summary["upper"]
    mean = float(mass @ post_mean)
    sd = math.sqrt(float(mass @ (post_variance + (post_mean - mean) ** 2)))
    gap = max(
        abs(cdf(lower) - 0.025),
        abs(cdf(upper) - 0.975),
        abs(mean - summary["mean"]) / sd,
        abs(sd - summary["sd"]) / sd,
    )
    if not gap <= 1e-7:
        raise ArithmeticError(f"frozen comparator and mixture CDF disagree ({gap:g})")
    return brentq(lambda x: cdf(x) - 0.5, lower, upper), cdf(0), gap


def format_result(method, summary, median, favorable, nip_width, nip_variance):
    lower, upper = summary["lower"], summary["upper"]
    return dict(
        method=method,
        mean_log_hr=summary["mean"],
        sd_log_hr=summary["sd"],
        median_log_hr=median,
        lower_log_hr=lower,
        upper_log_hr=upper,
        median_hr=math.exp(median),
        lower_hr=math.exp(lower),
        upper_hr=math.exp(upper),
        probability_hr_below_one=favorable,
        width_reduction_fraction_log_hr=1 - (upper - lower) / nip_width,
        variance_reduction_fraction_log_hr=1 - summary["sd"] ** 2 / nip_variance,
    )


def analyze(manifest, backend="auto"):
    if ruip.__version__ != "0.3.0":
        raise RuntimeError("the locked ruip 0.3.0 wheel is required")
    design_n = count(manifest["n_D"], "n_D")
    design = DesignInformation(design_n, manifest["design_provenance"])
    sources = [transform(row, "n_enrolled") for row in manifest["sources"]]
    current = transform(manifest["current"], "n_analysis")
    if len(sources) not in (1, 2):
        raise ValueError("the frozen roster must contain one or two historical trials")
    rows = [*sources, current]
    for key in ("trial_id", "cohort_id"):
        if len({r[key].casefold() for r in rows}) != len(rows):
            raise ValueError(f"overlapping trial or cohort: {key}")

    h = np.array([r["log_hr"] for r in sources])
    j_hist = np.array([r["precision_log_hr"] for r in sources])
    n_hist = np.array([r["n_enrolled"] for r in sources])
    y, j = current["log_hr"], current["precision_log_hr"]
    data = dict(
        endpoint="normal",
        h=h,
        info=j_hist,
        n_hist=n_hist,
        n_current=design_n,
        y=y,
        j_actual=j,
    )
    # The wheel takes per-subject variance. Its Gaussian summary therefore
    # has precision n/(n*SE^2), irrespective of the enrollment denominator.
    historical_fit = RUIP("normal", backend=backend).fit_history(
        n=n_hist, means=h, variance=n_hist / j_hist, design=design
    )
    ref = design_n * np.median(j_hist / n_hist)
    np.testing.assert_allclose(
        historical_fit.design.reference_information, ref, rtol=1e-13
    )
    n_analysis = current["n_analysis"]
    post = historical_fit.update(mean=y, n=n_analysis, variance=n_analysis / j)
    np.testing.assert_allclose(post._actual_information, j, rtol=1e-13)
    np.testing.assert_allclose(post._history_fit.J, j_hist, rtol=1e-13)

    nip = benchmarks.evaluate("NIP", data)
    width, variance = nip["upper"] - nip["lower"], nip["sd"] ** 2
    np.testing.assert_allclose([nip["mean"], variance], [y, 1 / j], rtol=1e-13)
    results = [
        format_result("NIP", nip, y, float(ndtr(-y * math.sqrt(j))), width, variance)
    ]
    errors = {}
    for method in METHODS[1:-1]:
        summary = benchmarks.evaluate(method, data)
        median, probability, gap = mixture_extras(
            benchmarks._components(method, data), y, j, summary
        )
        errors[method] = gap
        results.append(
            format_result(method, summary, median, probability, width, variance)
        )
    summary = post.summary(threshold=0)
    results.append(
        format_result(
            "rUIP",
            summary,
            summary["median"],
            1 - summary["probability_above"],
            width,
            variance,
        )
    )
    borrow = post.borrowing_summary()
    weights = gaussian_weights(post._history_fit, j, y)
    gap = abs(summary["mean"] - weights["reconstructed_mean"]) * math.sqrt(j)
    if not weights["qualified"] or gap > 0.005:
        raise ArithmeticError(f"Gaussian source weights did not reconcile ({gap:g} SE)")
    diagnostics = dict(
        W_total=weights["aggregate_weight"],
        strict_upper_bound=weights["strict_upper_bound"],
        mean_shared_discrepancy_log_hr=borrow["mean_shared_discrepancy"],
        per_source=[
            dict(
                trial_id=s["trial_id"],
                W_k=float(w),
                posterior_local_slab_probability=float(p),
            )
            for s, w, p in zip(
                sources,
                weights["source_weights"],
                borrow["local_slab_probability"],
                strict=True,
            )
        ],
    )
    checks = dict(
        ruip_grid=post.numerical_checks,
        weight_qmc_power=weights["power"],
        weight_refinement=weights["weight_refinement"],
        mean_refinement_current_se=weights["mean_refinement_se"],
        mean_reconstruction_error_current_se=gap,
        comparator_cdf_moment_max_errors=errors,
    )
    return dict(
        n_D=design_n,
        design_provenance=design.provenance,
        current=current,
        sources=sources,
        reference_precision=float(ref),
        history_fingerprint=historical_fit.history_fingerprint(),
        methods=results,
        ruip_diagnostics=diagnostics,
        numerical_checks=checks,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--backend", choices=("auto", "c", "python"), default="auto")
    args = parser.parse_args()
    if args.input.resolve() == args.output.resolve():
        parser.error("input and output must be distinct paths")
    raw = args.input.read_bytes()
    result = analyze(json.loads(raw), backend=args.backend)
    result["input_sha256"] = hashlib.sha256(raw).hexdigest()
    args.output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
