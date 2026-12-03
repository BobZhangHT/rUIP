"""Run bounded synthetic integration checks and measure complete per-fit cost."""

from __future__ import annotations

import argparse
import json
import os
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import scipy
from scipy.special import expit

from ruip import RUIP


def survival_data(rng, n, log_hr, followup):
    treatment = np.arange(n) % 2
    event_time = rng.exponential(1 / (0.20 * np.exp(log_hr * treatment)))
    censor = rng.uniform(followup / 2, followup, size=n)
    return dict(
        time=np.minimum(event_time, censor),
        event=event_time <= censor,
        treatment=treatment,
    )


def trial(rng, family):
    if family == "normal":
        truth = 0.0
        n = np.array([120, 80, 50])
        means = rng.normal([0.2, 0.2, 0.65], 1 / np.sqrt(n))
        history = dict(means=means, n=n, variance=1.0)
        data = dict(mean=rng.normal(0, 0.1), n=100, variance=1.0)
    elif family == "binomial":
        truth = -0.4
        n = np.array([500, 333, 208])
        history = dict(
            events=rng.binomial(n, expit(truth + np.array([0.2, 0.2, 0.65]))),
            n=n,
        )
        data = dict(events=rng.binomial(417, expit(truth)), n=417)
    else:
        truth = -0.25
        summaries = [
            RUIP.cox_history_summary(**survival_data(rng, n, truth + d, 3.0))
            for n, d in zip([230, 170, 125], [0.2, 0.2, 0.65], strict=True)
        ]
        h, j, n = np.asarray(summaries).T
        history = dict(h=h, J=j, n=n)
        data = survival_data(rng, 330, truth, 3.0)
    return history, data, truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--replicates", type=int, default=12, choices=range(1, 33), metavar="1..32"
    )
    parser.add_argument("--backend", choices=("auto", "c", "python"), default="auto")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    base_seed = 2026120101
    results = dict(
        purpose="bounded synthetic smoke and timing only",
        seed=base_seed,
        environment=dict(
            python=platform.python_version(),
            numpy=np.__version__,
            scipy=scipy.__version__,
            platform=platform.platform(),
            machine=platform.machine(),
            logical_cpu_count=os.cpu_count(),
        ),
        requested_backend=args.backend,
        rows=[],
        summaries={},
    )
    streams = np.random.SeedSequence(base_seed).spawn(3)
    for family, seed in zip(("normal", "binomial", "cox"), streams, strict=True):
        rng = np.random.Generator(np.random.Philox(seed))
        rows = []
        for rep in range(args.replicates):
            row = dict(family=family, replicate=rep + 1)
            start = perf_counter()
            try:
                history, data, theta = trial(rng, family)
                row["truth"] = theta
                setup = perf_counter()
                model = RUIP(family, backend=args.backend).fit_history(**history)
                fit = perf_counter()
                posterior = model.update(**data)
                row.update(posterior.summary())
                row.update(posterior.numerical_checks)
                borrow = posterior.borrowing_summary()
                row["local_slab_probability"] = borrow[
                    "local_slab_probability"
                ].tolist()
                row["mean_shared_discrepancy"] = borrow["mean_shared_discrepancy"]
                row["J_ref"] = model.design.reference_information
                values = posterior.sample(32, random_state=rep)
                assert np.all(np.isfinite(values))
                row["history_fit_seconds"] = fit - setup
                row["status"] = "PASS"
            except (AssertionError, ArithmeticError, ValueError, RuntimeError) as error:
                row.update(status="FAIL", error=f"{type(error).__name__}: {error}")
            row["total_seconds"] = perf_counter() - start
            rows.append(row)
        results["rows"].extend(rows)
        passed = [r for r in rows if r["status"] == "PASS"]
        durations = [r["total_seconds"] for r in rows]
        results["summaries"][family] = {
            "attempted": len(rows),
            "passed": len(passed),
            "failed": len(rows) - len(passed),
            "median_seconds": float(np.median(durations)),
            "p90_seconds": float(np.quantile(durations, 0.90)),
            "observed_backend": sorted({r["backend"] for r in passed}),
            "maximum_required_refinement": max(
                (r["refinement_level"] for r in passed), default=None
            ),
        }
    data = json.dumps(results, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(data, encoding="utf-8")
        print(json.dumps(results["summaries"], indent=2))
    else:
        print(data)
    raise SystemExit(any(m["failed"] for m in results["summaries"].values()))


if __name__ == "__main__":
    main()
