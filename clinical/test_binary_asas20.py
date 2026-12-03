"""Synthetic K=2 audits for the full- and restricted-roster ASAS20 runner."""

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from run_binary_asas20 import analyze, benchmarks, control_nodes
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import betainc, expit, logit
from scipy.stats import beta


def fixture(restricted=False):
    # Synthetic data only. Restrict all four arms for the second fixture.
    sizes = [(43, 77), (17, 45), (13, 37), (25, 56)]
    if restricted:
        sizes = [(30, 54), (10, 31), (9, 24), (17, 40)]
    arms = [dict(events=x, n=n) for x, n in sizes]
    return dict(
        n_D=31 if restricted else 41,
        design_provenance="Synthetic test design",
        current=dict(trial_id="fixture-0", active=arms[0], placebo=arms[1]),
        sources=[
            dict(trial_id=f"fixture-{i}", **arm) for i, arm in enumerate(arms[2:], 1)
        ],
    )


@pytest.mark.parametrize("restricted", [False, True])
def test_synthetic_roster(tmp_path, restricted):
    manifest = fixture(restricted)
    inputs, output = tmp_path / "input.json", tmp_path / "output.json"
    inputs.write_text(json.dumps(manifest), encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("run_binary_asas20.py")),
            "--input",
            str(inputs),
            "--output",
            str(output),
        ],
        check=True,
    )
    result = json.loads(output.read_bytes())
    assert result["input_sha256"] == hashlib.sha256(inputs.read_bytes()).hexdigest()
    assert [r["method"] for r in result["methods"]] == [
        "NIP",
        "PP",
        "CP",
        "rMAP",
        "UIP",
        "rUIP",
    ]
    assert result["n_D"] == manifest["n_D"]
    assert result["current"] == manifest["current"]
    assert result["active_probability_beta_shapes"] == [
        manifest["current"]["active"]["events"],
        manifest["current"]["active"]["n"] - manifest["current"]["active"]["events"],
    ]
    units = []
    for old, new in zip(manifest["sources"], result["sources"], strict=True):
        assert new["n"] == old["n"] and new["events"] == old["events"]
        p = (old["events"] + 0.5) / (old["n"] + 1)
        units.append(p * (1 - p))
    assert result["reference_precision"] == pytest.approx(
        manifest["n_D"] * sum(units) / 2
    )

    # Independent adaptive integration over the ACTIVE probability, reversing
    # the conditioning direction used by the production contrast routine.
    active, control = manifest["current"]["active"], manifest["current"]["placebo"]
    a, b = active["events"], active["n"] - active["events"]
    c, d = control["events"], control["n"] - control["events"]

    def survival(delta):
        def f(u):
            return beta.pdf(u, a, b) * betainc(c, d, expit(logit(u) - delta))

        return quad(f, 0, 1, epsabs=1e-11, epsrel=1e-11)[0]

    nip = result["methods"][0]
    for key, prob in (
        ("lower_log_or", 0.025),
        ("median_log_or", 0.5),
        ("upper_log_or", 0.975),
    ):
        exact = brentq(lambda delta: survival(delta) - (1 - prob), -8, 8)
        assert nip[key] == pytest.approx(exact, abs=2e-8)
    assert nip["probability_or_above_one"] == pytest.approx(survival(0), abs=2e-9)
    for row in result["methods"]:
        assert row["lower_or"] < row["median_or"] < row["upper_or"]
        assert 0 < row["probability_or_above_one"] < 1
        assert row["width_reduction_fraction_log_or"] == pytest.approx(
            1
            - math.log(row["upper_or"] / row["lower_or"])
            / math.log(nip["upper_or"] / nip["lower_or"])
        )
    diagnostics = result["ruip_diagnostics"]
    assert set(diagnostics) == {"per_source"}
    assert [r["trial_id"] for r in diagnostics["per_source"]] == [
        "fixture-1",
        "fixture-2",
    ]
    assert all(
        0 <= r["posterior_local_slab_probability"] <= 1
        for r in diagnostics["per_source"]
    )


def test_refuse_improper_flat_current_reference():
    manifest = fixture()
    manifest["current"]["active"]["events"] = 0
    with pytest.raises(ValueError, match="interior"):
        analyze(manifest)


def test_frozen_comparator_control_moments():
    manifest = fixture()
    p = np.array(
        [(row["events"] + 0.5) / (row["n"] + 1) for row in manifest["sources"]]
    )
    ns = np.array([row["n"] for row in manifest["sources"]])
    data = dict(
        endpoint="binomial",
        h=logit(p),
        info=ns * p * (1 - p),
        n_hist=ns,
        n_current=manifest["n_D"],
        current=manifest["current"]["placebo"],
    )
    for method in ("PP", "CP", "rMAP", "UIP"):
        reference = benchmarks.evaluate(method, data)
        eta, mass, _ = control_nodes(method, data, None, 64)
        mean = mass @ eta
        sd = np.sqrt(mass @ (eta - mean) ** 2)
        assert abs(mean - reference["mean"]) / sd < 5e-4
        assert abs(sd - reference["sd"]) / sd < 5e-4
