"""Synthetic checks for observed-case NPI contrasts and the SD sensitivity."""

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from run_continuous_npi import analyze
from scipy.special import ndtr, ndtri


def fixture():
    def row(n, observed, mean, sd):
        return dict(n_randomized=n, n_observed=observed, mean_change=mean, sd=sd)

    return dict(
        n_D=83,
        design_provenance="Simulated baseline subgroup",
        external_working_sd=13.2,
        source=dict(trial_id="Synthetic history", **row(133, 108, 2.4, 13.2)),
        current=dict(
            trial_id="Synthetic target",
            placebo=row(83, 70, -1.1, 8.8),
            active=row(152, 137, -0.6, 10.6),
        ),
    )


def test_complete_cli(tmp_path):
    manifest = fixture()
    source, output = tmp_path / "input.json", tmp_path / "results.json"
    source.write_text(json.dumps(manifest), encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("run_continuous_npi.py")),
            "--input",
            str(source),
            "--output",
            str(output),
        ],
        check=True,
    )
    result = json.loads(output.read_bytes())
    assert result["input_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert result["reference_precision"] == pytest.approx(83 / 13.2**2)
    assert result["source"]["information"] == pytest.approx(108 / 13.2**2)
    assert [r["analysis"] for r in result["analyses"]] == [
        "external_working_sd",
        "pooled_current_sd",
    ]
    for case, var in zip(
        result["analyses"], [13.2**2, (69 * 8.8**2 + 136 * 10.6**2) / 205], strict=True
    ):
        assert case["current_working_variance"] == pytest.approx(var)
        assert [r["method"] for r in case["methods"]] == [
            "NIP",
            "PP",
            "CP",
            "rMAP",
            "UIP",
            "rUIP",
        ]
        nip = case["methods"][0]
        sd = math.sqrt(var * (1 / 70 + 1 / 137))
        assert nip["mean_difference"] == pytest.approx(0.5)
        assert nip["median_difference"] == pytest.approx(0.5)
        assert nip["lower_difference"] == pytest.approx(0.5 + ndtri(0.025) * sd)
        assert nip["upper_difference"] == pytest.approx(0.5 + ndtri(0.975) * sd)
        assert nip["probability_difference_below_zero"] == pytest.approx(
            ndtr(-0.5 / sd)
        )
        w = case["ruip_diagnostics"]["W_k"]
        assert w == pytest.approx(case["ruip_diagnostics"]["W_total"])
        for row in case["methods"]:
            assert row["mean_difference"] == pytest.approx(-0.6 - row["control_mean"])
            assert (
                row["lower_difference"]
                < row["median_difference"]
                < row["upper_difference"]
            )
            width = row["upper_difference"] - row["lower_difference"]
            assert row["width_reduction_fraction_npi"] == pytest.approx(
                1 - width / (2 * ndtri(0.975) * sd)
            )
            assert 0 < row["probability_difference_below_zero"] < 1
        assert case["numerical_checks"]["contrast_cdf_max_error"] < 0.0005


def test_common_priors_and_likelihood_only_sensitivity():
    m = fixture()
    original = analyze(m)
    m["current"]["placebo"]["sd"] *= 1.3
    changed = analyze(m)
    assert changed["history_fingerprint"] == original["history_fingerprint"]
    assert changed["analyses"][0] == original["analyses"][0]
    assert (
        changed["analyses"][1]["current_working_variance"]
        != original["analyses"][1]["current_working_variance"]
    )
    m["current"]["active"]["mean_change"] += 3
    moved = analyze(m)
    for old, new in zip(changed["analyses"], moved["analyses"], strict=True):
        assert old["ruip_diagnostics"] == new["ruip_diagnostics"]
        for a, b in zip(old["methods"], new["methods"], strict=True):
            assert a["control_mean"] == b["control_mean"]
            np.testing.assert_allclose(
                [
                    b[s] - a[s]
                    for s in (
                        "mean_difference",
                        "median_difference",
                        "lower_difference",
                        "upper_difference",
                    )
                ],
                3,
            )


def test_design_and_independence():
    m = fixture()
    m["n_D"] = m["current"]["placebo"]["n_observed"]
    with pytest.raises(ValueError, match="baseline randomized"):
        analyze(m)
    m = fixture()
    m["current"]["trial_id"] = m["source"]["trial_id"]
    with pytest.raises(ValueError, match="distinct"):
        analyze(m)
