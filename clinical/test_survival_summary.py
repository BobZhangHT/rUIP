"""Synthetic K=1 and K=2 regressions for the adjusted log-HR CLI."""

import hashlib
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from run_survival_summary import analyze
from scipy.special import ndtr, ndtri


def fixture(k):
    def row(index, hr, se, **sizes):
        half_width = ndtri(0.975) * se
        return dict(
            trial_id=f"synthetic-{index}",
            cohort_ids=[f"cohort-{index}"],
            hr=hr,
            lower=round(hr * math.exp(-half_width), 3),
            upper=round(hr * math.exp(half_width), 3),
            **sizes,
        )

    return dict(
        n_D=470,
        design_provenance="Synthetic two-arm protocol",
        current=row(0, 0.84, 0.26, n_analysis=509),
        sources=[
            row(1, 0.68, 0.39, n_enrolled=497),
            row(2, 1.17, 0.48, n_enrolled=189),
        ][:k],
    )


@pytest.mark.parametrize("k", [1, 2])
def test_frozen_cli(tmp_path, k):
    manifest = fixture(k)
    source, output = tmp_path / "synthetic.json", tmp_path / "result.json"
    source.write_text(json.dumps(manifest), encoding="utf-8")
    subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("run_survival_summary.py")),
            "--input",
            str(source),
            "--output",
            str(output),
        ],
        check=True,
    )
    result = json.loads(output.read_bytes())
    assert result["input_sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert [r["method"] for r in result["methods"]] == [
        "NIP",
        "PP",
        "CP",
        "rMAP",
        "UIP",
        "rUIP",
    ]
    nip = result["methods"][0]
    current = manifest["current"]
    y = math.log(current["hr"])
    se = math.log(current["upper"] / current["lower"]) / (2 * ndtri(0.975))
    assert nip["mean_log_hr"] == pytest.approx(y)
    assert nip["sd_log_hr"] == pytest.approx(se)
    assert nip["probability_hr_below_one"] == pytest.approx(ndtr(-y / se))
    assert nip["width_reduction_fraction_log_hr"] == 0
    assert nip["median_hr"] == pytest.approx(current["hr"])
    units = [1 / (s["n_enrolled"] * s["se_log_hr"] ** 2) for s in result["sources"]]
    assert result["reference_precision"] == pytest.approx(
        manifest["n_D"] * sum(units) / k
    )
    assert result["reference_precision"] != pytest.approx(1 / se**2)
    for row in result["methods"]:
        assert row["lower_hr"] < row["median_hr"] < row["upper_hr"]
        assert 0 < row["probability_hr_below_one"] < 1
        assert row["width_reduction_fraction_log_hr"] == pytest.approx(
            1 - math.log(row["upper_hr"] / row["lower_hr"]) / (2 * ndtri(0.975) * se)
        )
    diagnostics = result["ruip_diagnostics"]
    assert len(diagnostics["per_source"]) == k
    assert sum(s["W_k"] for s in diagnostics["per_source"]) == pytest.approx(
        diagnostics["W_total"]
    )
    assert diagnostics["W_total"] < diagnostics["strict_upper_bound"]
    assert all(
        0 <= s["posterior_local_slab_probability"] <= 1
        for s in diagnostics["per_source"]
    )


def test_overlap_and_pooled_rows():
    manifest = fixture(2)
    manifest["sources"][0]["cohort_ids"] = manifest["current"]["cohort_ids"]
    with pytest.raises(ValueError, match="overlapping"):
        analyze(manifest)
    manifest["sources"][0]["cohort_ids"] = ["cohort-0", "cohort-2"]
    with pytest.raises(ValueError, match="exactly one"):
        analyze(manifest)


@pytest.mark.parametrize("k", [1, 2])
def test_comparator_quadrature_refinement(k, monkeypatch):
    """Double frozen comparator quadratures only in this synthetic audit."""
    from development.gatea import bench
    from development.gatea_resolution import comparators
    from run_survival_summary import benchmarks, transform

    manifest = fixture(k)
    rows = [transform(r, "n_enrolled") for r in manifest["sources"]]
    current = transform(manifest["current"], "n_analysis")
    data = dict(
        endpoint="normal",
        h=np.array([r["log_hr"] for r in rows]),
        info=np.array([r["precision_log_hr"] for r in rows]),
        n_hist=np.array([r["n_enrolled"] for r in rows]),
        n_current=manifest["n_D"],
        y=current["log_hr"],
        j_actual=current["precision_log_hr"],
    )
    methods = ("PP", "CP", "rMAP", "UIP")
    original = {name: benchmarks.evaluate(name, data) for name in methods}
    for module, name in [
        (bench, "PP_GL_ORDER"),
        (bench, "CP_ORDER"),
        (comparators, "RMAP_TAU_ORDER"),
    ]:
        monkeypatch.setattr(module, name, 2 * getattr(module, name))
    monkeypatch.setattr(bench, "UIP_QMC_POWER", bench.UIP_QMC_POWER + 1)
    for name in methods:
        refined = benchmarks.evaluate(name, data)
        for field, initial in original[name].items():
            assert abs(refined[field] - initial) / current["se_log_hr"] < 5e-4
