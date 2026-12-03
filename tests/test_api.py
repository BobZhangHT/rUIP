"""API checks for endpoint likelihoods, numerical refinement and outcome separation."""

import numpy as np
import pytest
from scipy.special import expit

from ruip import RUIP, DesignInformation
from ruip.model import _CoxLikelihood


def test_affine_and_source_permutation():
    n = np.array([120, 80, 50])
    means = np.array([-0.1, 0.1, 0.9])
    old = (
        RUIP("normal", backend="python")
        .fit_history(
            means=means,
            n=n,
            variance=1.0,
            design=DesignInformation(100),
        )
        .update(mean=0.05, n=130, variance=1.0)
    )
    order = np.array([2, 0, 1])
    shift, slope = 3.0, -2.5
    new = (
        RUIP("normal", backend="python")
        .fit_history(
            means=shift + slope * means[order],
            n=n[order],
            variance=slope**2,
            design=DesignInformation(100),
        )
        .update(mean=shift + slope * 0.05, n=130, variance=slope**2)
    )
    p = np.array([0.025, 0.5, 0.975])
    np.testing.assert_allclose(
        new.quantile(p), shift + slope * old.quantile(1 - p), atol=2e-6
    )
    a, b = old.borrowing_summary(), new.borrowing_summary()
    np.testing.assert_allclose(
        b["local_slab_probability"], a["local_slab_probability"][order], atol=1e-6
    )
    assert b["mean_shared_discrepancy"] == pytest.approx(
        slope * a["mean_shared_discrepancy"], abs=2e-6
    )
    bound = a["gaussian_latent_borrowing_fraction_upper_bound"]
    assert bound == pytest.approx(100 / 230) and bound < 0.5


def test_binary_boundaries_and_prospective_separation():
    model = RUIP("binomial", backend="python").fit_history(
        events=[0, 2, 0], n=[100, 110, 150], design=DesignInformation(20)
    )
    design_before = model.design
    fingerprint = model.history_fingerprint()
    core_prior_before = model._state[1][0].density.copy()
    zero = model.update(events=0, n=20)
    all_events = model.update(events=20, n=20)
    assert model.design == design_before
    assert model.history_fingerprint() == fingerprint
    np.testing.assert_array_equal(model._state[1][0].density, core_prior_before)
    assert zero.summary()["upper"] < 0
    assert all_events.summary()["mean"] > zero.summary()["mean"]
    q = [0.025, 0.5, 0.975]
    np.testing.assert_allclose(
        zero.quantile(q, transform=True), expit(zero.quantile(q))
    )
    draws = zero.sample(1000, random_state=7)
    np.testing.assert_equal(draws, zero.sample(1000, random_state=7))


def test_cox_ties_agree_with_direct_risk_sets():
    t = np.array([1, 1, 2, 3, 3, 4])
    d = np.array([1, 1, 1, 0, 1, 0], dtype=bool)
    z = np.array([1, 0, 0, 1, 1, 0])
    x = np.linspace(-3, 3, 17)
    expected = [
        sum(
            b * z[i] - np.log(np.exp(b * z[t >= t[i]]).sum()) for i in np.flatnonzero(d)
        )
        for b in x
    ]
    direct = _CoxLikelihood(t, d, z)(x)
    np.testing.assert_allclose(direct - direct[0], expected - expected[0], atol=5e-14)
    h, j, n = RUIP.cox_history_summary(t, d, z)
    assert np.isfinite(h) and j > 0 and n == len(t)


def test_separation_and_uninformative_cox_likelihood():
    model = RUIP("cox", backend="python").fit_history(
        h=[-0.2, 0.1, 0],
        J=[9, 12, 8],
        n=[65, 70, 60],
        design=DesignInformation(65),
    )
    x = dict(time=[1, 2, 3, 4], treatment=[1, 1, 0, 0])
    separated = model.update(event=[1, 1, 0, 0], **x)
    assert separated.summary()["mean"] > 0
    assert np.isfinite(separated.summary()["sd"])
    np.testing.assert_allclose(
        separated.quantile([0.025, 0.975], transform=True),
        np.exp(separated.quantile([0.025, 0.975])),
    )
    empty = model.update(event=[0, 0, 0, 0], **x)
    assert abs(empty.summary()["mean"]) < 0.1
    with pytest.raises(ValueError, match="historical Cox"):
        RUIP.cox_history_summary(event=[1, 1, 0, 0], **x)


@pytest.mark.parametrize(
    "scenario", ["low_current_J", "extreme_information", "very_distant_current", "K24"]
)
def test_stress_cases(scenario):
    if scenario == "low_current_J":
        p = (
            RUIP("normal", backend="python")
            .fit_history(
                means=[0, 0.1, 3],
                n=[100, 200, 50],
                variance=1.0,
                design=DesignInformation(5),
            )
            .update(mean=0.5, n=1, variance=2.0)
        )
    elif scenario == "extreme_information":
        p = (
            RUIP("custom", backend="python")
            .fit_history(
                h=[0, 1, 80],
                J=[25, 3, 1e8],
                n=[25, 3, 1e8],
                design=DesignInformation(20),
            )
            .update(
                log_likelihood=lambda x: -10 * (x + 0.1) ** 2,
                location=-0.1,
                width=0.2236,
            )
        )
        assert p.borrowing_summary()["local_slab_probability"][2] > 0.99
    elif scenario == "very_distant_current":
        p = (
            RUIP("normal", backend="python")
            .fit_history(
                means=[0.1, -0.1, 0],
                n=[100, 200, 50],
                variance=1.0,
                design=DesignInformation(100),
            )
            .update(mean=100, n=100)
        )
        assert p.summary()["mean"] == pytest.approx(100, abs=0.001)
    else:
        p = (
            RUIP("normal", backend="python")
            .fit_history(
                means=np.linspace(-0.3, 0.4, 24),
                n=[30] * 24,
                variance=1.0,
                design=DesignInformation(100),
            )
            .update(mean=0.05, n=100)
        )
    assert np.all(np.diff(p.quantile([0.001, 0.025, 0.5, 0.975, 0.999])) > 0)
    assert p.numerical_checks["max_summary_delta_in_posterior_sd"] <= 5e-4


def test_single_source_prior_exact_moments_and_sampling():
    # Independent sum of the history Normal error, a half-weight t3,
    # uniform-scale t3 transport and the planned resolution error.
    model = RUIP("custom", backend="python").fit_history(
        h=[0.1],
        J=[120],
        n=[120],
        design=DesignInformation(80),
    )
    p = model.update(log_likelihood=lambda x: 0.0)
    expected_sd = np.sqrt(1 / 120 + 1 / 80 + 1.5 + 1.0)
    assert p.summary()["sd"] == pytest.approx(expected_sd, rel=6e-4)
    assert p.summary()["mean"] == pytest.approx(0.1, abs=1e-10)
    assert p.borrowing_summary()["local_slab_probability"][0] == pytest.approx(
        0.5, abs=1e-4
    )
    assert p.borrowing_summary()["mean_shared_discrepancy"] == pytest.approx(
        0.0, abs=1e-10
    )
    draw = p.sample(100_000, random_state=2026120102)
    np.testing.assert_allclose(
        np.quantile(draw, [0.025, 0.5, 0.975]),
        p.quantile([0.025, 0.5, 0.975]),
        atol=0.045,
    )


def test_invalid_input_and_likelihood():
    with pytest.raises(ValueError, match="aligned shapes"):
        RUIP("binomial", backend="python").fit_history(
            events=[1], n=[50, 60], design=DesignInformation(20)
        )
    with pytest.raises(ValueError, match="between zero and n"):
        RUIP("binomial", backend="python").fit_history(
            events=[-1], n=[50], design=DesignInformation(20)
        )
    model = RUIP("custom", backend="python").fit_history(
        h=[0],
        J=[50],
        n=[50],
        design=DesignInformation(50),
    )
    with pytest.raises(ValueError, match="log likelihood"):
        model.update(log_likelihood=lambda x: np.nan)


def test_installed_c_and_python_posterior_parity():
    history = dict(events=[12, 15, 10], n=[50, 60, 40], design=DesignInformation(20))
    posts = []
    for backend in ("c", "python"):
        try:
            model = RUIP("binomial", backend=backend)
        except RuntimeError as error:
            if (
                "应用程序控制策略" in str(error)
                or "application control policy" in str(error).lower()
            ):
                pytest.skip(str(error))
            raise
        posts.append(model.fit_history(**history).update(events=6, n=20))
    c, py = posts
    assert c.numerical_checks["backend"] == "c"
    np.testing.assert_allclose(
        c.quantile([0.025, 0.5, 0.975]), py.quantile([0.025, 0.5, 0.975]), atol=1e-12
    )
    for key in ("mean_shared_discrepancy", "local_slab_probability"):
        np.testing.assert_allclose(
            c.borrowing_summary()[key], py.borrowing_summary()[key], atol=1e-12
        )
