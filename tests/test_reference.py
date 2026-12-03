"""Independent references for the frozen SB-U0R scalar construction.

Reference calculations use adaptive integration and explicit configuration
enumeration. They never import a production density or quadrature helper.
"""

import sys
from functools import lru_cache
from itertools import product
from math import comb, exp, log, pi, sqrt

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import logsumexp
from scipy.stats import norm, t

from ruip import RUIP, DesignInformation
from ruip.numerics import local_evidence, slab_density, transport_cdf


def _transport_cdf_reference(x, scale):
    if x == 0:
        return 0.5
    return (
        quad(
            lambda a: t.cdf(x / a, 3), 0, scale, epsabs=2e-12, epsrel=2e-12, limit=250
        )[0]
        / scale
    )


@pytest.mark.parametrize("scale", [0.2, 1.0, 4.0])
def test_transport_cdf_against_uniform_student_integration(scale):
    x = scale * np.array([-100.0, -3.0, -0.02, 0.0, 0.02, 3.0, 100.0])
    reference = [_transport_cdf_reference(v, scale) for v in x]
    np.testing.assert_allclose(
        transport_cdf(x, scale), reference, rtol=2e-9, atol=3e-11
    )


def test_transport_cdf_extreme_arguments():
    x = np.array(
        [
            -np.inf,
            -1e200,
            -1e-160,
            -1e-200,
            -5e-324,
            0.0,
            5e-324,
            1e-200,
            1e-160,
            1e200,
            np.inf,
        ]
    )
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        actual = np.asarray(transport_cdf(x, 1.0))
    assert np.all(np.isfinite(actual))
    assert np.all(np.diff(actual) >= 0)
    np.testing.assert_array_equal(actual[[0, 1, -2, -1]], [0, 0, 1, 1])
    np.testing.assert_array_equal(actual[2:-2], np.full(7, 0.5))


@pytest.mark.parametrize("sd,scale", [(0.2, 1.0), (1.5, 0.3)])
def test_slab_against_direct_normal_student_convolution(sd, scale):
    x = np.array([-4.0, -0.25, 0.0, 0.5, 5.0])
    expected = [
        quad(
            lambda z: norm.pdf(z) * t.pdf((v - sd * z) / scale, 3) / scale,
            -12,
            12,
            epsabs=2e-12,
            epsrel=2e-11,
            limit=250,
        )[0]
        for v in x
    ]
    np.testing.assert_allclose(
        slab_density(x, sd, scale), expected, rtol=2e-5, atol=2e-8
    )


def _enumerate_local(log_spike, log_slab):
    k = len(log_spike)
    states = np.array(list(product((0, 1), repeat=k)), dtype=bool)
    terms = np.array(
        [
            np.where(z, log_slab, log_spike).sum()
            - log(k + 1)
            - log(comb(k, int(z.sum())))
            for z in states
        ]
    )
    return logsumexp(terms), np.array(
        [logsumexp(terms[states[:, j]]) for j in range(k)]
    )


@pytest.mark.parametrize("backend", ["python", "c"])
@pytest.mark.parametrize("offset", [0.0, -1000.0])
def test_local_evidence_against_all_labeled_configurations(backend, offset):
    spike = (
        np.array(
            [
                [-0.3, -2.0, -0.1, -4.0],
                [-1.0, -0.2, -5.0, -0.1],
                [-3.0, -3.0, -3.0, -3.0],
            ]
        ).T.copy()
        + offset
    )
    slab = (
        np.array(
            [
                [-2.1, -0.2, -3.0, -0.4],
                [-0.1, -3.0, -0.2, -4.0],
                [-3.0, -3.0, -3.0, -3.0],
            ]
        ).T.copy()
        + offset
    )
    enumerated = [
        _enumerate_local(spike[:, i], slab[:, i]) for i in range(spike.shape[1])
    ]
    expected = np.array([value[0] for value in enumerated])
    expected_slab = np.column_stack([value[1] for value in enumerated])
    try:
        actual, actual_slab = local_evidence(spike, slab, backend=backend)
    except RuntimeError as failure:
        message = str(failure).lower()
        policy_block = (
            "application control policy" in message
            or "\u5e94\u7528\u7a0b\u5e8f\u63a7\u5236\u7b56\u7565\u5df2\u963b\u6b62"
            in message
        )
        if (
            backend == "c"
            and sys.platform == "win32"
            and policy_block
            and isinstance(failure.__cause__, ImportError)
        ):
            pytest.skip(
                "Windows application control explicitly blocked the C extension"
            )
        raise
    np.testing.assert_allclose(actual, expected, atol=2e-11, rtol=0)
    np.testing.assert_allclose(actual_slab, expected_slab, atol=2e-11, rtol=0)


def _k1_cf_frequency(w, scale):
    """CF of Z*s*t3 + A*t3, A uniform(0,s), Z Bernoulli(1/2)."""
    z = sqrt(3) * scale * w
    local = 0.5 + 0.5 * (1 + z) * exp(-z)
    if z < 1e-3:
        # Integral_0^1 (1+z*a)*exp(-z*a) da, expanded at zero.
        glob = 1 - z * z / 6 + z**3 / 12 - z**4 / 40 + z**5 / 180
    else:
        glob = (2 - (2 + z) * exp(-z)) / z
    return local * glob


def _k1_normal_reference(h, j_hist, n_hist, j_ref, y, j_current, *, moments_only=False):
    """Fourier inversion with closed-form t3 characteristic functions.

    Historical normalization is exactly one when K=1. Gaussian historical
    error and reference smoothing combine to v0; the two t components are
    integrated analytically in their characteristic functions.
    """
    scale = sqrt(n_hist / j_hist)
    v0 = 1 / j_hist + 1 / j_ref
    v = 1 / j_current
    vt = v0 + v
    delta = y - h
    cut = 13 / sqrt(vt)

    def transform(order):
        def f(w):
            envelope = exp(-0.5 * vt * w * w) * _k1_cf_frequency(w, scale)
            multiplier = (1, -w, -w * w)[order]
            return envelope * multiplier / pi

        return quad(
            f,
            0,
            cut,
            weight="sin" if order == 1 else "cos",
            wvar=delta,
            epsabs=2e-14,
            epsrel=2e-11,
            limit=250,
        )[0]

    evidence, derivative, second = [transform(i) for i in range(3)]
    mean = y + v * derivative / evidence
    variance = v + v * v * (second / evidence - (derivative / evidence) ** 2)

    def global_numerator(w):
        z = sqrt(3) * scale * w
        local = 0.5 + 0.5 * (1 + z) * exp(-z)
        if z < 1e-3:
            glob = 1 - z * z / 6 + z**3 / 12 - z**4 / 40 + z**5 / 180
            dg_dz = -z / 3 + z * z / 4 - z**3 / 10 + z**4 / 36 - z**5 / 168
        else:
            glob = (2 - (2 + z) * exp(-z)) / z
            dg_dz = ((z * z + 2 * z + 2) * exp(-z) - 2) / (z * z)
        # R=theta-h=L-G, hence the G-weighted Fourier transform is
        # i*phi_G'(w)*phi_L(w), giving this signed sine integral.
        dg_dw = sqrt(3) * scale * dg_dz - w * glob / j_ref
        return exp(-0.5 * vt * w * w) * local * dg_dw / pi

    global_mean = (
        quad(
            global_numerator,
            0,
            cut,
            weight="sin",
            wvar=delta,
            epsabs=2e-14,
            epsrel=2e-11,
            limit=250,
        )[0]
        / evidence
    )

    def slab_numerator(w):
        z = sqrt(3) * scale * w
        total_local = 0.5 + 0.5 * (1 + z) * exp(-z)
        slab_cf = _k1_cf_frequency(w, scale) / total_local * 0.5 * (1 + z) * exp(-z)
        return exp(-0.5 * vt * w * w) * slab_cf / pi

    slab_probability = (
        quad(
            slab_numerator,
            0,
            cut,
            weight="cos",
            wvar=delta,
            epsabs=2e-14,
            epsrel=2e-11,
            limit=250,
        )[0]
        / evidence
    )
    if moments_only:
        return dict(
            mean=mean,
            sd=sqrt(variance),
            mean_shared_discrepancy=global_mean,
            local_slab_probability=slab_probability,
        )

    def prior(theta):
        return quad(
            lambda w: (
                exp(-0.5 * v0 * w * w)
                * _k1_cf_frequency(w, scale)
                * np.cos((theta - h) * w)
                / pi
            ),
            0,
            13 / sqrt(v0),
            epsabs=3e-12,
            epsrel=2e-11,
            limit=250,
        )[0]

    def cdf(theta):
        # Beyond 12 current-likelihood SD the omitted Gaussian mass is <4e-33.
        lo = y - 12 * sqrt(v)
        if theta <= lo:
            return 0.0
        return quad(
            lambda u: prior(u) * norm.pdf(u, y, sqrt(v)) / evidence,
            lo,
            theta,
            epsabs=3e-10,
            epsrel=2e-9,
            limit=250,
        )[0]

    bracket = (y - 10 * sqrt(v), y + 10 * sqrt(v))
    quantiles = [
        brentq(lambda u: cdf(u) - p, *bracket, xtol=2e-9) for p in (0.025, 0.5, 0.975)
    ]
    return dict(
        mean=mean,
        sd=sqrt(variance),
        lower=quantiles[0],
        median=quantiles[1],
        upper=quantiles[2],
        probability_above=1 - cdf(0),
        mean_shared_discrepancy=global_mean,
        local_slab_probability=slab_probability,
    )


@pytest.mark.parametrize("y,n_current", [(0.0, 12), (0.65, 30), (-1.2, 8)])
def test_k1_normal_posterior_against_fourier_adaptive_reference(y, n_current):
    h, n_hist, n_plan = 0.2, 20, 12
    model = RUIP("normal").fit_history(
        means=[h], n=[n_hist], variance=1.0, design=DesignInformation(n_plan)
    )
    result = model.update(mean=y, n=n_current, variance=1.0)
    actual = result.summary()
    expected = _k1_normal_reference(h, n_hist, n_hist, n_plan, y, n_current)
    for key in ("mean", "sd", "lower", "median", "upper", "probability_above"):
        assert actual[key] == pytest.approx(expected[key], abs=7e-4), key
    borrowing = result.borrowing_summary()
    assert borrowing["mean_shared_discrepancy"] == pytest.approx(
        expected["mean_shared_discrepancy"], abs=3e-4
    )
    np.testing.assert_allclose(
        borrowing["local_slab_probability"],
        [expected["local_slab_probability"]],
        atol=3e-4,
    )


def test_k1_constant_likelihood_retains_exact_prior_second_moment():
    # Var(U)=0.5*3*s^2; Var(A*T3)=s^2, with s=1 here.
    model = RUIP("custom", backend="python").fit_history(
        h=[0.2], J=[20], n=[20], design=DesignInformation(12)
    )
    result = model.update(log_likelihood=lambda theta: np.zeros_like(theta))
    summary = result.summary()
    assert summary["mean"] == pytest.approx(0.2, abs=1e-8)
    assert summary["sd"] == pytest.approx(sqrt(2.5 + 1 / 20 + 1 / 12), abs=2e-3)
    borrowing = result.borrowing_summary()
    assert borrowing["mean_shared_discrepancy"] == pytest.approx(0, abs=1e-8)
    np.testing.assert_allclose(borrowing["local_slab_probability"], [0.5], atol=2e-4)


@pytest.mark.parametrize("y", [-100.0, -35.0, 35.0, 100.0])
def test_k1_global_discrepancy_in_conflict_against_fourier_reference(y):
    expected = _k1_normal_reference(0.2, 20, 20, 12, y, 12, moments_only=True)
    fit = RUIP("normal", backend="python").fit_history(
        means=[0.2], n=[20], variance=1.0, design=DesignInformation(12)
    )
    result = fit.update(mean=y, n=12)
    actual = result.borrowing_summary()
    assert actual["mean_shared_discrepancy"] == pytest.approx(
        expected["mean_shared_discrepancy"], abs=3e-4
    )
    np.testing.assert_allclose(
        actual["local_slab_probability"],
        [expected["local_slab_probability"]],
        atol=3e-5,
    )
    assert result.summary()["mean"] == pytest.approx(expected["mean"], abs=3e-5)


def _k1_bounded_likelihood_reference(h, j_hist, n_hist, j_ref, log_likelihood):
    """Adaptive Fourier prior and direct posterior integrals for interior data.

    These fixtures have exponential likelihood decay in both tails; integration
    over [-40,40] loses less than 1e-25 in the slowest likelihood tail.
    """
    scale = sqrt(n_hist / j_hist)
    prior_variance = 1 / j_hist + 1 / j_ref
    cut = 13 / sqrt(prior_variance)
    shift = log_likelihood(0.0)

    @lru_cache(maxsize=None)
    def density(theta):
        prior = quad(
            lambda w: (
                exp(-0.5 * prior_variance * w * w) * _k1_cf_frequency(w, scale) / pi
            ),
            0,
            cut,
            weight="cos",
            wvar=theta - h,
            epsabs=3e-14,
            epsrel=2e-11,
            limit=250,
        )[0]
        return prior * exp(log_likelihood(theta) - shift)

    def integrate(function, upper=40):
        return quad(
            lambda theta: function(theta) * density(theta),
            -40,
            upper,
            epsabs=2e-11,
            epsrel=2e-10,
            limit=250,
        )[0]

    mass = integrate(lambda theta: 1.0)
    mean = integrate(lambda theta: theta) / mass
    variance = integrate(lambda theta: (theta - mean) ** 2) / mass
    quantiles = [
        brentq(lambda q: integrate(lambda theta: 1.0, q) / mass - p, -15, 15, xtol=2e-9)
        for p in (0.025, 0.5, 0.975)
    ]
    return dict(
        mean=mean,
        sd=sqrt(variance),
        lower=quantiles[0],
        median=quantiles[1],
        upper=quantiles[2],
        probability_above=1 - integrate(lambda theta: 1.0, 0) / mass,
    )


def test_binomial_interior_against_direct_fourier_prior_reference():
    # Equal historical counts make h=0, J=5, s=2, and planned J_ref=7.5.
    model = RUIP("binomial", backend="python").fit_history(
        events=[10], n=[20], design=DesignInformation(30)
    )
    result = model.update(events=13, n=30)
    expected = _k1_bounded_likelihood_reference(
        0.0, 5.0, 20.0, 7.5, lambda theta: 13 * theta - 30 * np.logaddexp(0.0, theta)
    )
    for key, value in expected.items():
        assert result.summary()[key] == pytest.approx(value, abs=7e-4), key


def test_cox_interior_against_explicit_risk_product_reference():
    # Four untied failures alternate control/treatment. Their four risk sets
    # contain (control,treated) counts (4,4), (3,4), (3,3), (2,3).
    model = RUIP("cox", backend="python").fit_history(
        h=[0.2], J=[20.0], n=[20], design=DesignInformation(12)
    )
    result = model.update(
        time=np.arange(1, 9),
        event=[1, 1, 1, 1, 0, 0, 0, 0],
        treatment=[0, 1, 0, 1, 0, 1, 0, 1],
    )

    def log_likelihood(theta):
        return 2 * theta - sum(
            log(n0 + n1 * exp(theta)) for n0, n1 in [(4, 4), (3, 4), (3, 3), (2, 3)]
        )

    expected = _k1_bounded_likelihood_reference(0.2, 20.0, 20.0, 12.0, log_likelihood)
    for key, value in expected.items():
        assert result.summary()[key] == pytest.approx(value, abs=7e-4), key


@pytest.mark.parametrize("current_variance", [0.25, 1.0, 4.0])
def test_automatic_reference_gaussian_information_mismatch(current_variance):
    model = RUIP("normal", backend="python").fit_history(
        means=[0.2], n=[20], variance=1.0
    )
    result = model.update(mean=0.65, n=20, variance=current_variance)
    actual_j = 20 / current_variance
    expected = _k1_normal_reference(0.2, 20, 20, 20, 0.65, actual_j, moments_only=True)
    assert model.design.reference_information == 20
    assert model.design.unit_information == 1
    assert model.design.sample_size == 20
    assert model.design.automatic
    assert result.summary()["mean"] == pytest.approx(expected["mean"], abs=3e-4)
    assert result.summary()["sd"] == pytest.approx(expected["sd"], abs=3e-4)
    borrowing = result.borrowing_summary()
    cap = borrowing["gaussian_latent_borrowing_fraction_upper_bound"]
    assert cap == pytest.approx(20 / (20 + actual_j))
    assert (cap <= 0.5) == (actual_j >= 20)
    assert borrowing["mean_shared_discrepancy"] == pytest.approx(
        expected["mean_shared_discrepancy"], abs=3e-4
    )


def test_automatic_median_information_negative_affine_equivariance():
    h = np.array([0.0, 0.4, -0.2, 1.0])
    n = np.array([12, 30, 8, 16])
    variances = np.array([1.0, 4.0, 0.25, 9.0])
    y, variance, current_n = 0.7, 3.0, 20
    shift, slope = 1.7, -2.5
    first = RUIP("normal", backend="python").fit_history(
        means=h, n=n, variance=variances
    )
    fit = first.update(mean=y, n=current_n, variance=variance)
    changed = RUIP("normal", backend="python").fit_history(
        means=shift + slope * h, n=n, variance=slope * slope * variances
    )
    changed_fit = changed.update(
        mean=shift + slope * y, n=current_n, variance=slope * slope * variance
    )
    # For even K, median(1/variance)=0.625, not inverse median variance.
    assert first.design.reference_information == pytest.approx(12.5)
    assert first.transport_scale == pytest.approx(1 / sqrt(0.625))
    assert changed.design.reference_information == pytest.approx(12.5 / slope**2)
    assert changed.transport_scale == pytest.approx(abs(slope) * first.transport_scale)
    before, after = fit.summary(), changed_fit.summary(threshold=shift)
    assert after["mean"] == pytest.approx(shift + slope * before["mean"], abs=4e-4)
    assert after["sd"] == pytest.approx(abs(slope) * before["sd"], abs=4e-4)
    assert after["lower"] == pytest.approx(shift + slope * before["upper"], abs=6e-4)
    assert after["upper"] == pytest.approx(shift + slope * before["lower"], abs=6e-4)
    assert after["probability_above"] == pytest.approx(
        1 - before["probability_above"], abs=3e-4
    )
    np.testing.assert_allclose(
        changed_fit.borrowing_summary()["local_slab_probability"],
        fit.borrowing_summary()["local_slab_probability"],
        atol=3e-4,
    )
    assert changed_fit.borrowing_summary()["mean_shared_discrepancy"] == pytest.approx(
        slope * fit.borrowing_summary()["mean_shared_discrepancy"], abs=4e-4
    )


def test_automatic_reference_ignores_current_outcomes_and_likelihood_information():
    fingerprints = []
    for y, variance in [(-0.8, 0.25), (0.7, 4.0)]:
        model = RUIP("normal", backend="python").fit_history(
            means=[0.0, 0.4], n=[12, 30], variance=[1.0, 4.0]
        )
        model.update(mean=y, n=20, variance=variance)
        assert model.design.reference_information == pytest.approx(12.5)
        fingerprints.append(model.history_fingerprint())
    assert fingerprints[0] == fingerprints[1]
