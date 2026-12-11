"""Estimator, manuscript parity, and numerical regression tests for methods.py."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from scipy.integrate import quad, trapezoid
from scipy.special import expit
from scipy.stats import beta, norm
from sklearn.base import BaseEstimator, clone

import methods as m

ESTIMATORS = (
    m.RUIP,
    m.NonInformativePrior,
    m.RMAPPrior,
    m.StudentTRMAPPrior,
    m.CommensuratePrior,
    m.NormalizedPowerPrior,
    m.MEMPrior,
    m.HorseshoePBPrior,
    m.UIPPrior,
)
ROOT = Path(__file__).resolve().parents[1]
COX = {
    "time": [1, 1, 2, 3, 4, 5, 6, 7],
    "event": [1, 1, 1, 1, 0, 1, 0, 0],
    "treatment": [0, 1, 1, 0, 0, 1, 1, 0],
}
N_DESIGN = 10


def data(outcome):
    if outcome == "normal":
        return (
            {"means": [0, 0.1], "n": [20, 25], "variance": 1},
            {"mean": 0.2, "n": N_DESIGN},
            [[0, 20, 20], [0.1, 25, 25]],
            [0.2, N_DESIGN],
        )
    if outcome == "binomial":
        return (
            {"events": [5, 6], "n": [10, 10]},
            {"events": 3, "n": N_DESIGN},
            [[5, 10], [6, 10]],
            [3, N_DESIGN],
        )
    y, J, _ = m.cox_history_summary(**COX)
    return (
        {"h": [-0.4, -0.3], "J": [20, 25], "n": [60, 70]},
        COX,
        [[-0.4, 20, 60], [-0.3, 25, 70]],
        [y, J],
    )


@pytest.mark.parametrize("estimator", ESTIMATORS)
@pytest.mark.parametrize("outcome", ["normal", "binomial", "cox"])
def test_estimator_api(estimator, outcome):
    history, current, history_array, current_array = data(outcome)
    model = estimator()
    assert isinstance(model, BaseEstimator)
    assert model.get_params()["backend"] == "auto"
    settings = {"outcome": outcome, "backend": "python"}
    if estimator is m.UIPPrior:
        settings["n_dirichlet"] = 16
    assert model.set_params(**settings) is model
    replica = clone(model)
    assert replica.get_params(deep=False) == model.get_params(deep=False)
    assert model.fit(m.HistoricalData(**history, n_design=N_DESIGN)) is model
    assert model.n_sources_ == 2
    assert model.n_design_ == N_DESIGN
    assert model.backend_ == "python"
    assert model.prior_grid_.shape == model.prior_density_.shape
    assert np.isfinite(model.prior_ess_) and model.prior_ess_ >= 0
    assert "mean" not in model.summary()
    with pytest.raises(RuntimeError, match="current data"):
        model.predict()

    assert model.fit(history, m.CurrentData(**current), n_design=N_DESIGN) is model
    assert isinstance(model.current_, m.CurrentData)
    assert isinstance(model.posterior_, m.Posterior)
    assert model.diagnostics_["backend"] == "python"
    assert np.isfinite([model.mean_, model.sd_, model.median_, *model.ci_]).all()
    assert model.sd_ > 0
    assert model.ci_[0] < model.median_ < model.ci_[1]
    assert model.predict() == model.summary()["mean"]
    assert model.median_ == model.quantile(0.5)
    np.testing.assert_array_equal(model.ci_, model.quantile([0.025, 0.975]))
    assert model.posterior_prob(model.median_) == pytest.approx(0.5)
    assert model.posterior_prob(model.median_, direction="less") == pytest.approx(0.5)
    first_draw = model.sample(8, random_state=7)
    np.testing.assert_array_equal(first_draw, model.sample(8, random_state=7))
    assert np.any(first_draw != model.sample(8, random_state=8))
    prob = model.two_arm_superiority(0, 5)
    assert 0 < prob < 1
    assert model.two_arm_superiority(0, 5, direction="less") == pytest.approx(1 - prob)

    natural = model.quantile(0.5, transform=True)
    if outcome in ("binomial", "cox"):
        transform = expit if outcome == "binomial" else np.exp
        assert natural == pytest.approx(transform(model.median_))
        assert model.predict(transform=True) == natural
        assert model.summary(transform=True)["median"] == natural
        assert model.posterior_prob(natural, transform=True) == pytest.approx(0.5)
        np.testing.assert_allclose(
            model.sample(8, random_state=7, transform=True), transform(first_draw)
        )
    else:
        assert model.predict(transform=True) == model.mean_

    replica.fit(history_array, current_array, n_design=N_DESIGN)
    np.testing.assert_allclose(model.prior_density_, replica.prior_density_, atol=1e-13)
    if outcome != "cox":
        assert replica.mean_ == pytest.approx(model.mean_, abs=1e-13)
    else:
        # Array inputs specify a Gaussian working update on the log-HR scale.
        assert np.isfinite(replica.mean_)
        assert abs(replica.mean_ - model.mean_) < 0.6

    if estimator is m.RUIP:
        assert 0 < model.global_conflict_prob_ < 1
        assert np.all(
            (0 < model.local_conflict_probs_) & (model.local_conflict_probs_ < 1)
        )
        assert 0 < model.prior_ess_ < model.ess_bound_ < model.ess_bound_uniform_
        assert model.design_variance_ == pytest.approx(
            1 / (N_DESIGN * model.unit_information_)
        )
        assert model.slab_scale_ == pytest.approx(5 * np.sqrt(model.design_variance_))
        assert model.ess_bound_uniform_ == pytest.approx(
            N_DESIGN * (0.5 + 0.5 * 4 / 150)
        )
    model.fit(history_array, n_design=N_DESIGN)
    assert not hasattr(model, "posterior_")
    assert not hasattr(model, "current_")
    assert not hasattr(model, "mean_")


# Reference values recorded from the verified Python implementation in src/ruip.
@pytest.mark.parametrize(
    "n_design, interior_reference",
    [
        (
            20,
            [
                [0.324530119114, 0.757696073235, 0.279024468033],
                [0.092841702259, 0.182664425109, 0.143790862720],
                [0.139459049249, 0.191408620677, 0.090516293507],
                [0.138396549976, 0.152161090163, 0.135431852303],
                [0.105851233668, -0.019984450664, -0.096052963070],
            ],
        ),
        (
            10_000,
            [
                [0.146046896365, 1.883394386027, 0.180370225995],
                [0.086144964311, 0.303824421184, 0.177245035885],
                [0.131996308107, 0.321938466256, 0.085135375100],
                [0.080527936237, 0.901838111602, 0.092828094867],
                [0.004343434471, -0.007585051512, -0.003050339268],
            ],
        ),
    ],
)
def test_separate_spike_tail_and_interior(n_design, interior_reference):
    h = np.array([-0.18, 0.2])
    sd = np.array([0.16, 0.22])
    ref = n_design**-0.5
    new = m.prior_grid(h, sd, ref, 1, "python")
    np.testing.assert_allclose(
        new.evaluate([-0.5, 0, 0.5]), interior_reference, rtol=1e-9, atol=1e-11
    )

    def history_density(x):
        spike = norm.pdf(x, h, sd)
        slab = np.array([m.slab_density(x - hk, sk, 1) for hk, sk in zip(h, sd)])
        # Per-configuration Beta(1, 1) weights at K=2 are 1/3, 1/6, 1/3.
        return (spike.prod() + slab.prod()) / 3 + (
            spike[0] * slab[1] + spike[1] * slab[0]
        ) / 6

    c_H = quad(history_density, -np.inf, np.inf, epsabs=2e-11)[0]
    expected = 0.5 * (6 * np.sqrt(3) / np.pi) ** 2 / (3 * c_H)
    assert new.global_spike_tail_power == 8
    assert new.global_spike_tail_coefficient == pytest.approx(expected, rel=1e-9)
    for edge in (new.x[0], new.x[-1]):
        tail = edge * np.array([2.0, 4.0])
        total, *local, slab, transport = new.evaluate(tail)
        spike = new.evaluate_global_spike(tail)
        assert spike[1] / spike[0] == pytest.approx(2**-8, rel=0.05)
        assert (total - slab)[1] / (total - slab)[0] == pytest.approx(2**-8, rel=0.05)
        np.testing.assert_array_equal(total, spike + slab)
        assert np.all((np.asarray(local) >= 0) & (np.asarray(local) <= total))
        assert np.all(transport * tail < 0)
        far = edge * 100_000
        assert new.evaluate_global_spike(far)[0] * far**8 == pytest.approx(
            expected, rel=1e-5
        )
        total, *_, slab, _ = new.evaluate(far)[:, 0]
        assert total * far**4 == pytest.approx(new.coefficients[0], rel=1e-5)
        assert slab * far**4 == pytest.approx(new.coefficients[-1], rel=1e-5)


def test_one_source_tail_and_gaussian_limit():
    prior = m.prior_grid([0.1], [0.2], 0.1, p_alpha=1, p_beta=2)
    cl = 6 * np.sqrt(3) / np.pi
    assert prior.global_spike_tail_coefficient == pytest.approx(cl / 6)
    assert prior.coefficients[-1] == pytest.approx(0.5 * cl * (0.5**3 + 1 / 3))
    assert prior.global_spike_tail_power == 4
    gaussian = m.prior_grid([0.1], [0.2], 0.1, nu=np.inf)
    assert gaussian.global_spike_tail_coefficient == 0
    assert gaussian.evaluate_global_spike(2 * gaussian.x[-1])[0] == 0


@pytest.mark.parametrize("separation", [100, 1000])
def test_separated_clusters_have_small_spike_tail_mass(separation):
    pi0 = 0.5
    prior = m.prior_grid(
        [-separation, separation], [1, 1], 25**-0.5, 1, "python", pi0=pi0
    )
    if separation == 100:
        # The direct convolution is conditional on the global spike.
        conditional_spike = prior.evaluate_global_spike(312)[0] / pi0
        assert conditional_spike == pytest.approx(3.0291e-11, rel=0.02, abs=0)
    mass = quad(
        lambda x: prior.evaluate_global_spike(x)[0] / pi0,
        prior.x[-1],
        np.inf,
        epsabs=1e-12,
    )[0]
    assert 0 < mass < 1e-4


@pytest.mark.parametrize("shift", [50, 150])
def test_tail_evaluation_is_shift_equivariant(shift):
    h = np.array([-100.0, 100.0])
    prior = m.prior_grid(h, [0.9, 1.1], 0.2, backend="python")
    shifted = m.prior_grid(h + shift, [0.9, 1.1], 0.2, backend="python")
    edges = prior.x[[0, -1]]
    adjacent = np.nextafter(edges, [-np.inf, np.inf])
    np.testing.assert_allclose(
        prior.evaluate(adjacent), prior.evaluate(edges), rtol=1e-10
    )
    np.testing.assert_allclose(
        prior.evaluate_global_spike(adjacent),
        prior.global_spike_density[[0, -1]],
        rtol=1e-10,
        atol=0,
    )
    x = np.array([-430, prior.x[0] - 0.001, prior.x[-1] + 0.001, 312])
    np.testing.assert_allclose(
        prior.evaluate(x), shifted.evaluate(x + shift), rtol=1e-10, atol=0
    )
    np.testing.assert_allclose(
        prior.evaluate_global_spike(x),
        shifted.evaluate_global_spike(x + shift),
        rtol=1e-10,
        atol=0,
    )


@pytest.mark.parametrize("outcome", ["normal", "binomial", "cox"])
def test_light_tailed_likelihoods_check_finite_moments_at_nu_two(outcome):
    history, current, *_ = data(outcome)
    fit = m.RUIP(outcome, nu=2.0, backend="python").fit(
        history, current, n_design=N_DESIGN
    )
    assert np.isfinite([fit.mean_, fit.sd_]).all()
    assert fit.sd_ > 0
    checks = fit.diagnostics_
    for moment in ("mean", "sd"):
        assert (
            0
            <= checks[f"{moment}_delta_in_95pct_interval"]
            <= checks["max_summary_delta_in_95pct_interval"]
            <= checks["tolerance"]
        )


@pytest.mark.parametrize("events, sign", [(0, -1), (10, 1)])
def test_boundary_binomial_converges_with_infinite_variance(events, sign):
    fit = m.RUIP(outcome="binomial", nu=2.0).fit(
        {"events": (5, 6), "n": (10, 10), "n_design": 10}, [events, 10]
    )
    assert np.isfinite([fit.mean_, fit.median_, *fit.ci_]).all()
    assert sign * fit.mean_ > 0
    assert np.isposinf(fit.sd_)
    assert fit.ci_[0] < fit.median_ < fit.ci_[1]
    assert fit.diagnostics_["refinement_level"] < 5
    assert fit.diagnostics_["max_summary_delta_in_95pct_interval"] <= 5e-4


@pytest.mark.parametrize(
    "nu, finite_mean, finite_sd",
    [(0.25, False, False), (1.05, True, False), (2.0001, True, True)],
)
def test_boundary_binomial_moments_follow_tail_existence(nu, finite_mean, finite_sd):
    history = {"events": (5, 6), "n": (10, 10), "n_design": 10}
    fit = m.RUIP("binomial", nu=nu).fit(history, [0, 10])
    assert np.isfinite(fit.mean_) == finite_mean
    assert np.isfinite(fit.sd_) == finite_sd
    assert ("mean_delta_in_95pct_interval" in fit.diagnostics_) == finite_mean
    assert ("sd_delta_in_95pct_interval" in fit.diagnostics_) == finite_sd
    assert np.isfinite(fit.ci_).all()


def test_nip_binary_is_jeffreys_at_boundary():
    history, _, _, _ = data("binomial")
    fit = m.NIP(outcome="binomial", backend="python").fit(history, [0, 10])
    expected = beta.ppf([0.025, 0.5, 0.975], 0.5, 10.5)
    np.testing.assert_allclose(
        fit.quantile([0.025, 0.5, 0.975], transform=True), expected, rtol=2e-4
    )


@pytest.mark.parametrize(
    "local_prior, global_layer, disable_local",
    [((0.5, 0.5), True, False), ((1, 2), False, False), ((1, 1), True, True)],
)
def test_ruip_ablation_and_local_sensitivity(local_prior, global_layer, disable_local):
    count = 1 if disable_local else 2
    history = np.array([[0.1, 20, 20], [0.5, 15, 15]])[:count]
    ordinary = m.RUIP(backend="python").fit(history, [0.3, 10], n_design=10)
    fit = m.RUIP(
        local_prior=local_prior,
        global_layer=global_layer,
        k1_disable_local=disable_local,
        backend="python",
    ).fit(history, [0.3, 10], n_design=10)
    assert abs(fit.prior_ess_ - ordinary.prior_ess_) > 1e-3
    if not global_layer:
        assert fit.global_conflict_prob_ == 0
        assert fit.design_variance_ == 0
        assert fit.slab_scale_ == 0
        h, j, n = history.T
        manual = m.ruip_local_prior_density(
            h, j, n, fit.prior_grid_, local_prior=local_prior
        )
        np.testing.assert_allclose(fit.prior_density_, manual, rtol=5e-5, atol=1e-10)
    if disable_local:
        np.testing.assert_array_equal(fit.local_conflict_probs_, [0])


@pytest.mark.parametrize(
    "case, posterior, prior_ess, global_conflict, local_conflict, shared_discrepancy",
    [
        (
            "CCT-004",
            [-3.200496604658, 0.889404988291, -4.963569511032, -1.472181772679],
            34.921010462530,
            0.265437640286,
            [0.72384492, 0.10860269, 0.09569263, 0.74548974, 0.14708917],
            -0.310396893909,
        ),
        (
            "U-ACCOMPLISH",
            [-3.191023930738, 0.341474752868, -3.913029623466, -2.570139401697],
            15.446784159934,
            0.258510614537,
            [0.12837730, 0.21388791],
            0.039381054564,
        ),
        (
            "BCIRG006",
            [-0.506122898589, 0.158764466285, -0.822559042185, -0.198371172946],
            511.882389670692,
            0.212605585579,
            [0.01115501, 0.01100642],
            0.081875889318,
        ),
        (
            "benchmark",
            [-0.120690087303, 0.108843439487, -0.331156666537, 0.091985352739],
            13.597520729300,
            0.678530341976,
            [0.38304427, 0.42327893, 0.95142327],
            0.204632196974,
        ),
    ],
)
def test_ruip_posterior_reference(
    case, posterior, prior_ess, global_conflict, local_conflict, shared_discrepancy
):
    if case == "CCT-004":
        se = np.array([1.08, 1.21, 1.16, 0.88, 1.04])
        n = np.array([255, 241, 261, 346, 266])
        history = {
            "means": [-7.09, -2.75, -3.64, -6.70, -2.40],
            "n": n,
            "variance": n * se**2,
        }
        current = {"mean": -3.07, "n": 294, "variance": 294}
        outcome, n_design = "normal", 320
    elif case == "U-ACCOMPLISH":
        history = {"events": [7, 0], "n": [154, 46]}
        current = {"events": 7, "n": 174}
        outcome, n_design = "binomial", 154
    elif case == "BCIRG006":
        history = {
            "h": np.log([0.67, 0.66]),
            "J": (np.log([0.93 / 0.48, 0.91 / 0.47]) / 3.92) ** -2,
            "n": [3676, 3401],
        }
        hr, j = np.log(0.58), (np.log(0.83 / 0.40) / 3.92) ** -2
        current = {
            "likelihood": lambda x: -0.5 * j * (x - hr) ** 2,
            "location": hr,
            "width": j**-0.5,
        }
        outcome, n_design = "cox", 2100
    else:
        history = {"means": [0.2, 0.3, -0.65], "n": [120, 80, 50], "variance": 1}
        current = {"mean": -0.15, "n": 100}
        outcome, n_design = "normal", 100
    fit = m.RUIP(outcome, backend="python").fit(history, current, n_design=n_design)
    np.testing.assert_allclose(
        [fit.mean_, fit.sd_, *fit.ci_],
        posterior,
        rtol=5e-7,
        atol=3e-9,
    )
    assert fit.prior_ess_ == pytest.approx(prior_ess, rel=1e-10)
    assert fit.global_conflict_prob_ == pytest.approx(global_conflict)
    np.testing.assert_allclose(fit.local_conflict_probs_, local_conflict, atol=5e-9)
    assert fit.diagnostics_["mean_shared_discrepancy"] == pytest.approx(
        shared_discrepancy
    )


@pytest.mark.parametrize(
    "kernel, design, kwargs, prior_values, posterior",
    [
        (
            m.rmap_prior_density,
            (),
            {},
            [0.157863243818, 0.892534413657, 0.482632032544],
            [0.168294424484, 0.085901410298, 0.000008751605, 0.341113667997],
        ),
        (
            m.student_t_rmap_prior_density,
            (),
            {},
            [0.149756624466, 0.886073113256, 0.475422543192],
            [0.168282915320, 0.085820144022, 0.000165269299, 0.340946554304],
        ),
        (
            m.commensurate_prior_density,
            (),
            {"p_spike": 0.01},
            [0.292760705537, 0.381452128999, 0.345816562003],
            [0.168739899057, 0.097607494144, -0.022569436863, 0.361571620956],
        ),
        (
            m.power_prior_density,
            (),
            {},
            [0.000281723878, 1.376505942521, 0.076454054531],
            [0.157840784364, 0.072984026461, 0.017424796629, 0.304798259542],
        ),
        (
            m.mem_prior_density,
            (),
            {"backend": "python"},
            [0.002771064365, 0.950907056873, 0.091340089611],
            [0.157973146937, 0.069271500688, 0.029403913135, 0.306955020454],
        ),
        (
            m.horseshoe_pb_prior_density,
            (),
            {"backend": "python"},
            [0.018914945582, 1.130585404346, 0.313927786077],
            [0.169301542068, 0.079475497558, 0.015998607927, 0.329296202678],
        ),
        (
            m.uip_prior_density,
            (100,),
            {"n_draws": 32},
            [0.041309232009, 1.520199709261, 0.348123300717],
            [0.162893883336, 0.086676576127, -0.005906826344, 0.334227462832],
        ),
    ],
)
def test_comparator_density_and_interior_posterior_reference(
    kernel, design, kwargs, prior_values, posterior
):
    h, J, n = np.array([[0, 120, 120], [0.2, 80, 80], [0.4, 50, 50]]).T
    grid = np.linspace(-15, 15, 12001)
    density = kernel(h, J, n, *design, grid, **kwargs)
    assert np.isfinite(density).all() and (density >= 0).all()
    indices = np.searchsorted(grid, [-0.5, 0, 0.5])
    np.testing.assert_allclose(density[indices], prior_values, rtol=1e-8, atol=1e-11)
    post = m.gaussian_posterior_from_prior(grid, density, 0.17, 100, backend="python")
    np.testing.assert_allclose([post.mean, post.sd], posterior[:2], atol=1e-12)
    np.testing.assert_allclose(post.quantile([0.025, 0.975]), posterior[2:], atol=3e-5)


def test_mem_exact_gaussian_posterior_reference():
    history = [[0, 120, 120], [0.2, 80, 80], [0.4, 50, 50]]
    fitted = m.MEMPrior(backend="python").fit(history, [0.17, 100])
    np.testing.assert_allclose(
        [fitted.mean_, fitted.sd_, *fitted.ci_],
        [0.157973146937, 0.069271500688, 0.029437130777, 0.306932375466],
        atol=1e-4,
    )


@pytest.mark.parametrize(
    "estimator,param,calibrated",
    [
        (m.RMAPPrior, "weight", "calibrated_weight_"),
        (m.StudentTRMAPPrior, "weight", "calibrated_weight_"),
        (m.MEMPrior, "prior_exchangeability", "calibrated_exchangeability_"),
    ],
)
def test_ess_calibration(estimator, param, calibrated):
    history = [[0, 60, 60], [0, 80, 80]]
    fixed = estimator(backend="python", **{param: 0.25}).fit(history, n_design=50)
    matched = estimator(backend="python", target_ess=fixed.prior_ess_).fit(
        history, n_design=50
    )
    assert matched.prior_ess_ == pytest.approx(fixed.prior_ess_, rel=2e-7)
    assert getattr(matched, calibrated) == pytest.approx(0.25, abs=1e-7)
    if param == "weight":
        capped = estimator(backend="python", target_ess=1e6).fit(history)
        assert capped.calibrated_weight_ == 0.995


@pytest.mark.parametrize(
    "error", [ImportError("missing extension"), OSError("DLL blocked")]
)
def test_unavailable_backend_falls_back(monkeypatch, error):
    monkeypatch.setattr(m, "_load_core", lambda: (None, error))
    assert not m.c_backend_available()
    assert m.resolve_backend() == "python"
    assert m.resolve_backend("python") == "python"
    with pytest.raises(RuntimeError, match="could not load the C extension"):
        m.resolve_backend("c")
    assert m.RUIP().fit([[0, 8, 8]], [0.1, 10]).backend_ == "python"


def test_module_runs_in_isolation_without_sklearn_or_core():
    script = """
import builtins
original = builtins.__import__

def guard(name, *args, **kwargs):
    if name.split('.')[0] in {'ruip', '_ruip_core', 'sklearn'}:
        raise ImportError(name)
    return original(name, *args, **kwargs)

builtins.__import__ = guard
from methods import RUIP, RMAP
estimator = RUIP().set_params(pi0=0.65)
assert estimator.get_params()['pi0'] == 0.65
assert 'pi0=0.65' in repr(estimator)
assert estimator.fit([[0, 10, 10]], [0, 10]).backend_ == "python"
assert RMAP().fit([[0, 10, 10]], [0, 10]).prior_ess_ > 0
"""
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    with TemporaryDirectory(prefix="ruip-standalone-") as directory:
        destination = Path(directory) / "methods.py"
        destination.write_bytes((ROOT / "methods.py").read_bytes())
        process = subprocess.run(
            [sys.executable, "-B", "-c", script],
            cwd=directory,
            text=True,
            capture_output=True,
            env=env,
            check=False,
            timeout=30,
        )
    assert process.returncode == 0, process.stdout + process.stderr


@pytest.mark.skipif(
    not m.c_backend_available(), reason="optional C extension could not be loaded"
)
def test_c_python_numerical_parity():
    assert m.resolve_backend() == "c"
    h, J, n = np.array([0.1, 0.25, 0.3]), np.array([30, 50, 20]), np.array([30, 50, 20])
    grid = np.linspace(-8, 8, 3201)
    spike, slab = np.random.default_rng(19).normal(size=(2, 3, 23))
    for fn, args in [
        (m.local_evidence, (spike, slab)),
        (m.transport_kernel_density, (grid, 0.35, 1.5)),
        (m.slab_t_density, (grid, 0.35, 1.5, 2)),
        (m.prior_density_on_grid, (h, J, n, 50, grid)),
        (m.mem_prior_density, (h, J, n, grid)),
        (m.mem_exact_two_arm_batch, (h, J, n, [0.15, 0.3], 40, [0, 0.5], 20)),
    ]:
        expected, actual = fn(*args, backend="python"), fn(*args, backend="c")
        if isinstance(expected, tuple):
            for result, reference in zip(actual, expected, strict=True):
                np.testing.assert_allclose(result, reference, atol=5e-12, rtol=1e-10)
        else:
            np.testing.assert_allclose(actual, expected, atol=5e-12, rtol=1e-10)
    density = m.prior_density_on_grid(h, J, n, 50, grid)
    np.testing.assert_allclose(trapezoid(density, grid), 1)
    assert m.elir_ess(grid, density, 1, "c") == pytest.approx(
        m.elir_ess(grid, density, 1, "python"), rel=1e-11
    )
    args = (grid, density, [0.12, 0.3], 40, [0, 0.5], 20)
    np.testing.assert_allclose(
        m.two_arm_superiority_batch(*args, backend="c"),
        m.two_arm_superiority_batch(*args, backend="python"),
        atol=1e-12,
    )
    np.testing.assert_allclose(
        m.gaussian_posterior_batch(*args[:4], backend="c"),
        m.gaussian_posterior_batch(*args[:4], backend="python"),
        atol=1e-12,
    )
    h_dict, current, _, _ = data("cox")
    a = m.RUIP("cox", backend="c").fit(h_dict, current)
    b = m.RUIP("cox", backend="python").fit(h_dict, current)
    np.testing.assert_allclose(
        [a.mean_, a.sd_, *a.ci_], [b.mean_, b.sd_, *b.ci_], atol=1e-12
    )


def test_methods_public_exports():
    exports = m.__all__
    expected = {
        "CurrentData",
        "HistoricalData",
        "cox_history_summary",
        "resolve_backend",
        *(estimator.__name__ for estimator in ESTIMATORS),
    }
    assert expected <= set(exports)
    assert len(exports) == len(set(exports))
    assert all(not name.startswith("_") and hasattr(m, name) for name in exports)


@pytest.fixture(scope="module")
def evaluation_smoke_json(tmp_path_factory):
    output = tmp_path_factory.mktemp("evaluation") / "evaluation_smoke.json"
    process = subprocess.run(
        [
            sys.executable,
            str(ROOT / "reproduce.py"),
            "--smoke",
            "--backend",
            "python",
            "--output",
            str(output),
        ],
        cwd=output.parent,
        text=True,
        capture_output=True,
        check=False,
        timeout=600,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    assert output.is_file(), f"Expected {output}\n{process.stdout}{process.stderr}"
    return output


def test_reproduction_smoke(evaluation_smoke_json):
    results = json.loads(evaluation_smoke_json.read_text(encoding="utf-8"))
    assert results["backend"] == "python"
    assert results["smoke"] is True
    blocks = (
        "block1_elir_ess",
        "block2_rct_operating_chars",
        "block3_fair_comparators",
        "block4_sensitivity_and_runtime",
        "block5_observed_clinical",
        "block6_tri_outcome_benchmark",
        "block7_clinical_semisynthetic",
        "block8_rct_calibrated_and_random_history",
    )
    for block in blocks:
        assert results[block], block
    block8 = results["block8_rct_calibrated_and_random_history"]
    assert block8["rct_error_calibrated"]
    assert block8["random_history_gaussian"]


def test_main9_paired_risk_excludes_all_stress_settings(evaluation_smoke_json):
    from reproduce import _refresh_main9_tri_outcome

    results = json.loads(evaluation_smoke_json.read_text(encoding="utf-8"))
    block = results["block6_tri_outcome_benchmark"]
    _refresh_main9_tri_outcome(block, backend="python")

    stress_ids = {row["scenario_id"] for row in block["stress"]["rows"]}
    assert stress_ids == set(block["stress"]["scenarios"])
    continuous = block["outcomes"]["Continuous"]["scenarios"]
    primary = [row["methods"] for row in continuous if row["family"] != "Stress"]
    expected = sum(row["rUIP"]["mse"] for row in primary) / sum(
        row["CP_active"]["mse"] for row in primary
    )
    (paired,) = (
        row for row in block["equal_scenario"]["R_raw"]
        if row["outcome"] == "Continuous" and row["reference"] == "CP_active"
    )
    assert paired["estimate"] == pytest.approx(expected)


def test_reproduction_plan_b_fields(evaluation_smoke_json):
    results = json.loads(evaluation_smoke_json.read_text(encoding="utf-8"))
    matched_method = "t_rMAP_matched"
    for design in results["block2_rct_operating_chars"].values():
        assert matched_method in design["elir_ess_at_0"]
        assert matched_method in design["summary"]
        assert design["drift_grid"]
        for row in design["drift_grid"]:
            assert 0 <= row["type1"][matched_method] <= 1
            assert 0 <= row["power"][matched_method] <= 1

    observed = results["block5_observed_clinical"]
    for trial, observed_key in (
        ("CCT-004", "depression_observed"),
        ("U-ACCOMPLISH", "ulcerative_colitis_observed"),
        ("BCIRG 006", "breast_cancer_observed"),
    ):
        (elir_row,) = (
            row for row in results["block1_elir_ess"] if trial in row["case"]
        )
        for row in (elir_row, observed[observed_key]):
            for reference in ("design", "realized"):
                information = row[f"{reference}_I_D"]
                bound = row[f"{reference}_ess_bound"]
                ess = row[f"{reference}_rUIP_ess"]
                assert np.isfinite([information, bound, ess]).all(), trial
                assert information > 0, trial
                assert 0 <= ess <= bound, trial
            realized = row["realized_prior_ess"]
            assert isinstance(realized, dict) and "rUIP" in realized, trial
            assert realized["rUIP"] == pytest.approx(row["realized_rUIP_ess"])

    sensitivities = observed["sensitivities"]
    for key in ("uc_phase3_only", "bcirg_concurrent_only", "bcirg_n1_3351"):
        assert isinstance(sensitivities[key], dict) and sensitivities[key], key


@pytest.mark.parametrize("has_applications", [False, True])
def test_clinical_mode_preserves_other_sections(
    tmp_path, monkeypatch, has_applications
):
    import reproduce

    observed = "block5_observed_clinical"
    semisynthetic = "block7_clinical_semisynthetic"
    block8 = "block8_rct_calibrated_and_random_history"
    data = {
        observed: {"previous": True},
        block8: {
            "rct_error_calibrated": {"keep": "deterministic"},
            "random_history_gaussian": {"keep": "random"},
        },
    }
    if has_applications:
        data[semisynthetic] = {"applications": {"cached": {}}, "plasmode_unified": {}}
    output = tmp_path / "evaluation_results.json"
    output.write_text(json.dumps(data), encoding="utf-8")

    def observed_fit(*, backend, smoke):
        assert (backend, smoke) == ("python", False)
        return {"refreshed": "observed"}

    def unified_plasmode(*, backend, smoke):
        assert (backend, smoke) == ("python", False)
        return {"refreshed": "unified"}

    def semisynthetic_applications(*, n_rep, seed, backend, smoke):
        assert not has_applications
        assert (backend, smoke) == ("python", False)
        return {"applications": {"generated": {}}}

    monkeypatch.setattr(
        reproduce, "evaluate_observed_clinical_applications", observed_fit
    )
    monkeypatch.setattr(
        reproduce, "evaluate_clinical_plasmode_unified", unified_plasmode
    )
    monkeypatch.setattr(
        reproduce, "evaluate_clinical_semisynthetic", semisynthetic_applications
    )
    monkeypatch.setattr(
        sys,
        "argv",
        ["reproduce.py", "--clinical", "--backend", "python", "--output", str(output)],
    )
    reproduce.main()

    result = json.loads(output.read_text(encoding="utf-8"))
    assert result[observed] == {"refreshed": "observed"}
    assert result[semisynthetic] == {
        "applications": {"cached" if has_applications else "generated": {}},
        "plasmode_unified": {"refreshed": "unified"},
    }
    assert result[block8] == data[block8]


def test_figures_cli(evaluation_smoke_json, tmp_path):
    pytest.importorskip("matplotlib")
    fig_dir = tmp_path / "figures"
    process = subprocess.run(
        [
            sys.executable,
            str(ROOT / "figures.py"),
            "--input",
            str(evaluation_smoke_json),
            "--fig-dir",
            str(fig_dir),
        ],
        cwd=tmp_path,
        text=True,
        capture_output=True,
        check=False,
        timeout=180,
    )
    assert process.returncode == 0, process.stdout + process.stderr
    pdfs = {path.stem for path in fig_dir.glob("*.pdf") if path.stat().st_size}
    pngs = {path.stem for path in fig_dir.glob("*.png") if path.stat().st_size}
    assert pdfs and pdfs == pngs
