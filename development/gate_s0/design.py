"""Design manifest and paired synthetic data for publication readiness."""

from __future__ import annotations

import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.special import expit

from ruip import RUIP

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/ruip_v2/n1_a1_s0"
ARCHIVE = ROOT / "review_packets/rUIP_review_uniform_transport_20261130_811b4ffb.zip"
ARCHIVE_HASH = "573883b98cd5eb29925eae929747163be8d76c036d6102506804a082aa9068e1"
MEMBER = "reports/ruip_v2/uniform_transport/scenario_manifest.csv"
FAMILIES = ("compatibility", "global_only", "local_only", "joint_conflict")
ENDPOINTS = ("normal", "binomial", "cox")


def seed_for(*parts):
    """Stable unsigned 128-bit seed without dependence on process or worker order."""
    payload = json.dumps(parts, separators=(",", ":"), ensure_ascii=True)
    return int.from_bytes(
        hashlib.blake2b(payload.encode(), digest_size=16).digest(), "little"
    )


def _archived():
    with ARCHIVE.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_HASH:
            raise ValueError("unexpected archive digest")
    with ZipFile(ARCHIVE) as archive:
        source = list(csv.DictReader(archive.read(MEMBER).decode().splitlines()))
    if len(source) != 97 or len({r["scenario_id"] for r in source}) != 97:
        raise ValueError("Gaussian roster changed")
    return source


def build_manifest():
    """Retain all archived Gaussian fields and declare translations before smoke."""
    source = _archived()
    rows = []
    for endpoint in ENDPOINTS:
        for old in source:
            row = dict(old)
            row["archive_scenario_id"] = old["scenario_id"]
            row["archive_seed"] = row.pop("seed")
            row["archive_seed_stream"] = row.pop("seed_stream")
            row["archive_expected_reps"] = row.pop("expected_reps")
            row["scenario_id"] = {"normal": "", "binomial": "BIN-", "cox": "COX-"}[
                endpoint
            ] + old["scenario_id"]
            row["endpoint"] = endpoint
            row["dgp_variant"] = {
                "normal": "gaussian_archive",
                "binomial": "binomial_iid",
                "cox": "exponential_ph",
            }[endpoint]
            row["planned_n_D"] = _cohort(
                float(old["Jplan"]), endpoint, row["dgp_variant"]
            )
            planning_j = json.loads(row["historical_information"])
            row["planned_history_n"] = json.dumps(
                [_cohort(x, endpoint, row["dgp_variant"]) for x in planning_j]
            )
            row["original52"] = str(
                old["in_pilot"] == "True" and old["family"] in FAMILIES
            )
            row["proposed_reps"] = (
                20000
                if any(old[x] == "True" for x in ("coverage_gate", "severe_gate"))
                else 4000
            )
            row["design_status"] = (
                "RETAINED" if endpoint == "normal" else "TRANSLATION_DRAFT"
            )
            rows.append(row)
    stress = [
        ("normal", "G-MSPEC-T5", "gaussian_t5", 0.0),
        ("normal", "G-MSPEC-JMISMATCH", "gaussian_variance_mismatch", 0.0),
        ("binomial", "BIN-MSPEC-CLUSTER", "binomial_cluster", -1.0),
        ("binomial", "BIN-MSPEC-RARE", "binomial_rare", -3.5),
        ("cox", "COX-MSPEC-HISTORY-NPH", "historical_nonph", -0.25),
        ("cox", "COX-MSPEC-CENSOR", "weibull_differential_censor", -0.25),
    ]
    base = {(r["endpoint"], r["archive_scenario_id"]): r for r in rows}
    for endpoint, case, variant, theta in stress:
        row = dict(base[endpoint, "G-COMP-STD"])
        row.update(
            scenario_id=case,
            dgp_variant=variant,
            theta=theta,
            archive_scenario_id="",
            design_status="MISSPECIFICATION_DRAFT",
        )
        for key in (
            "primary",
            "core",
            "gate",
            "original52",
            "in_pilot",
            "compat_original",
            "coverage_gate",
            "severe_gate",
            "compat",
            "focus",
            "target16",
            "hp4",
        ):
            row[key] = "False"
        row["dgp_sha256"] = hashlib.sha256(variant.encode()).hexdigest()
        row["proposed_reps"] = 4000
        row["planned_n_D"] = _cohort(float(row["Jplan"]), endpoint, variant)
        row["planned_history_n"] = json.dumps(
            [
                _cohort(x, endpoint, variant)
                for x in json.loads(row["historical_information"])
            ]
        )
        row["family"] = "misspecification"
        for key in (
            "archive_seed",
            "archive_seed_stream",
            "archive_expected_reps",
            "prior_stream_seed",
            "iteration6_seed",
            "confirm_seed",
        ):
            row[key] = ""
        rows.append(row)
    for r in rows:
        r["production_seed_draft"] = seed_for(
            "ruip-s1-draft-v1", r["scenario_id"], r["dgp_sha256"]
        )
    assert (
        sum(r["endpoint"] == "normal" and r["coverage_gate"] == "True" for r in rows)
        == 68
    )
    assert (
        sum(r["endpoint"] == "normal" and r["severe_gate"] == "True" for r in rows)
        == 15
    )
    assert (
        sum(r["endpoint"] == "normal" and r["original52"] == "True" for r in rows) == 52
    )
    return rows


def _cohort(info, endpoint, variant):
    # Information targets determine enrollment before data. They are not
    # plugged into the non-Gaussian prior.
    if endpoint == "normal":
        return int(round(info))
    if endpoint == "binomial":
        p = expit(-3.5) if variant == "binomial_rare" else 0.4
        return max(4, int(round(info / (p * (1 - p)))))
    return max(12, 2 * int(round(info / (0.25 * 0.65 * 2))))


@dataclass
class Dataset:
    endpoint: str
    h: np.ndarray
    info: np.ndarray
    n_hist: np.ndarray
    theta: float
    n_current: int
    j_plan_nominal: float
    current: dict
    j_actual: float | None = None
    y: float | None = None
    history: tuple = ()
    focus_idx: int = -1

    @property
    def units(self):
        return self.info / self.n_hist


def _shifts(row, replicate):
    d = np.asarray(json.loads(row["shift_vector"]), float)
    mode = row["outlier_mode"]
    idx = int(row["outlier_index"])
    if mode == "rotate":
        idx = replicate % len(d)
        d[idx] += float(row["outlier_extra"])
    elif mode == "rotate_vector":
        focal = replicate % len(d)
        d = np.roll(d, focal - idx)
        idx = focal
    elif mode == "fixed":
        d[idx] += float(row["outlier_extra"])
    else:
        contaminated = json.loads(row["contaminated_sources"])
        idx = int(contaminated[0]) if contaminated else -1
    return d, idx


def _coxbundle(rng, n, theta, variant, historical=False):
    z = rng.permutation(np.arange(n) % 2)
    shape = 1.6 if variant == "weibull_differential_censor" else 1.0
    base = 0.19
    cumulative_exponential = rng.exponential(size=n)
    a = np.exp(theta * z)
    cumulative_unscaled = cumulative_exponential / a
    if historical and variant == "historical_nonph":
        h_switch = (base * 3) ** shape
        after = cumulative_exponential > a * h_switch
        cumulative_unscaled[after] = h_switch + (
            cumulative_exponential[after] - a[after] * h_switch
        ) / (a[after] * np.exp(0.8 * z[after]))
    event_time = cumulative_unscaled ** (1 / shape) / base
    followup = rng.uniform(4, 10, size=n)
    if variant == "weibull_differential_censor":
        followup = followup * np.where(z == 1, 0.55, 1.3)
    return dict(
        time=np.minimum(event_time, followup), event=event_time <= followup, treatment=z
    )


def _binomial(rng, n, p, clustered):
    if not clustered:
        return int(rng.binomial(n, p))
    # Independent size-12 clusters, beta-binomial ICC 0.08. The target remains
    # the marginal success probability; the analysis uses its working likelihood.
    cluster_sizes = [12] * (n // 12) + ([n % 12] if n % 12 else [])
    concentration = 1 / 0.08 - 1
    probs = rng.beta(
        p * concentration, (1 - p) * concentration, size=len(cluster_sizes)
    )
    return int(rng.binomial(cluster_sizes, probs).sum())


def draw(row, replicate):
    """One draw with a scope-specific seed that never reuses production seeds."""
    seed = seed_for(
        "ruip-n1-a1-s0-smoke-v1", row["scenario_id"], row["dgp_sha256"], replicate
    )
    rng = np.random.Generator(np.random.Philox(seed))
    endpoint, variant = row["endpoint"], row["dgp_variant"]
    theta = float(row["theta"])
    shift, focal = _shifts(row, replicate)
    n_current = int(row["planned_n_D"])
    n = np.asarray(json.loads(row["planned_history_n"]), int)
    jplan = float(row["Jplan"])
    if endpoint == "normal":
        info = np.asarray(json.loads(row["historical_information"]), float)
        j = (
            float(row["J"]) / 4
            if variant == "gaussian_variance_mismatch"
            else float(row["J"])
        )
        is_t = variant == "gaussian_t5"
        noise = (
            rng.standard_t(5, size=len(n) + 1) * np.sqrt(3 / 5)
            if is_t
            else rng.normal(size=len(n) + 1)
        )
        h = theta + shift + noise[:-1] / np.sqrt(info)
        y = theta + noise[-1] / np.sqrt(j)
        return Dataset(
            endpoint,
            h,
            info,
            n,
            theta,
            n_current,
            jplan,
            dict(mean=y, n=n_current, variance=n_current / j),
            j,
            y,
            focus_idx=focal,
        )
    if endpoint == "binomial":
        hs = [
            _binomial(rng, int(size), expit(theta + d), variant == "binomial_cluster")
            for size, d in zip(n, shift, strict=True)
        ]
        p = (np.asarray(hs) + 0.5) / (n + 1)
        h = np.log(p) - np.log1p(-p)
        return Dataset(
            endpoint,
            h,
            n * p * (1 - p),
            n,
            theta,
            n_current,
            jplan,
            dict(
                events=_binomial(
                    rng, n_current, expit(theta), variant == "binomial_cluster"
                ),
                n=n_current,
            ),
            history=tuple(
                dict(events=x, n=int(size)) for x, size in zip(hs, n, strict=True)
            ),
            focus_idx=focal,
        )
    raw = tuple(
        _coxbundle(rng, int(size), theta + d, variant, historical=True)
        for size, d in zip(n, shift, strict=True)
    )
    summaries = [RUIP.cox_history_summary(**x) for x in raw]
    h, info, _ = np.asarray(summaries).T
    return Dataset(
        endpoint,
        h,
        info,
        n,
        theta,
        n_current,
        jplan,
        _coxbundle(rng, n_current, theta, variant),
        history=raw,
        focus_idx=focal,
    )


def write_manifest(path):
    rows = build_manifest()
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows
