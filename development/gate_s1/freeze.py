"""Freeze the iteration-13 scenario design, comparator roster and seed contract."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

from development.gate_s0.design import build_manifest, seed_for

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/ruip_v2/iteration13"
LOCK = ROOT / "reports/ruip_v2/q1_c1/candidate_lock.json"
HEAD = "811b4ffbb8292df7128fba970af1e6e0e05643fb"
METHODS = ("NIP", "PP", "CP", "rMAP", "UIP", "rUIP")
MECHANISM = ("SB-U0", "rMAP + resolution")
REPLICATIONS = 1000
PRODUCTION_NAMESPACE = "ruip-iteration13-s1-formal-v1"
READINESS_NAMESPACE = "ruip-iteration13-readiness-v1"
BOUNDARY_REFERENCE = "Proper current-only (boundary sensitivity)"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _dump(path, obj):
    path.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )


def _scenarios():
    rows = build_manifest()
    for row in rows:
        prior_status = row.pop("design_status")
        row["design_status"] = "FROZEN_FOR_REVIEW"
        row["design_role"] = prior_status
        row.pop("production_seed_draft")
        row.pop("proposed_reps")
        row["formal_reps"] = REPLICATIONS
        row["seed_namespace"] = PRODUCTION_NAMESPACE
        # Preserve the historical hash as ancestry. Hash the new full DGP contract
        # independently, including fixed enrollment and the endpoint variant.
        design = dict(
            endpoint=row["endpoint"],
            scenario=row["scenario_id"],
            ancestry=row["dgp_sha256"],
            variant=row["dgp_variant"],
            theta=row["theta"],
            shifts=row["shift_vector"],
            j=row["J"],
            jplan=row["Jplan"],
            n=row["planned_history_n"],
            n_d=row["planned_n_D"],
            outlier_mode=row["outlier_mode"],
            index=row["outlier_index"],
            extra=row["outlier_extra"],
            contaminated=row["contaminated_sources"],
            version=1,
        )
        new = hashlib.sha256(json.dumps(design, sort_keys=True).encode()).hexdigest()
        row["formal_dgp_sha256"] = new
        row["formal_cell_seed"] = seed_for(
            PRODUCTION_NAMESPACE, row["endpoint"], row["scenario_id"], new
        )
    gaussian = [
        r for r in rows if r["endpoint"] == "normal" and r["archive_scenario_id"]
    ]
    assert len(gaussian) == 97 and len(rows) == 297
    for key, count in (
        ("original52", 52),
        ("primary", 68),
        ("coverage_gate", 68),
        ("severe_gate", 15),
    ):
        assert sum(r[key] == "True" for r in gaussian) == count
    assert len({r["formal_cell_seed"] for r in rows}) == len(rows)
    return rows


def freeze():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = _scenarios()
    with (OUT / "scenario_manifest.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    prior = ROOT / "reports/ruip_v2/n1_a1_s0/comparator_manifest.json"
    _dump(
        OUT / "comparator_manifest.json",
        dict(
            task="ruip_v2_finalize",
            iteration=13,
            status="FROZEN_FOR_REVIEW",
            principal=list(METHODS),
            mechanism=list(MECHANISM),
            boundary_sensitivity=BOUNDARY_REFERENCE,
            reference_specification_manifest_sha256=sha(prior),
            references="Use archived canonical priors and S0 endpoint mappings, no scenario tuning.",
            implementation_label={"rUIP": "locked automatic-reference SB-U0R"},
            removed_from_formal_roster=["PBM-SS", "MEM", "HorseshoePB"],
            supplementary_roles={
                "SB-U0": "Gaussian resolution ablation",
                "rMAP + resolution": "apply the same resolution floor to each canonical rMAP component",
            },
            scale="Gaussian mean, binomial log odds and two-arm Cox log hazard ratio",
        ),
    )
    files = (
        "scenario_manifest.csv",
        "comparator_manifest.json",
        "NIP_SEPARATION_POLICY.md",
    )
    frozen = dict(
        iteration=13,
        state="FROZEN_FOR_INDEPENDENT_REVIEW",
        launch_authorized=False,
        commit=HEAD,
        engine_lock_sha256=sha(LOCK),
        formal_reps_per_cell=REPLICATIONS,
        formal_cells=297,
        formal_paired_datasets=297 * REPLICATIONS,
        active_seeds={
            "design": PRODUCTION_NAMESPACE,
            "readiness": READINESS_NAMESPACE,
            "bootstrap": "ruip-iteration13-paired-mc-v1",
        },
        files={filename: sha(OUT / filename) for filename in files},
        data_generator_sha256=sha(Path(__file__).with_name("datasets.py")),
    )
    _dump(OUT / "simulation_freeze.json", frozen)
    return frozen


if __name__ == "__main__":
    print(json.dumps(freeze(), indent=2))
