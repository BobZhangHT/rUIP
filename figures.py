#!/usr/bin/env python3
"""Render fourteen manuscript figures for the rUIP prior, simulations, and clinical studies."""

from __future__ import annotations

import argparse
import json
import math
import re
import warnings
from collections import defaultdict
from pathlib import Path
from shutil import copyfile
from types import MappingProxyType

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import TwoSlopeNorm
from matplotlib.legend_handler import HandlerPatch
from matplotlib.lines import Line2D
from matplotlib.patches import (
    Circle,
    FancyArrowPatch,
    FancyBboxPatch,
    Patch,
    Polygon,
    Rectangle,
)
from matplotlib.text import Text
from matplotlib.ticker import FuncFormatter, MaxNLocator, NullFormatter
from scipy.stats import beta

from methods import NonInformativePrior

ROOT = Path(__file__).resolve().parent
DEFAULT_RES = ROOT / "results/sim_evaluation/evaluation_results.json"
DEFAULT_FIG_DIR = ROOT / "manuscript/figures"

# Okabe-Ito, plus a neutral grey used only for reference lines.
OI = {
    "blue": "#0072B2",
    "orange": "#E69F00",
    "green": "#009E73",
    "red": "#D55E00",
    "purple": "#CC79A7",
    "sky": "#56B4E9",
    "yellow": "#F0E442",
    "black": "#000000",
    "grey": "#707070",
}
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans"],
        "font.size": 8.2,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "axes.axisbelow": True,
        "axes.titlelocation": "left",
        "axes.titlesize": 8.7,
        "axes.labelsize": 8.2,
        "xtick.labelsize": 7.4,
        "ytick.labelsize": 7.4,
        "legend.fontsize": 7.1,
    }
)

METHOD_STYLES = MappingProxyType(
    {
        "rUIP": ("#0072B2", "o", "-", "rUIP"),
        "rUIP_pi35": ("#332288", "H", (0, (5, 2)), r"rUIP ($\pi_0=0.35$)", True),
        "rUIP_pi80": ("#56B4E9", "*", ":", r"rUIP ($\pi_0=0.80$)"),
        "rMAP": ("#D55E00", "s", "--", r"rMAP ($w=0.8$)"),
        "rMAP_w50": ("#A64B26", "8", (0, (3, 2, 1, 2)), r"rMAP ($w=0.5$)"),
        "rMAP_matched": ("#E69F00", "v", (0, (4, 1.5)), "rMAP (ESS-matched)"),
        "t_rMAP": ("#8C564B", "d", "-.", "t-rMAP"),
        "t_rMAP_matched": ("#7A3B58", ">", (0, (2.5, 1.2)), "t-rMAP-M"),
        "CP_cal": ("#999933", "+", (0, (2, 1.4)), "CP (calibrated)"),
        "MEM": ("#CC79A7", "D", ":", "MEM"),
        "MEM_matched": ("#009E73", "<", (0, (5, 1.5, 1, 1.5)), "MEM (ESS-matched)"),
        "HS_PB": ("#AA3377", "x", (0, (3, 1, 1, 1, 1, 1)), "HS-PB"),
        "UIP": ("#44AA99", "^", "-.", "UIP"),
        "PP": ("#B8A038", "p", (0, (6, 2)), "PP"),
        "CP": ("#7F7F7F", "P", (0, (1.5, 1.5)), "CP"),
        "rUIP_local": ("#882255", "h", (0, (4, 1, 1, 1)), "rUIP-local"),
        "NIP": ("#000000", "X", ":", "NIP (current-only)"),
        "MEM_factorized": ("#884677", "D", (0, (3, 1.5)), "MEM"),
        "rUIP_floor0": ("#475569", "s", "--", "rUIP (no floor)", True),
        "rMAP_design_floor": ("#D55E00", "v", ":", "rMAP + design floor"),
    }
)
STYLE = METHOD_STYLES
METHOD_KEYS = MappingProxyType({name.lower(): name for name in STYLE})
REFERENCE = dict(color="#707070", linestyle=":", linewidth=0.8)
DIRECTION_STYLES = (
    ("same", "#41697B", ">", "Same direction"),
    ("opposite", "#765A61", "<", "Opposite directions"),
)
CLINICAL_TITLES = {
    "CCT-004": "Depression (CCT-004)",
    "U-ACCOMPLISH": "Ulcerative colitis (U-ACCOMPLISH)",
    "BCIRG006": "Breast cancer (BCIRG 006)",
}
OUTCOME = {
    "continuous": "Continuous",
    "normal": "Continuous",
    "gaussian": "Continuous",
    "binary": "Binary",
    "binomial": "Binary",
    "survival": "Survival",
    "cox": "Survival",
}


def canon(name):
    value = re.sub(r"[\s-]+", "_", str(name).strip()).lower()
    return {
        "trmap": "t_rMAP",
        "ess_matched_rmap": "rMAP_matched",
        "rmap_ess_matched": "rMAP_matched",
        "trmap_matched": "t_rMAP_matched",
        "cp_calibrated": "CP_cal",
        "hspb": "HS_PB",
    }.get(value, METHOD_KEYS.get(value, str(name)))


def method_style(method, *, point=False):
    method = canon(method)
    color, marker, line, label, *hollow = STYLE[method]
    point_size = {"rUIP": 7.0, "t_rMAP": 8.5, "t_rMAP_matched": 8.0}
    return dict(
        color=color,
        marker=marker,
        linestyle="none" if point else line,
        label=label,
        linewidth={"rUIP": 2.0, "NIP": 0.85}.get(method, 1.25),
        markersize=point_size.get(method, 5.8) if point else 3.8,
        markerfacecolor="white" if hollow else color,
        markeredgecolor=color,
        markeredgewidth=0.8,
        zorder=5
        if method == "rUIP"
        else (2.8 if point and method in ("t_rMAP", "t_rMAP_matched") else 3),
    )


def ordered(names):
    available = {canon(x) for x in names}
    return [x for x in STYLE if x in available] + sorted(available.difference(STYLE))


def number(value, default=math.nan):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if np.isfinite(value) else default


def coverage(value):
    value = number(value)
    return value / 100 if np.isfinite(value) and value > 1.5 else value


def metric(values, name):
    aliases = {
        "mse_ratio": ("mse_ratio", "ratio", "risk_ratio", "relative_mse"),
        "coverage": ("coverage", "coverage_pct", "cover", "coverage_probability"),
        "width_ratio": ("width_ratio", "relative_width", "interval_width_ratio"),
    }
    for key in aliases[name]:
        if key in values:
            return coverage(values[key]) if name == "coverage" else number(values[key])
    return math.nan


def find_container(obj, keys):
    if isinstance(obj, dict):
        if set(keys).issubset(obj):
            return obj
        for value in obj.values():
            found = find_container(value, keys)
            if found is not None:
                return found
    elif isinstance(obj, list):
        for value in obj:
            found = find_container(value, keys)
            if found is not None:
                return found
    return None


def find_key(obj, names):
    names = {x.lower() for x in names}
    if isinstance(obj, dict):
        for key, value in obj.items():
            if str(key).lower() in names:
                return value
        for value in obj.values():
            found = find_key(value, names)
            if found is not None:
                return found
    return None


# Each of these main8/main8_supplement figures uses width=\linewidth.
# geometry reports 452.9679 TeX pt (72.27 pt/in). Matplotlib uses 72 pt/in.
MANUSCRIPT_WIDTH_IN = 452.9679 / 72.27
OUTPUT_ALIASES = MappingProxyType(
    {
        "rct_operating_chars": "rct_operating_characteristics",
    }
)
PRINT_FIGURES = frozenset(
    {
        "ruip_plate_dag",
        "pareto_precision_robustness",
        "main4_s1_17_global",
        "fair_comparators_and_runtime",
        "rct_operating_chars",
        "clinical_observed_diagnostics",
        "clinical_plasmode_tradeoff",
        "main4_borrowing_weights",
    }
)


def print_font_size(fig):
    return 6.5 * fig.get_figwidth() / MANUSCRIPT_WIDTH_IN


def apply_print_type(fig):
    minimum = print_font_size(fig)
    for artist in fig.findobj(Text):
        artist.set_fontsize(max(minimum, artist.get_fontsize()))


def save(fig, directory, stem):
    if stem in PRINT_FIGURES:
        apply_print_type(fig)
    directory.mkdir(parents=True, exist_ok=True)
    pdf, png = directory / f"{stem}.pdf", directory / f"{stem}.png"
    fig.savefig(pdf, metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(png, dpi=300, metadata={"Software": "matplotlib"})
    plt.close(fig)
    if alias := OUTPUT_ALIASES.get(stem):
        for source in (pdf, png):
            copyfile(source, source.with_stem(alias))

    print("Saved:", pdf)


def grid(ax):
    ax.grid(axis="y", color="#E5E5E5", linewidth=0.55)


def legend_outside(fig, axes, ncol, *, loc="outside lower center"):
    unique = {}
    for ax in np.asarray(axes).flat:
        handles, labels = ax.get_legend_handles_labels()
        for handle, label in zip(handles, labels):
            unique.setdefault(label, handle)
    if unique:
        fig.legend(
            unique.values(),
            unique.keys(),
            loc=loc,
            ncol=min(ncol, len(unique)),
            frameon=False,
            columnspacing=1.15,
            handlelength=2.35,
        )


def normalise_outcomes(data):
    exact = data.get("block6_tri_outcome_benchmark")
    container = (
        exact
        if isinstance(exact, dict)
        else find_container(data, ("outcomes", "borrowing_weights"))
    )
    outcomes = (
        container["outcomes"]
        if container
        else find_key(data, ("outcomes", "tri_outcomes"))
    )
    if not isinstance(outcomes, dict):
        return {}
    result = {}
    for raw_name, payload in outcomes.items():
        label = OUTCOME.get(
            str(raw_name).lower(), str(raw_name).replace("_", " ").title()
        )
        rows = (
            payload.get("scenarios", payload.get("rows", payload.get("records", [])))
            if isinstance(payload, dict)
            else payload
        )
        if not isinstance(rows, list):
            continue
        clean = []
        for source in rows:
            if not isinstance(source, dict):
                continue
            row = dict(source)
            methods = row.get("methods", row.get("metrics", {}))
            if not isinstance(methods, dict):
                continue
            row["methods"] = {
                canon(k): v for k, v in methods.items() if isinstance(v, dict)
            }
            row["family"] = str(
                row.get("family", row.get("scenario_family", ""))
            ).lower()
            row["profile"] = str(
                row.get("profile", row.get("precision", "standard"))
            ).lower()
            row["delta_G"] = number(
                row.get("delta_G", row.get("d", row.get("shared_shift")))
            )
            raw_delta = row.get("delta", row.get("departure", row.get("local_shift")))
            if isinstance(raw_delta, list):
                row["delta_vector"] = [number(value) for value in raw_delta]
                nonzero = [value for value in row["delta_vector"] if abs(value) > 1e-12]
                row["delta"] = nonzero[0] if nonzero else 0.0
            else:
                row["delta_vector"] = None
                row["delta"] = number(raw_delta)
            direction = str(row.get("direction", "")).lower()
            if (
                not direction
                and np.isfinite(row["delta_G"])
                and np.isfinite(row["delta"])
            ):
                direction = "same" if row["delta_G"] * row["delta"] >= 0 else "opposite"
            row["direction"] = direction
            clean.append(row)
        if clean:
            result[label] = clean
    names = [x for x in ("Continuous", "Binary", "Survival") if x in result]
    names += [x for x in result if x not in names]
    return {x: result[x] for x in names}


def is_global(row):
    return row["family"] in {
        "compatible",
        "compatibility",
        "global",
        "global_only",
        "shared",
        "shared_shift",
        "agreement",
    } or (
        np.isfinite(row["delta_G"])
        and (not np.isfinite(row["delta"]) or abs(row["delta"]) <= 1e-12)
    )


def is_joint(row):
    return "joint" in row["family"] or (
        np.isfinite(row["delta_G"]) and np.isfinite(row["delta"])
    )


def plot_lines(ax, rows, methods, xkey, field, profile=None, *, labels=None):
    for method_name in methods:
        points = []
        for row in rows:
            if profile is not None and row["profile"] != profile:
                continue
            values = row["methods"].get(method_name)
            if values is None:
                continue
            x, y = number(row.get(xkey)), metric(values, field)
            if np.isfinite(x) and np.isfinite(y):
                points.append((x, y))
        if points:
            x, y = np.asarray(sorted(points)).T
            appearance = method_style(method_name)
            if labels and method_name in labels:
                appearance["label"] = labels[method_name]
            ax.plot(x, y, **appearance)


def make_global(data, directory):
    outcomes = normalise_outcomes(data)
    if not outcomes:
        return False
    methods = ("rUIP", "rMAP", "rMAP_matched", "UIP", "NIP")
    shared, local = defaultdict(list), defaultdict(list)
    for outcome in ("Continuous", "Binary", "Survival"):
        for row in outcomes.get(outcome, ()):
            if row["profile"] not in ("standard", "high_precision"):
                continue
            family = row["family"]
            if family in ("compatible", "compatibility", "agreement"):
                shared[0.0].append(row)
                local[0.0].append(row)
            elif is_global(row) and np.isfinite(row["delta_G"]):
                shared[row["delta_G"]].append(row)
            elif family in ("local", "local_only", "local_conflict"):
                local[abs(row["delta"])].append(row)

    fig, axes = plt.subplots(
        3, 2, figsize=(7.6, 6.05), sharex="col", sharey="row", layout="constrained"
    )
    metrics = (("mse_ratio", 1.0), ("coverage", 0.95), ("width_ratio", 1.0))
    shared_ticks = (-0.90, -0.60, -0.45, -0.30, -0.15, 0, 0.15, 0.30, 0.45, 0.60, 0.90)
    local_ticks = (0.0, 0.25, 0.45, 0.75)
    for col, (groups, ticks, tick_labels, title, xlabel) in enumerate(
        (
            (
                shared,
                shared_ticks,
                [f"{x:+.2f}".replace("-", "−") if x else "0" for x in shared_ticks],
                r"A  Shared shift $\Delta_G$",
                r"Shared shift $\Delta_G$",
            ),
            (
                local,
                local_ticks,
                [f"{x:.2f}" for x in local_ticks],
                r"B  Local conflict $|\delta_k|$",
                r"Focal departure $|\delta_k|$",
            ),
        )
    ):
        rows = []
        for x in ticks:
            scenarios = groups[x]
            if not scenarios:
                raise ValueError(f"Missing {xlabel} scenarios at {x:g}")
            means = {
                method: {
                    field: np.mean(
                        [metric(row["methods"][method], field) for row in scenarios]
                    )
                    for field, _ in metrics
                }
                for method in methods
            }
            rows.append({"x": x, "methods": means})
        for ax, (field, ref) in zip(axes[:, col], metrics, strict=True):
            ax.axhline(ref, **REFERENCE)
            plot_lines(
                ax,
                rows,
                methods,
                "x",
                field,
                labels={"rMAP_matched": "rMAP (ESS-targeted)"},
            )
            grid(ax)
        axes[0, col].set_title(title, fontweight="bold")
        axes[-1, col].set_xticks(ticks, tick_labels, fontsize=7)
        axes[-1, col].set_xlabel(xlabel)
        if groups is local:
            endpoint = rows[-1]["methods"]
            axes[0, col].text(
                0.96,
                0.91,
                r"At $|\delta_k|=0.75$: "
                f"rUIP {endpoint['rUIP']['mse_ratio']:.2f} vs "
                f"rMAP {endpoint['rMAP']['mse_ratio']:.2f}",
                transform=axes[0, col].transAxes,
                ha="right",
                va="center",
                fontsize=7.3,
                color="#41464C",
            )
    plt.setp(
        axes[-1, 0].get_xticklabels(), rotation=40, ha="right", rotation_mode="anchor"
    )
    axes[0, 0].set_ylabel("MSE relative to NIP")
    axes[1, 0].set_ylabel("95% CrI coverage")
    axes[1, 0].set_ylim(0.85, 0.995)
    axes[1, 0].set_yticks((0.85, 0.90, 0.95, 0.99))
    axes[2, 0].set_ylabel("95% CrI width relative to NIP")
    axes[2, 0].set_ylim(0.76, 1.09)
    axes[2, 0].set_yticks((0.80, 0.85, 0.90, 0.95, 1.00, 1.05))
    fig.align_xlabels(axes[-1, :])
    legend_outside(fig, axes, 5)
    save(fig, directory, "main4_s1_17_global")
    return True


def make_supp(data, directory, profile, stem):
    outcomes = normalise_outcomes(data)
    if not outcomes:
        return False
    fig, axes = plt.subplots(
        3,
        len(outcomes),
        figsize=(8.4, 6.35),
        sharex="col",
        sharey="row",
        squeeze=False,
        constrained_layout=True,
    )
    specs = (
        ("mse_ratio", "MSE relative to NIP", 1),
        ("coverage", "Coverage", 0.95),
        ("width_ratio", "Width relative to NIP", 1),
    )
    for col, (outcome, all_rows) in enumerate(outcomes.items()):
        rows = [x for x in all_rows if is_global(x)]
        methods = ordered({m for x in rows for m in x["methods"]})
        for r, (field, ylabel, ref) in enumerate(specs):
            ax = axes[r, col]
            ax.axhline(ref, **REFERENCE)
            plot_lines(
                ax,
                rows,
                methods,
                "delta_G",
                field,
                profile,
                labels={"rMAP_matched": "rMAP (ESS-targeted)"},
            )
            grid(ax)
            if col == 0:
                ax.set_ylabel(ylabel)
            if r == 0:
                ax.set_title(f"{chr(65 + col)}  {outcome}", fontweight="bold")
            if r == 2:
                ax.set_xlabel(r"Shared shift $\Delta_G$")
    legend_outside(fig, axes, 6)
    save(fig, directory, stem)
    return True


def ruip_over_rmap(row):
    a = metric(row["methods"].get("rUIP", {}), "mse_ratio")
    b = metric(row["methods"].get("rMAP", {}), "mse_ratio")
    return a / b if np.isfinite(a) and np.isfinite(b) and b > 0 else math.nan


def make_joint_ranges(data, directory):
    outcomes = normalise_outcomes(data)
    if not outcomes:
        return False
    fig, axes = plt.subplots(
        1,
        len(outcomes),
        figsize=(8, 3.05),
        sharey=True,
        squeeze=False,
        constrained_layout=True,
    )
    for col, (outcome, rows) in enumerate(outcomes.items()):
        ax = axes[0, col]
        ax.axhline(1, **REFERENCE)
        for xpos, (direction, color, marker, _) in enumerate(DIRECTION_STYLES):
            values = np.asarray(
                [
                    ruip_over_rmap(x)
                    for x in rows
                    if is_joint(x) and direction in x["direction"]
                ]
            )
            values = values[np.isfinite(values)]
            if not values.size:
                continue
            ax.vlines(
                xpos, values.min(), values.max(), color=color, linewidth=2.5, alpha=0.8
            )
            ax.scatter(
                xpos,
                np.median(values),
                color=color,
                marker=marker,
                edgecolor="white",
                linewidth=0.6,
                s=38,
                zorder=4,
            )
            ax.scatter(
                np.full(values.size, xpos) + np.linspace(-0.05, 0.05, values.size),
                values,
                color=color,
                marker=marker,
                s=8,
                alpha=0.32,
            )
        ax.set_xticks((0, 1), ("Same direction", "Opposite\ndirections"))
        ax.set_title(f"{chr(65 + col)}  {outcome}", fontweight="bold")
        grid(ax)
        if col == 0:
            ax.set_ylabel("MSE ratio: rUIP / rMAP\n(range and median)")
    save(fig, directory, "main4_joint_robustness_outcomes")
    return True


def make_joint_direction(data, directory):
    outcomes = normalise_outcomes(data)
    if not outcomes:
        return False
    fig, axes = plt.subplots(
        1,
        len(outcomes),
        figsize=(8, 3.15),
        sharey=True,
        squeeze=False,
        constrained_layout=True,
    )
    for col, (outcome, rows) in enumerate(outcomes.items()):
        ax = axes[0, col]
        ax.axhline(1, **REFERENCE)
        for direction, color, marker, label in DIRECTION_STYLES:
            groups = defaultdict(list)
            for row in rows:
                value, x = ruip_over_rmap(row), abs(number(row["delta"]))
                if (
                    is_joint(row)
                    and direction in row["direction"]
                    and np.isfinite(value)
                    and np.isfinite(x)
                ):
                    groups[x].append(value)
            if groups:
                xs = np.asarray(sorted(groups))
                med = np.asarray([np.median(groups[x]) for x in xs])
                low = np.asarray([np.min(groups[x]) for x in xs])
                high = np.asarray([np.max(groups[x]) for x in xs])
                ax.fill_between(xs, low, high, color=color, alpha=0.12, linewidth=0)
                ax.plot(
                    xs,
                    med,
                    color=color,
                    marker=marker,
                    linestyle="-",
                    linewidth=1.5,
                    markersize=4,
                    label=label,
                )
        ax.set_title(f"{chr(65 + col)}  {outcome}", fontweight="bold")
        ax.set_xlabel(r"Absolute focal departure $|\delta|$")
        grid(ax)
        if col == 0:
            ax.set_ylabel("Median MSE ratio: rUIP / rMAP")
    legend_outside(fig, axes, 2)
    save(fig, directory, "main4_joint_by_direction")
    return True


LOCAL_POSITIVE_CONFLICT = "Local conflict (h1=+0.75)"


def rct_rates(row, field):
    return {canon(method): value for method, value in row.get(field, {}).items()}


def rct_drift_bounds(designs):
    drifts = [
        drift
        for design in designs
        for row in design.get("drift_grid", design.get("rows", []))
        if np.isfinite(drift := number(row.get("delta_G", row.get("d"))))
    ]
    return (min(drifts), max(drifts)) if drifts else None


def make_rct(data, directory):
    rct = data.get("block2_rct_operating_chars") or find_key(
        data, ("rct_operating_chars",)
    )
    if not isinstance(rct, dict) or not rct:
        return False
    by_size = {}
    for name, design in rct.items():
        config = design.get("config", {})
        by_size[config.get("n_C"), config.get("n_A")] = (name, design)
    sizes = ((10, 20), (20, 40))
    if not all(size in by_size for size in sizes):
        return False
    designs = [by_size[size] for size in sizes]
    bounds = rct_drift_bounds(design for _, design in designs)
    if bounds is None:
        return False
    conflict_labels = {
        "Local conflict (h1=-0.75)": "Local\n(-0.75)",
        LOCAL_POSITIVE_CONFLICT: "Local\n(+0.75)",
        "Joint same-sign (dg=-0.25, d1=-0.75)": "Joint",
    }
    conflicts = {
        row["scenario"]: row for row in designs[1][1].get("extra_conflicts", [])
    }
    if not conflict_labels.keys() <= conflicts.keys():
        return False
    conflict_rows = [conflicts[scenario] for scenario in conflict_labels]

    lo, hi = bounds
    padding = 0.02 * max(hi - lo, 1)
    methods = (
        "rUIP",
        "rUIP_pi35",
        "rMAP",
        "rMAP_matched",
        "t_rMAP_matched",
        "MEM_matched",
        "NIP",
    )
    fields = ("type1", "power")
    fig, axes = plt.subplots(
        2,
        3,
        figsize=(8.2, 4.95),
        gridspec_kw={"width_ratios": [1.15, 1.15, 0.95]},
        sharex="col",
        sharey="row",
        constrained_layout=True,
    )
    axes[0, 0].set_ylim(0, 0.145)
    axes[0, 0].set_yticks((0, 0.025, 0.05, 0.075, 0.10, 0.125))
    axes[0, 0].set_ylabel("Type I error (%)")
    axes[1, 0].set_ylim(0.30, 0.90)
    axes[1, 0].set_yticks(np.linspace(0.30, 0.90, 7))
    axes[1, 0].set_ylabel("Power (%)")
    for row in axes:
        row[0].yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{100 * y:g}"))
        for ax in row:
            grid(ax)
    for ax in axes[0]:
        ax.axhline(0.025, **REFERENCE)

    for col, (name, design) in enumerate(designs):
        rows = design.get("drift_grid", design.get("rows", []))
        for r, field in enumerate(fields):
            ax = axes[r, col]
            series = defaultdict(list)
            for row in rows:
                x = number(row.get("delta_G", row.get("d")))
                for method, value in rct_rates(row, field).items():
                    y = coverage(value)
                    if method in methods and np.isfinite(x) and np.isfinite(y):
                        series[method].append((x, y))
            for offset, method_name in enumerate(methods):
                points = series[method_name]
                if points:
                    x, y = np.asarray(sorted(points)).T
                    ax.plot(
                        x, y, markevery=(offset % 3, 3), **method_style(method_name)
                    )
        title = design["config"].get("name", name).replace("n_A=", "n_T=")
        title = re.sub(r"(n_[CT]=\d+)", r"$\1$", title)
        axes[0, col].set_title(f"{chr(65 + col)}  {title}", fontweight="bold")
        axes[1, col].set_xlabel(r"Shared historical-control drift $\Delta_G$")
        axes[1, col].set_xticks(range(math.ceil(lo), math.floor(hi) + 1))
        axes[1, col].set_xlim(lo - padding, hi + padding)

    x = np.arange(len(conflict_rows))
    conflict_methods = [
        method
        for method in methods
        if method != "NIP"
        and any(
            method in rct_rates(row, field) for row in conflict_rows for field in fields
        )
    ]
    dx = np.linspace(-0.27, 0.27, len(conflict_methods))
    for ax, field in zip(axes[:, 2], fields, strict=True):
        ax.axvspan(0.5, 1.5, color="#F3F4F6", zorder=0)
        ax.axhline(
            coverage(rct_rates(conflict_rows[0], field)["NIP"]), **method_style("NIP")
        )
        for method, offset in zip(conflict_methods, dx, strict=True):
            style = method_style(method, point=True)
            style["markersize"] = 5.8 if method == "rUIP" else 5.2
            values = [
                coverage(rct_rates(row, field).get(method)) for row in conflict_rows
            ]
            ax.plot(x + offset, values, **style)
    axes[0, 2].set_title("C  Local & joint (Moderate)", fontweight="bold")
    axes[1, 2].set_xticks(x, labels=list(conflict_labels.values()))
    axes[1, 2].set_xlim(-0.32, 2.32)
    axes[1, 2].set_xlabel("Conflict regime")

    legend_outside(fig, axes, 4)
    save(fig, directory, "rct_operating_chars")
    return True


def heatmap_text_color(rgba):
    """Match the cell fill using WCAG relative luminance and a 4.5:1 minimum."""
    rgb = np.array(rgba[:3])
    linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    luminance = linear @ np.array([0.2126, 0.7152, 0.0722])
    if (luminance + 0.05) / 0.05561 >= 4.5:  # Near-black #111111.
        return "#111111"
    return "white" if 1.05 / (luminance + 0.05) >= 4.5 else "#000000"


def make_fair_runtime(data, directory):
    fair = data.get("block3_fair_comparators") or find_key(data, ("fair_comparators",))
    runtime = (data.get("block4_sensitivity_and_runtime") or {}).get(
        "runtime_scaling"
    ) or find_key(data, ("runtime_scaling",))
    if not isinstance(fair, dict) or not isinstance(runtime, list):
        return False

    fig = plt.figure(figsize=(7.8, 3.85), layout="constrained")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.85, 0.06, 1.15], wspace=0.14)
    heatmap = fig.add_subplot(gs[0, 0])
    cax = fig.add_subplot(gs[0, 1])
    ax = fig.add_subplot(gs[0, 2])

    methods = (
        "rUIP",
        "rMAP_matched",
        "t_rMAP_matched",
        "rMAP",
        "t_rMAP",
        "CP_cal",
        "MEM_matched",
        "MEM",
        "HS_PB",
        "rUIP_local",
    )
    scenario_labels = {
        "Agreement": "Agree",
        "Shared shift (+0.30)": "Shift\n+0.30",
        "Shared shift (+0.60)": "Shift\n+0.60",
        "Shared shift (+0.90)": "Shift\n+0.90",
        "Local conflict": "Local\n+0.75",
        "Joint same-sign": "Joint\nsame",
        "Shifted majority": "Shift\nmaj.",
    }
    norm = TwoSlopeNorm(vmin=0.25, vcenter=1.0, vmax=2.30)
    cmap = matplotlib.colormaps["RdBu_r"]
    payload = fair["J_100"]
    scenarios = [
        next(row for row in payload["scenarios"] if row["scenario"].startswith(prefix))
        for prefix in scenario_labels
    ]
    metrics = [{canon(k): v for k, v in row["metrics"].items()} for row in scenarios]
    values = np.array(
        [
            [metric(scenario[method], "mse_ratio") for scenario in metrics]
            for method in methods
        ]
    )
    means = values.mean(axis=1)
    cells = np.column_stack((values, means))
    mesh = heatmap.pcolormesh(
        np.arange(cells.shape[1] + 1) - 0.5,
        np.arange(cells.shape[0] + 1) - 0.5,
        cells,
        cmap=cmap,
        norm=norm,
        edgecolors="white",
        linewidth=0.3,
    )
    best_displayed = f"{means.min():.2f}"
    for (row, col), val in np.ndenumerate(cells):
        displayed = f"{val:.2f}"
        heatmap.text(
            col,
            row,
            displayed,
            ha="center",
            va="center",
            fontsize=7.4,
            color=heatmap_text_color(cmap(norm(val))),
            fontweight="bold"
            if row == 0 or (col == len(scenarios) and displayed == best_displayed)
            else "normal",
        )
    heatmap.axvline(len(scenarios) - 0.5, color="#5C6269", linewidth=0.7)
    heatmap.add_patch(
        Rectangle(
            (-0.5, -0.5),
            cells.shape[1],
            1,
            fill=False,
            edgecolor=STYLE["rUIP"][0],
            linewidth=1.6,
            clip_on=False,
            zorder=4,
        )
    )
    heatmap.set_title(f"A  $J={payload['J']}$", fontweight="bold")
    heatmap.set_xticks(
        range(cells.shape[1]), (*scenario_labels.values(), "Mean"), fontsize=6.8
    )
    heatmap.tick_params(axis="both", length=0, pad=4)
    for spine in heatmap.spines.values():
        spine.set_visible(False)
    heatmap.set_yticks(
        range(len(methods)), [STYLE[m][3] for m in methods], fontsize=7.2
    )
    # Method swatches carry the shared styles. Cell fill encodes MSE only.
    for y, method in enumerate(methods):
        heatmap.plot(
            [-1.13, -0.91, -0.69], [y] * 3, markevery=[1], **method_style(method)
        )
    heatmap.set_xlim(-1.27, cells.shape[1] - 0.5)
    heatmap.get_yticklabels()[0].set_color(STYLE["rUIP"][0])
    heatmap.get_yticklabels()[0].set_fontweight("bold")
    heatmap.set_ylim(len(methods) - 0.5, -0.5)
    colorbar = fig.colorbar(
        mesh, cax=cax, extend="both", ticks=(0.25, 0.5, 1.0, 1.5, 2.3)
    )
    colorbar.set_label("MSE relative to NIP")
    colorbar.solids.set_rasterized(False)

    for method, key, detail in (
        ("rUIP", "rUIP_dp_ms", r"$O(K^2)$ DP"),
        ("rMAP", "rMAP_ms", "1D quadrature"),
        ("MEM", "MEM_2powK_ms", r"$O(2^K)$ subset enumeration"),
        ("MEM_factorized", "MEM_ms", "(factorized, Gaussian)"),
    ):
        points = sorted(
            (x, y)
            for row in runtime
            if np.isfinite(x := number(row.get("K")))
            and np.isfinite(y := number(row.get(key)))
            and y > 0
        )
        if points:
            x, y = np.asarray(points).T
            appearance = method_style(method)
            appearance["label"] += f" {detail}"
            if key == "MEM_ms":
                appearance.update(
                    markerfacecolor="white",
                    markersize=3.3,
                    # Keep the exact endpoint where the two runtimes nearly coincide.
                    markevery=np.flatnonzero(x != 50).tolist(),
                )
            ax.plot(x, y, **appearance)
    ax.set_yscale("log")
    ax.set_xticks((1, 5, 10, 15, 25, 50))
    ax.set_xlabel(r"Historical studies $K$")
    ax.set_ylabel("Median runtime (ms)")
    ax.set_title("B  Runtime scaling", fontweight="bold")
    grid(ax)
    # Reserve room above the curves for the four legend labels and the note.
    bottom, top = ax.get_ylim()
    ax.set_ylim(bottom, top * (top / bottom) ** 0.43)
    ax.legend(
        loc="upper left",
        frameon=False,
        fontsize=6.8,
        handlelength=1.7,
        handletextpad=0.5,
        borderpad=0.3,
        borderaxespad=0.4,
    )
    if any(
        number(row.get("K")) >= 25 and row.get("MEM_2powK_ms") is None
        for row in runtime
    ):
        ax.text(
            0.03,
            0.72,
            "MEM enumeration\n" r"intractable for $K \geq 25$",
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=7,
            color="#41464C",
        )
    save(fig, directory, "fair_comparators_and_runtime")
    return True


def make_weights(data, directory):
    rows = data["block6_tri_outcome_benchmark"]["borrowing_weights"]["curves"]
    profiles = (
        ("standard", "Standard precision"),
        ("high_precision", "High precision"),
    )
    floor_styles = {
        "rUIP": method_style("rUIP"),
        "rUIP_floor0": method_style("rUIP_floor0"),
        "rMAP": method_style("rMAP_design_floor"),
    }
    source_styles = {
        "W1": dict(
            color="#111827", marker="H", linestyle="-", label=r"$W_1$ (focal source)"
        ),
        "W2": dict(
            color="#6B7280",
            marker="s",
            linestyle="--",
            markerfacecolor="white",
            label=r"$W_2$",
        ),
        "W3": dict(
            color="#9CA3AF",
            marker="^",
            linestyle="-.",
            markerfacecolor="white",
            label=r"$W_3$",
        ),
    }
    fig, axes = plt.subplots(
        2, 2, figsize=(7.65, 5.12), sharey="row", layout="constrained"
    )
    for col, (profile, profile_label) in enumerate(profiles):
        subset = [row for row in rows if row["profile"] == profile]
        ax = axes[0, col]
        for method, appearance in floor_styles.items():
            points = sorted(
                (row["delta_G"], row["alpha_bar"])
                for row in subset
                if row["method"] == method and np.isclose(row["focal_delta"], 0)
            )
            if not points:
                raise ValueError(
                    f"Missing shared-shift borrowing weights for {profile}/{method}"
                )
            x, y = np.asarray(points).T
            ax.plot(x, y, **{"markersize": 3.8, "linewidth": 1.25, **appearance})
        ax.set_title(f"{chr(65 + col)}  {profile_label}", fontweight="bold")
        ax.set_xlabel(r"Shared shift $\Delta_G$")
        grid(ax)

        ax = axes[1, col]
        focal = [
            row
            for row in subset
            if row["method"] == "rUIP" and np.isclose(row["delta_G"], 0)
        ]
        for name, appearance in source_styles.items():
            points = sorted((row["focal_delta"], row[name]) for row in focal)
            if not points:
                raise ValueError(
                    f"Missing focal borrowing weights for {profile}/{name}"
                )
            x, y = np.asarray(points).T
            ax.plot(x, y, markersize=3.8, linewidth=1.25, **appearance)
        ax.set_title(f"{chr(67 + col)}  {profile_label}", fontweight="bold")
        ax.set_xlabel(r"Focal-source shift $\delta_1$")
        grid(ax)
    for row in axes:
        row[0].set_ylim(bottom=0)
    axes[0, 0].set_ylabel(r"Historical borrowing fraction $\bar{\alpha}$")
    axes[1, 0].set_ylabel("rUIP source weight")
    legend_outside(fig, axes[0], 3, loc="outside upper center")
    legend_outside(fig, axes[1], 3)
    save(fig, directory, "main4_borrowing_weights")
    return True


def normalise_apps(data):
    exact = data.get("block7_clinical_semisynthetic")
    apps = (
        exact.get("applications")
        if isinstance(exact, dict)
        else find_key(data, ("applications", "clinical_applications"))
    )
    if not isinstance(apps, dict):
        return {}
    result = {}
    aliases = {
        "shared_shift": ("shared_shift", "shared", "global_shift"),
        "varying_truth": ("varying_truth", "truth_shift", "current_truth"),
        "focal_source": ("focal_source", "focal", "source_shift"),
    }
    for name, payload in apps.items():
        if not isinstance(payload, dict):
            continue
        app = {}
        for section, keys in aliases.items():
            rows = next(
                (payload[k] for k in keys if isinstance(payload.get(k), list)), []
            )
            clean = []
            for source in rows:
                if not isinstance(source, dict):
                    continue
                row = dict(source)
                methods = row.get("methods", row.get("metrics", {}))
                if not isinstance(methods, dict):
                    continue
                row["methods"] = {
                    canon(k): v for k, v in methods.items() if isinstance(v, dict)
                }
                row["d"] = number(row.get("d", row.get("delta", row.get("shift"))))
                row["source"] = str(
                    row.get(
                        "source",
                        row.get("focal_source", row.get("historical_source", "")),
                    )
                )
                row["profile"] = "standard"
                clean.append(row)
            app[section] = clean
        if app["shared_shift"] or app["varying_truth"] or app["focal_source"]:
            result[CLINICAL_TITLES.get(str(name).upper(), str(name))] = app
    return {
        name: result[name]
        for name in dict.fromkeys((*CLINICAL_TITLES.values(), *result))
        if name in result
    }


def make_clinical(data, directory):
    apps = normalise_apps(data)
    if not apps:
        return False
    fig, axes = plt.subplots(
        2,
        len(apps),
        figsize=(8.2, 4.55),
        sharex="col",
        squeeze=False,
        constrained_layout=True,
    )
    for col, (name, app) in enumerate(apps.items()):
        rows = app["shared_shift"]
        available = {m for x in rows for m in x["methods"]}
        methods = [m for m in ("rUIP", "rMAP_matched", "rMAP", "NIP") if m in available]
        for r, field in enumerate(("mse_ratio", "coverage")):
            ax = axes[r, col]
            ax.axhline(1 if r == 0 else 0.95, **REFERENCE)
            plot_lines(ax, rows, methods, "d", field)
            grid(ax)
            if r == 0:
                ax.set_title(f"{chr(65 + col)}  {name}", fontweight="bold")
            else:
                ax.set_xlabel("Applied shared shift")
        if col == 0:
            axes[0, col].set_ylabel("MSE relative to NIP")
            axes[1, col].set_ylabel("Coverage")
    legend_outside(fig, axes, 4)
    save(fig, directory, "main4_clinical_shift")
    return True


def make_focal(data, directory):
    apps = normalise_apps(data)
    if not apps:
        return False
    fig, axes = plt.subplots(
        2,
        len(apps),
        figsize=(8.2, 4.55),
        sharex="row",
        sharey="row",
        squeeze=False,
        constrained_layout=True,
    )
    for col, (name, app) in enumerate(apps.items()):
        for panel, (section, xlabel) in enumerate(
            (
                ("varying_truth", "Current-truth shift (SE units)"),
                ("focal_source", "Focal historical-source shift (SE units)"),
            )
        ):
            ax = axes[panel, col]
            rows = app[section]
            available = {method for row in rows for method in row["methods"]}
            methods = [
                method
                for method in ("rUIP", "rMAP_matched", "rMAP", "NIP")
                if method in available
            ]
            ax.axhline(1, **REFERENCE)
            plot_lines(ax, rows, methods, "d", "mse_ratio")
            grid(ax)
            if panel == 0:
                ax.set_title(f"{chr(65 + col)}  {name}", fontweight="bold")
            ax.set_xlabel(xlabel)
            if col == 0:
                ax.set_ylabel(
                    "Varying truth\nMSE relative to NIP"
                    if panel == 0
                    else "Focal source\nMSE relative to NIP"
                )
    legend_outside(fig, axes, 4)
    save(fig, directory, "main4_focal_source")
    return True


def pareto_frontier(points, *, maximize_y=False):
    # Break x ties by the better y so only strict improvements enter the frontier.
    direction = -1 if maximize_y else 1
    frontier = []
    best_y = math.inf
    for x, y in sorted(set(points), key=lambda p: (p[0], direction * p[1])):
        if direction * y < best_y:
            frontier.append((x, y))
            best_y = direction * y
    return frontier


def label_pareto_points(ax, points, labels, markers):
    renderer = ax.figure.canvas.get_renderer()
    pt = renderer.points_to_pixels(1)
    interior = ax.bbox.padded(-3 * pt)
    occupied = [
        marker.get_window_extent(renderer).padded(1.5 * pt) for marker in markers
    ]
    text_boxes = [text.get_window_extent(renderer).padded(pt) for text in ax.texts]
    for inset in ax.child_axes:
        text_boxes.append(inset.get_tightbbox(renderer).padded(2 * pt))
    paths = [
        line.get_transform().transform_path(line.get_path())
        for line in ax.lines
        if line.get_linestyle() != "None"
    ]
    leaders = []
    offsets = sorted(
        ((dx, dy) for dx in range(-120, 121, 5) for dy in range(-165, 166, 5)),
        key=lambda offset: math.hypot(*offset),
    )
    for method, (label, preferred_offset) in labels.items():
        anchor = points[method]
        annotation = ax.annotate(
            label,
            anchor,
            xytext=preferred_offset,
            textcoords="offset points",
            va="center",
            fontsize=print_font_size(ax.figure),
            arrowprops=dict(
                arrowstyle="-", color="#888888", lw=0.5, shrinkA=2, shrinkB=3.5
            ),
            zorder=7,
        )
        annotation.set_in_layout(False)
        for dx, dy in (preferred_offset, *offsets):
            annotation.set_position((dx, dy))
            annotation.set_ha("left" if dx > 0 else "right" if dx < 0 else "center")
            annotation.update_positions(renderer)
            box = Text.get_window_extent(annotation, renderer)
            if (
                not interior.contains(*box.p0)
                or not interior.contains(*box.p1)
                or any(box.overlaps(other) for other in (*occupied, *text_boxes))
                or any(
                    path.intersects_bbox(box.padded(pt), filled=False)
                    for path in (*paths, *leaders)
                )
            ):
                continue
            arrow = annotation.arrow_patch
            leader_path = arrow.get_transform().transform_path(arrow.get_path())
            if any(
                leader_path.intersects_bbox(other, filled=False) for other in text_boxes
            ):
                continue
            if math.hypot(dx, dy) >= 10:
                leaders.append(leader_path)
            else:
                arrow.set_visible(False)
            text_boxes.append(box.padded(pt))
            break
        else:
            raise RuntimeError(
                f"Could not place Pareto label {label!r} in {ax.get_title(loc='left')}"
            )


_CLINICAL_SHORT_LABELS = {
    "NIP": "NIP",
    "rUIP": "rUIP",
    "rUIP_pi35": "rUIP (0.35)",
    "rMAP": "rMAP",
    "rMAP_matched": "rMAP-M",
    "CP_cal": "CP-cal",
    "MEM": "MEM",
    "MEM_matched": "MEM-M",
    "HS_PB": "HS-PB",
    "UIP": "UIP",
    "PP": "PP",
}
_OBSERVED_METHODS = (
    "NIP",
    "rUIP",
    "rUIP_pi35",
    "rMAP",
    "rMAP_matched",
    "CP_cal",
    "MEM_matched",
    "HS_PB",
    "PP",
)


def make_clinical_observed_diagnostics(data, directory):
    observed = data["block5_observed_clinical"]
    dep = observed["depression_observed"]
    uc = observed["ulcerative_colitis_observed"]["primary_integer_counts"]
    bc = observed["breast_cancer_observed"]
    neutral = "#4D4D4D"

    dep_names = ("Boulenger", "Mahableshwarkar", "Jacobsen", "McIntyre", "CCT-002")
    dep_mean = np.array([-7.09, -2.75, -3.64, -6.70, -2.40])
    dep_half_width = 1.96 * np.array([1.08, 1.21, 1.16, 0.88, 1.04])
    dep_history = list(
        zip(dep_mean, dep_mean - dep_half_width, dep_mean + dep_half_width)
    )
    uc_names = ("U-ACHIEVE Ph3 (7/154)", "U-ACHIEVE Ph2b (0/46)")
    uc_history = []
    for events, total in ((7, 154), (0, 46)):
        a, b = events + 0.5, total - events + 0.5
        uc_history.append(100 * np.r_[a / (a + b), beta.ppf([0.025, 0.975], a, b)])
    bc_names = ("B-31/N9831", "HERA")
    bc_history = [(0.67, 0.48, 0.93), (0.66, 0.47, 0.91)]

    panels = (
        (
            dep,
            dep_names,
            dep_history,
            "A  Depression\n    (CCT-004, MADRS diff.)",
            "MADRS difference",
            {},
        ),
        (
            uc,
            uc_names,
            uc_history,
            "B  Ulcerative colitis (U-ACCOMPLISH)\n"
            r"Historical intervals use Jeffreys $\mathrm{Beta}(x+0.5,n-x+0.5)$",
            "Placebo remission (%)",
            {"NIP": "NIP_Jeffreys", "rUIP": "rUIP_nu3"},
        ),
        (
            bc,
            bc_names,
            bc_history,
            "C  Breast cancer\n    (BCIRG 006, OS HR)",
            "Overall survival hazard ratio",
            {},
        ),
    )
    labels = {**_CLINICAL_SHORT_LABELS, "rMAP": "rMAP (0.8)"}
    # Two columns leave room for study names, intervals and a numeric column.
    fig, axes = plt.subplots(
        3,
        2,
        figsize=(8.8, 11.2),
        width_ratios=[1.65, 1],
        layout="constrained",
    )
    for column, (record, names, history, title, xlabel, aliases) in enumerate(panels):
        forest, conflict = axes[column]
        methods = record["methods"]
        if column == 0:
            estimates = [
                (v["mean"], v["lower"], v["upper"])
                for v in (methods[m] for m in _OBSERVED_METHODS)
            ]
        else:
            center, interval = (
                ("placebo_p_mean_pct", "placebo_p_ci_pct")
                if column == 1
                else ("hr_median", "hr_ci")
            )
            estimates = [
                (v[center], *v[interval])
                for v in (methods[aliases.get(m, m)] for m in _OBSERVED_METHODS)
            ]
        if column == 1:
            counts = (7, 174)
            nip = NonInformativePrior(outcome="binomial", backend="python").fit(
                [(7, 154), (0, 46)], counts
            )
            lo, hi = 100 * nip.quantile([0.025, 0.975], transform=True)
            mean = 100 * (counts[0] + 0.5) / (counts[1] + 1)
            estimates[0] = (mean, lo, hi)

        y_post = len(names) + 0.6 + np.arange(len(estimates))
        forest.axhline(len(names) - 0.2, color=neutral, linestyle="--", linewidth=0.6)
        forest.axvline(estimates[0][0], **REFERENCE)
        for y, (center, lo, hi) in enumerate(history):
            forest.errorbar(
                center,
                y,
                xerr=[[center - lo], [hi - center]],
                color=neutral,
                marker="s",
                linestyle="none",
                markersize=3.8,
                elinewidth=0.9,
                capsize=1.6,
            )
        for y, (center, lo, hi), method in zip(
            y_post, estimates, _OBSERVED_METHODS, strict=True
        ):
            style = method_style(method, point=True)
            style.update(markersize=4.5, markeredgecolor=style["color"])
            forest.errorbar(
                center,
                y,
                xerr=[[center - lo], [hi - center]],
                elinewidth=1.1,
                capsize=1.6,
                **style,
            )
        forest.set(title=title, ylim=(y_post[-1] + 0.65, -1.65))
        forest.set_yticks(
            [*range(len(names)), *y_post],
            [
                *names,
                *(
                    "NIP (Jeffreys)" if column == 1 and m == "NIP" else labels[m]
                    for m in _OBSERVED_METHODS
                ),
            ],
        )
        forest.tick_params(axis="y", length=0, pad=4)
        left, right = forest.get_xlim()
        if column == 1:
            left = 0
        elif column == 2:
            left, right = min(left, 0.35), max(right, 1.005)
            forest.axvline(1.0, color=neutral, linewidth=0.7)
        ticks = (
            np.arange(4, 11, 2) / 10
            if column == 2
            else (MaxNLocator(nbins=5).tick_values(left, right))
        )
        forest.set_xticks(ticks[(left <= ticks) & (ticks <= right)])
        # Reserve the right side for numbers and keep ticks under the intervals.
        plot_fraction = 0.54
        forest.set_xlim(left, left + (right - left) / plot_fraction)
        forest.spines["bottom"].set_bounds(left, right)
        forest.set_xlabel(xlabel, x=plot_fraction / 2)
        column_style = dict(
            transform=forest.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=7,
            color=neutral,
        )
        forest.text(0.98, -1.05, "Est. (95% int.)", **column_style)
        for y, (center, lo, hi) in zip(
            [*range(len(names)), *y_post],
            [*history, *estimates],
            strict=True,
        ):
            forest.text(0.98, y, f"{center:.2f} ({lo:.2f}, {hi:.2f})", **column_style)

        local = record["slab_probabilities"]
        probabilities = [*local, record["global_conflict_probability"]]
        bar_colors = ["#D55E00" if p >= 0.5 else "#0072B2" for p in local] + [neutral]
        y_conflict = [*range(len(names)), len(names) + 0.55]
        conflict.barh(
            y_conflict, probabilities, color=bar_colors, height=0.63, zorder=3
        )
        conflict.axhline(
            len(names) - 0.22, color=neutral, linestyle="--", linewidth=0.6
        )
        conflict.axvline(0.50, **REFERENCE, zorder=2)
        conflict.text(
            0.50,
            0.94,
            "Prior = 0.50",
            transform=conflict.get_xaxis_transform(),
            ha="center",
            va="center",
            fontsize=7,
            color=neutral,
            bbox=dict(facecolor="white", edgecolor="none", pad=1),
        )
        for y, p in zip(y_conflict, probabilities, strict=True):
            inside = p > 0.88
            conflict.annotate(
                f"{p:.3f}",
                (p, y),
                xytext=(-3 if inside else 3, 0),
                textcoords="offset points",
                va="center",
                ha="right" if inside else "left",
                fontsize=7.3,
                color="white" if inside else neutral,
            )
        conflict.set(
            title=f"{'DEF'[column]}  rUIP conflict diagnostics",
            xlabel="Posterior conflict probability",
            xlim=(0, 1.05),
            ylim=(y_conflict[-1] + 0.65, -1.15),
        )
        conflict.set_yticks(y_conflict, [*names, "Global conflict"])
        conflict.set_xticks(np.linspace(0, 1, 6))
        conflict.tick_params(axis="y", length=0, pad=4)
        conflict.grid(axis="x", color="#E5E5E5", linewidth=0.55)

    fig.legend(
        handles=[
            Patch(facecolor="#0072B2", label="Study-specific departure (<0.50)"),
            Patch(facecolor="#D55E00", label="Study-specific departure (>=0.50)"),
            Patch(facecolor=neutral, label="Shared departure"),
        ],
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    save(fig, directory, "clinical_observed_diagnostics")
    return True


def _clinical_log_ticks(ax, ticks):
    ax.set_yscale("log")
    low, high = ax.get_ylim()
    ax.set_yticks([tick for tick in ticks if low <= tick <= high])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.1f}"))
    ax.yaxis.set_minor_formatter(NullFormatter())


def make_clinical_plasmode_tradeoff(data, directory):
    plasmode = data["block7_clinical_semisynthetic"]["plasmode_unified"]
    apps = plasmode["applications"]
    methods = plasmode["methods"]
    fig, axes = plt.subplots(2, 3, figsize=(9.6, 8.45), layout="constrained")
    panels = (
        ("CCT-004", "A  Depression (CCT-004)", "mse_ratio", "MADRS MSE"),
        (
            "U-ACCOMPLISH",
            "B  Ulcerative colitis\n(U-ACCOMPLISH)",
            "logodds_mse_ratio",
            "log-odds MSE",
        ),
        ("BCIRG006", "C  Breast cancer\n(BCIRG 006)", "mse_ratio", "log-HR MSE"),
    )
    label_inputs = []
    for ax, (trial, title, field, risk) in zip(axes[0], panels, strict=True):
        summary = apps[trial]["summary"]
        points = {
            m: (summary[m][f"observed_{field}"], summary[m][f"shared_peak_{field}"])
            for m in methods
        }
        markers = []
        for method, point in points.items():
            style = method_style(method, point=True)
            style.update(markersize=4.9, markeredgecolor=style["color"])
            markers.append(ax.plot(*point, **style)[0])
        frontier = pareto_frontier(points.values())
        ax.plot(
            *zip(*frontier), color="#707070", linestyle="--", linewidth=0.9, zorder=2
        )
        ax.set(
            title=title,
            xlabel=f"Observed-history {risk}\n(relative to NIP)",
            ylabel=f"Peak shared-shift {risk}\n(relative to NIP)",
        )
        ax.margins(x=0.16, y=0.15)
        if trial != "U-ACCOMPLISH":
            _clinical_log_ticks(
                ax, (1.0, 1.2, 1.5, 2.0, 3.0, 5.0, 7.0 if trial == "CCT-004" else 8.0)
            )
        ax.annotate(
            "Better",
            xy=(0.10, 0.10),
            xytext=(0.24, 0.18),
            xycoords="axes fraction",
            ha="center",
            va="center",
            color="#606060",
            fontsize=6.8,
            arrowprops=dict(arrowstyle="->", color="#606060", lw=0.65),
        ).set_in_layout(False)
        # Place the longest labels first in dense clusters.
        label_order = sorted(
            points, key=lambda method: -len(_CLINICAL_SHORT_LABELS[method])
        )
        offsets = {}
        if trial == "U-ACCOMPLISH":
            offsets = {"HS_PB": (-7, -5), "rUIP": (-7, 0)}
        if trial == "BCIRG006":
            offsets = {"rMAP": (9, -11), "rMAP_matched": (-9, -12), "rUIP": (-9, 8)}
            # Magnify the nearly coincident estimates at their original coordinates.
            cluster = ("rMAP_matched", "rMAP", "rUIP", "rUIP_pi35")
            inset = ax.inset_axes((0.55, 0.54, 0.42, 0.38))
            for method in cluster:
                style = method_style(method, point=True)
                style["markersize"] = 4.2
                inset.plot(*points[method], **style)
            inset.set_title("Detail", pad=3)
            inset.xaxis.set_major_locator(MaxNLocator(nbins=2, prune="both"))
            inset.yaxis.set_major_locator(MaxNLocator(nbins=2, prune="both"))
            inset.tick_params(length=2, pad=1)
            inset.margins(0.17)
        labels = {
            m: (_CLINICAL_SHORT_LABELS[m], offsets.get(m, (6, 0))) for m in label_order
        }
        label_inputs.append((ax, points, labels, markers))

    profiles = (
        (
            "CCT-004",
            "focal_source",
            "mse_ratio",
            "D  Depression\nFocal McIntyre shift",
            "MADRS MSE relative to NIP",
            (
                "rUIP",
                "rUIP_pi35",
                "rMAP",
                "rMAP_matched",
                "MEM_matched",
                "UIP",
                "PP",
                "NIP",
            ),
        ),
        (
            "U-ACCOMPLISH",
            "shared_shift",
            "coverage_pct",
            "E  Ulcerative colitis:\n    exact shared-shift coverage",
            "95% CrI coverage (%)",
            (
                "rUIP",
                "rUIP_pi35",
                "rMAP",
                "rMAP_matched",
                "MEM",
                "MEM_matched",
                "HS_PB",
                "PP",
                "CP_cal",
                "NIP",
            ),
        ),
        (
            "BCIRG006",
            "shared_shift",
            "mse_ratio",
            "F  Breast cancer\nShared-shift log-HR MSE",
            "Log-HR MSE relative to NIP",
            (
                "rUIP",
                "rUIP_pi35",
                "rMAP",
                "rMAP_matched",
                "CP_cal",
                "MEM",
                "MEM_matched",
                "HS_PB",
                "UIP",
                "PP",
                "NIP",
            ),
        ),
    )
    for ax, (trial, regime, field, title, ylabel, roster) in zip(
        axes[1], profiles, strict=True
    ):
        rows = apps[trial][regime]
        shifts = [row["d"] for row in rows]
        is_coverage = field == "coverage_pct"
        if is_coverage:
            ax.axhline(95, **REFERENCE, zorder=1)
        for method in roster:
            values = [row["methods"][method][field] for row in rows]
            style = method_style(method)
            style["label"] = _CLINICAL_SHORT_LABELS[method]
            if method == "NIP":
                ax.axhline(values[0], **style)
            else:
                ax.plot(shifts, values, **style)
        ax.set(
            title=title,
            xlabel="Historical shift\n(current-study SE)",
            ylabel=ylabel,
            xlim=(shifts[0] - 0.22, shifts[-1] + 0.22),
            xticks=shifts,
        )
        if is_coverage:
            ax.set_ylim(33, 100)
            ax.text(
                0.5,
                0.06,
                "rUIP (0.35), rMAP and\nrMAP-M coincide",
                transform=ax.transAxes,
                ha="center",
                va="bottom",
                color="#606060",
            )
        if trial == "BCIRG006":
            _clinical_log_ticks(ax, (0.4, 0.6, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0))
        grid(ax)

    handles = [
        Line2D(
            [], [], **{**method_style(method), "label": _CLINICAL_SHORT_LABELS[method]}
        )
        for method in methods
    ]
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=6,
        frameon=False,
        handlelength=2.5,
    )
    apply_print_type(fig)
    fig.canvas.draw()
    fig.set_layout_engine("none")
    for ax, points, labels, markers in label_inputs:
        label_pareto_points(ax, points, labels, markers)
    save(fig, directory, "clinical_plasmode_tradeoff")
    return True


def rct_conflict_points(design):
    """Pair each fit's peak shared-drift error with its positive-outlier power."""
    powers = next(
        (
            rct_rates(row, "power")
            for row in design.get("extra_conflicts", [])
            if row["scenario"] == LOCAL_POSITIVE_CONFLICT
        ),
        {},
    )
    peaks = defaultdict(list)
    for row in design.get("drift_grid", design.get("rows", [])):
        for method, value in rct_rates(row, "type1").items():
            rate = coverage(value)
            if 0 <= rate <= 1:
                peaks[method].append(rate)
    return {
        method: (100 * max(peaks[method]), 100 * power)
        for method, value in powers.items()
        if peaks.get(method) and 0 <= (power := coverage(value)) <= 1
    }


def make_pareto(data, directory):
    benchmark_methods = ("NIP", "PP", "CP", "rMAP", "rMAP_matched", "UIP", "rUIP")
    outcome_stats = defaultdict(list)
    outcomes = normalise_outcomes(data)
    for outcome in ("Continuous", "Binary", "Survival"):
        primary = [
            row for row in outcomes.get(outcome, []) if row.get("stratum") != "stress"
        ]
        for method in benchmark_methods:
            ratios = defaultdict(list)
            for row in primary:
                ratio = metric(row["methods"].get(method, {}), "mse_ratio")
                if np.isfinite(ratio) and ratio > 0:
                    ratios[row["family"]].append(ratio)
            if ratios["local"] and ratios["shared"]:
                outcome_stats[method].append(
                    (np.mean(ratios["local"]), max(ratios["shared"]))
                )
    benchmark = {
        method: tuple(np.mean(stats, axis=0)) for method, stats in outcome_stats.items()
    }

    fair = data.get("block3_fair_comparators", {})
    j_key = "J_100" if "J_100" in fair else next(iter(fair), "J_100")
    local, shared = {}, defaultdict(list)
    for row in fair.get(j_key, {}).get("scenarios", []):
        scenario = row["scenario"].lower()
        for key, values in row["metrics"].items():
            method = canon(key)
            ratio = metric(values, "mse_ratio")
            if np.isfinite(ratio) and ratio > 0:
                if "local" in scenario:
                    local[method] = ratio
                elif "shared" in scenario:
                    shared[method].append(ratio)
    comparators = {
        method: (ratio, max(shared[method]))
        for method, ratio in local.items()
        if shared[method]
    }

    designs = data.get("block2_rct_operating_chars", {})
    design = next(
        (
            design
            for design in designs.values()
            if (
                design.get("config", {}).get("n_C"),
                design.get("config", {}).get("n_A"),
            )
            == (20, 40)
        ),
        {},
    )
    rct = rct_conflict_points(design)
    if not (benchmark and comparators and rct):
        return False

    frontier_style = dict(
        linestyle="--", color="#536373", linewidth=1.0, zorder=2, dash_capstyle="butt"
    )
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(8.8, 6.15), layout="constrained")
    panels = ((a, benchmark), (b, comparators), (c, rct))
    markers = []
    for ax, points in panels:
        markers.append(
            [
                ax.plot(*points[method], **method_style(method, point=True))[0]
                for method in ordered(points)
            ]
        )
    key_methods = ("rUIP", "rUIP_pi35", "rUIP_pi80", "rMAP", "MEM", "NIP")
    handles = [
        Line2D([], [], **method_style(method, point=True)) for method in key_methods
    ]
    handles[1].set_label("rUIP (0.35)")
    handles[2].set_label("rUIP (0.80)")
    handles.append(Line2D([], [], label="Pareto frontier", **frontier_style))
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=4,
        frameon=False,
        title="rMAP-T targets ESS (A)   •   rMAP-M matches agreement ESS (B, C)",
        title_fontsize=7,
    )

    for ax, points in panels:
        frontier = pareto_frontier(points.values(), maximize_y=ax is c)
        ax.plot(*zip(*frontier), label="Pareto frontier", **frontier_style)
        grid(ax)
    for ax, points, xlim, yticks in (
        (a, benchmark, (0.52, 1.08), (1.0, 1.2, 1.5, 2.0, 3.0, 5.0)),
        (b, comparators, (0.12, 1.85), (1.0, 1.3, 1.7, 2.5, 4.5)),
    ):
        xs, ys = zip(*points.values())
        margin = 0.035 * (xlim[1] - xlim[0])
        ax.set_xlim(min(xlim[0], min(xs) - margin), max(xlim[1], max(xs) + margin))
        ax.set_yscale("log")
        ax.set_yticks(yticks)
        ax.set_ylim(min(0.89, min(ys) / 1.1), max(yticks[-1], max(ys)) * 1.15)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:.1f}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.axvline(1, **REFERENCE)
        ax.axhline(1, **REFERENCE)
        ax.set_xlabel("Local-conflict MSE\n(relative to NIP)")
        ax.set_ylabel("Worst shared-shift risk\n(MSE relative to NIP)")
    a.set_ylabel("Mean peak shared-shift MSE (rel. to NIP)")
    a.set_title("A  Tri-outcome\nLocal vs. shared conflict", fontweight="bold")
    b.set_title(
        f"B  Agreement-matched\n(J = {j_key.removeprefix('J_')})", fontweight="bold"
    )

    config = design.get("config", {})
    title = r"C  Two-arm RCT"
    if "n_C" in config and "n_A" in config:
        title += f"\n({config['n_C']} control, {config['n_A']} treatment)"
    c.set_title(title, fontweight="bold")
    xs, ys = zip(*rct.values())
    if min(xs) > 0:
        c.set_xscale("log")
        c.set_xticks((2.5, 5, 10, 20, 40, 65))
        c.set_xlim(min(2.2, min(xs) / 1.13), max(72, max(xs) * 1.10))
    else:
        c.set_xlim(min(xs) - 2, max(xs) + 5)
    c.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    c.xaxis.set_minor_formatter(NullFormatter())
    c.set_ylim(min(54, min(ys) - 1.5), max(93, max(ys) + 1.5))
    c.axvline(2.5, **REFERENCE)
    if "NIP" in rct:
        c.axhline(rct["NIP"][1], **REFERENCE)
    xlabel = "Peak global type I error (%)"
    bounds = rct_drift_bounds((design,))
    if bounds is not None:
        lo, hi = bounds
        xlabel += f"\n(Shared drifts {lo:g} to {hi:g})"
    c.set_xlabel(xlabel)
    c.set_ylabel("Local-conflict power (%)\n(Departure +0.75)")

    for ax, y, dy in ((a, 0.10, 9), (b, 0.10, 9), (c, 0.90, -9)):
        ax.annotate(
            "Better",
            (0.055, y),
            xycoords="axes fraction",
            xytext=(12, dy),
            textcoords="offset points",
            color=REFERENCE["color"],
            fontsize=6.5,
            arrowprops=dict(arrowstyle="->", color=REFERENCE["color"], lw=0.6),
        )

    short_labels = {
        "rUIP_pi35": "rUIP (0.35)",
        "rUIP_pi80": "rUIP (0.80)",
        "rMAP_matched": "rMAP-M",
        "t_rMAP_matched": "t-rMAP-M",
        "rMAP_w50": "rMAP (0.5)",
        "CP_cal": "CP-cal",
        "MEM_matched": "MEM-M",
        "rMAP": "rMAP",
        "NIP": "NIP",
    }
    benchmark_offsets = {
        "rUIP": (9, 8),
        "rMAP_matched": (9, -10),
        "rMAP": (8, 7),
        "UIP": (-8, 6),
        "PP": (8, 0),
        "CP": (0, 14),
        "NIP": (7, 5),
    }
    comparator_offsets = {
        "rMAP": (11, 8),
        "t_rMAP": (-12, 24),
        "rMAP_matched": (13, -6),
        "t_rMAP_matched": (-10, -17),
        "rUIP": (-8, -6),
        "NIP": (7, 5),
        "CP_cal": (-8, 10),
        "MEM_matched": (-8, 3),
        "HS_PB": (8, 0),
        "rUIP_local": (9, -7),
        "MEM": (8, 4),
    }
    rct_offsets = {
        "MEM_matched": (9, -14),
        "rUIP_pi35": (0, 17),
        "rUIP": (14, -3),
        "rUIP_pi80": (8, 13),
        "NIP": (0, -11),
        "rMAP_matched": (-8, -15),
        "rMAP_w50": (0, -21),
        "rMAP": (0, -11),
        "CP_cal": (9, 0),
        "UIP": (24, 11),
        "HS_PB": (9, -6),
        "rUIP_local": (-9, 6),
        "MEM": (-8, 0),
    }
    apply_print_type(fig)
    fig.canvas.draw()
    fig.set_layout_engine("none")
    for (ax, points), offsets, panel_markers in zip(
        panels,
        (benchmark_offsets, comparator_offsets, rct_offsets),
        markers,
        strict=True,
    ):
        panel_labels = short_labels.copy()
        if ax is a:
            panel_labels["rMAP_matched"] = "rMAP-T"
        if ax is c:
            panel_labels["rMAP"] = "rMAP (0.8)"
        labels = {
            method: (
                panel_labels.get(method, STYLE[method][3]),
                offsets.get(method, (8, 6)),
            )
            for method in dict.fromkeys((*offsets, *ordered(points)))
            if method in points
        }
        label_pareto_points(ax, points, labels, panel_markers)
    save(fig, directory, "pareto_precision_robustness")
    return True


def make_dag(data, directory):
    """Draw the rUIP hierarchy and the design inputs that calibrate its scales."""
    fig = plt.figure(figsize=(8.6, 3.85), facecolor="white")
    # Use inches as drawing coordinates to keep circles and diamonds undistorted.
    ax = fig.add_axes((0.10 / 8.6, 0.39 / 3.85, 8.40 / 8.6, 3.36 / 3.85))
    ax.set(xlim=(0, 8.40), ylim=(0, 3.36))
    ax.set_axis_off()

    for bounds, fill, edge, width in (
        ((0.03, 0.13, 3.96, 3.18), "#EEF6FB", "#7AB0D4", 0.8),
        ((4.73, 1.52, 3.64, 1.79), "#FDF5EB", "#D9A066", 0.8),
        ((0.20, 0.31, 3.66, 1.97), "none", "#005A8D", 0.9),
    ):
        x, y, w, h = bounds
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0,rounding_size=0.09",
                facecolor=fill,
                edgecolor=edge,
                linewidth=width,
                zorder=1,
            )
        )

    def label(x, y, text, *, color="#333333", size=8, align="center", weight="normal"):
        ax.text(
            x,
            y,
            text,
            color=color,
            fontsize=size,
            ha=align,
            va="center",
            fontweight=weight,
            zorder=5,
        )

    label(
        0.20,
        3.12,
        "Local conflict layer",
        color="#005A8D",
        size=9.5,
        align="left",
        weight="bold",
    )
    label(
        8.19,
        3.12,
        "Global transport layer",
        color="#9E4700",
        size=9.5,
        align="right",
        weight="bold",
    )
    label(0.35, 0.47, r"$k = 1, \ldots, K$", color="#005A8D", align="left")

    def node_shape(kind, center, *, accent=OI["blue"], scale=1):
        x, y = center
        if kind == "fixed":
            return FancyBboxPatch(
                (x - 0.32 * scale, y - 0.119 * scale),
                0.64 * scale,
                0.238 * scale,
                boxstyle=f"round,pad=0,rounding_size={0.045 * scale}",
                facecolor="#F4F6F8",
                edgecolor="#555555",
                linewidth=0.9,
            )
        if kind == "deterministic":
            r = 0.194 * scale
            return Polygon(
                ((x - r, y), (x, y + r), (x + r, y), (x, y - r)),
                facecolor="#FFFDF5",
                edgecolor=accent,
                linewidth=1.15,
            )
        return Circle(
            center,
            0.153 * scale,
            facecolor="#D9DCE0" if kind == "observed" else "white",
            edgecolor="#222222",
            linewidth=1.1,
        )

    nodes = {}
    for name, symbol, center, kind, accent in (
        ("p_L", r"$p_L$", (0.65, 2.72), "latent", OI["blue"]),
        ("I_s", r"$I_*,\,s_*$", (1.66, 2.72), "fixed", OI["blue"]),
        ("Z_k", r"$Z_k$", (0.65, 1.31), "latent", OI["blue"]),
        ("lambda_k", r"$\lambda_k$", (0.65, 0.74), "latent", OI["blue"]),
        ("T_k", r"$T_k$", (1.66, 1.31), "deterministic", OI["blue"]),
        ("U_k", r"$U_k$", (2.57, 1.31), "latent", OI["blue"]),
        ("J_n", r"$J_k,\,n_k$", (3.49, 1.96), "fixed", OI["blue"]),
        ("h_k", r"$h_k$", (3.49, 1.31), "observed", OI["blue"]),
        ("mu", r"$\mu$", (4.33, 1.31), "latent", OI["blue"]),
        ("theta", r"$\theta$", (5.43, 1.31), "deterministic", OI["blue"]),
        ("D", r"$\mathcal{D}$", (7.89, 0.66), "observed", OI["blue"]),
        ("pi_0", r"$\pi_0$", (5.15, 2.20), "fixed", OI["red"]),
        ("n_D", r"$n_{\mathcal{D}}$", (6.03, 3.06), "fixed", OI["red"]),
        ("v_sigma", r"$v_0,\,\sigma_G$", (7.30, 2.72), "fixed", OI["red"]),
        ("Z_G", r"$Z_G$", (5.98, 2.20), "latent", OI["red"]),
        ("lambda_G", r"$\lambda_G$", (7.91, 2.32), "latent", OI["red"]),
        ("T_G", r"$T_G$", (6.94, 2.20), "deterministic", OI["red"]),
        ("G", r"$G$", (5.72, 1.74), "latent", OI["red"]),
    ):
        patch = node_shape(kind, center, accent=accent)
        patch.set_zorder(4)
        ax.add_patch(patch)
        nodes[name] = (center, patch)
        label(*center, symbol, color="#222222", size=10)

    for x, y, note in (
        (0.65, 2.97, r"$\mathrm{Beta}(1,1)$"),
        (1.66, 2.97, "Weighted median"),
        (3.04, 2.97, r"$s_* = I_*^{-1/2}$"),
        (0.65, 1.03, r"$\mathrm{Bern}(p_L)$"),
        (1.43, 0.64, r"$\mathrm{Gamma}(\nu/2,\nu/2)$"),
        (1.66, 1.00, r"$Z_k s_*^2/\lambda_k$"),
        (2.57, 1.03, r"$N(0,T_k)$"),
        (3.38, 1.02, r"$N(\mu + U_k,J_k^{-1})$"),
        (4.33, 1.03, r"Flat $\mathrm{d}\mu$"),
        (4.33, 0.82, r"$f_{\mathcal{H}}(\mu)$"),
        (5.43, 1.00, r"$\theta = \mu - G$"),
        (5.43, 0.78, r"$\pi_{\mathcal{H}}(\theta)$"),
        (6.76, 1.16, r"$L_{\mathcal{D}}(\theta)$"),
        (5.98, 2.49, r"$\mathrm{Bern}(1-\pi_0)$"),
        (7.79, 2.04, r"$\mathrm{Gamma}(\nu/2,\nu/2)$"),
        (7.19, 1.82, r"$v_0 + Z_G \sigma_G^2/\lambda_G$"),
        (6.57, 1.65, r"$N(0,T_G)$, density $g$"),
    ):
        label(x, y, note)

    def arrow(start, end, *, calibration=False, **kwargs):
        return FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=8,
            color="#666666" if calibration else "#222222",
            linewidth=0.8 if calibration else 0.95,
            linestyle="--" if calibration else "-",
            **kwargs,
        )

    for calibration, edges in (
        (
            False,
            (
                ("p_L", "Z_k"),
                ("Z_k", "T_k"),
                ("lambda_k", "T_k"),
                ("I_s", "T_k"),
                ("T_k", "U_k"),
                ("U_k", "h_k"),
                ("J_n", "h_k"),
                ("mu", "h_k"),
                ("mu", "theta"),
                ("pi_0", "Z_G"),
                ("Z_G", "T_G"),
                ("lambda_G", "T_G"),
                ("v_sigma", "T_G"),
                ("T_G", "G"),
                ("G", "theta"),
                ("theta", "D"),
            ),
        ),
        (True, (("J_n", "I_s"), ("I_s", "v_sigma"), ("n_D", "v_sigma"))),
    ):
        for source, target in edges:
            start, source_patch = nodes[source]
            end, target_patch = nodes[target]
            ax.add_patch(
                arrow(
                    start,
                    end,
                    calibration=calibration,
                    patchA=source_patch,
                    patchB=target_patch,
                    shrinkA=2,
                    shrinkB=2,
                    zorder=3,
                )
            )

    kinds = (
        "observed",
        "latent",
        "deterministic",
        "fixed",
        "dependency",
        "calibration",
    )
    handles = {
        kind: (
            node_shape(kind, (0, 0))
            if kind in kinds[:4]
            else arrow((0, 0), (1, 0), calibration=kind == "calibration")
        )
        for kind in kinds
    }
    legend_kinds = {handle: kind for kind, handle in handles.items()}

    def legend_patch(legend, orig_handle, xdescent, ydescent, width, height, fontsize):
        kind = legend_kinds[orig_handle]
        x, y = width / 2 - xdescent, height / 2 - ydescent
        if kind in kinds[:4]:
            return node_shape(kind, (x, y), scale=height / 0.39)
        return arrow(
            (x - width / 2, y),
            (x + width / 2, y),
            calibration=kind == "calibration",
            shrinkA=0,
            shrinkB=0,
        )

    fig.legend(
        handles.values(),
        (
            "Observed data",
            "Latent variable",
            "Deterministic node",
            "Fixed design input",
            "Model dependency",
            "Scale calibration",
        ),
        handler_map={
            handle: HandlerPatch(patch_func=legend_patch) for handle in handles.values()
        },
        loc="lower center",
        bbox_to_anchor=(0.5, 0.023),
        ncol=6,
        frameon=False,
        fontsize=8,
        columnspacing=1.15,
        handletextpad=0.45,
        handlelength=2.25,
        handleheight=1.4,
        borderaxespad=0,
    )
    save(fig, directory, "ruip_plate_dag")
    return True


def validate_input(data):
    """Fail before rendering when any required evaluation blocks are absent."""
    missing = []
    required_blocks = (
        "block2_rct_operating_chars",
        "block3_fair_comparators",
        "block4_sensitivity_and_runtime",
        "block5_observed_clinical",
        "block6_tri_outcome_benchmark",
        "block7_clinical_semisynthetic",
    )
    for block in required_blocks:
        if not isinstance(data.get(block), dict):
            missing.append(block)

    block4 = data.get("block4_sensitivity_and_runtime", {})
    if isinstance(block4, dict) and not isinstance(block4.get("runtime_scaling"), list):
        missing.append("block4_sensitivity_and_runtime.runtime_scaling")

    block6 = data.get("block6_tri_outcome_benchmark", {})
    if isinstance(block6, dict):
        outcomes = block6.get("outcomes")
        if not isinstance(outcomes, dict):
            missing.append("block6_tri_outcome_benchmark.outcomes")
        elif any(name not in outcomes for name in ("Continuous", "Binary", "Survival")):
            missing.append(
                "block6_tri_outcome_benchmark.outcomes[Continuous,Binary,Survival]"
            )
        weights = block6.get("borrowing_weights")
        if not isinstance(weights, dict) or not isinstance(weights.get("curves"), list):
            missing.append("block6_tri_outcome_benchmark.borrowing_weights.curves")

    block7 = data.get("block7_clinical_semisynthetic", {})
    if isinstance(block7, dict):
        if not isinstance(block7.get("plasmode_unified"), dict):
            missing.append("block7_clinical_semisynthetic.plasmode_unified")
        applications = block7.get("applications")
        if not isinstance(applications, dict) or not applications:
            missing.append("block7_clinical_semisynthetic.applications")
        else:
            for name, application in applications.items():
                for section in ("shared_shift", "varying_truth", "focal_source"):
                    if not isinstance(application.get(section), list):
                        missing.append(
                            f"block7_clinical_semisynthetic.applications.{name}.{section}"
                        )

    if missing:
        raise SystemExit("Missing required figure input: " + ", ".join(missing))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_RES)
    parser.add_argument("--fig-dir", type=Path, default=DEFAULT_FIG_DIR)
    args = parser.parse_args()
    data = json.loads(args.input.read_text(encoding="utf-8"))
    validate_input(data)
    for name, design in data["block2_rct_operating_chars"].items():
        rows = design.get("drift_grid", design.get("rows", [])) + design.get(
            "extra_conflicts", []
        )
        if any(
            "t_rMAP_matched" not in rct_rates(row, field)
            for row in rows
            for field in ("type1", "power")
        ):
            warnings.warn(
                f"{name}: incomplete fixed-cutoff t_rMAP_matched operating characteristics.",
                stacklevel=1,
            )
    makers = (
        make_global,
        make_joint_ranges,
        make_rct,
        make_fair_runtime,
        make_weights,
        make_clinical,
        make_focal,
        make_clinical_observed_diagnostics,
        make_clinical_plasmode_tradeoff,
        lambda d, p: make_supp(d, p, "standard", "main4_s1_17_supp_standard"),
        lambda d, p: make_supp(d, p, "high_precision", "main4_s1_17_supp_high"),
        make_joint_direction,
        make_pareto,
        make_dag,
    )
    generated = sum(bool(fn(data, args.fig_dir)) for fn in makers)
    if generated != len(makers):
        raise RuntimeError(
            f"Figure rendering contract failed: generated {generated}/{len(makers)} figure pairs"
        )
    print(
        f"Generated {generated}/{len(makers)} figure pairs and "
        f"{len(OUTPUT_ALIASES)} filename alias in {args.fig_dir}"
    )


if __name__ == "__main__":
    main()
