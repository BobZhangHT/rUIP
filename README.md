# rUIP

## Overview

The robust unit information prior (rUIP) estimates a scalar parameter in a current study using summaries from historical studies. It uses spike-and-slab components for shared shifts and study-specific departures. The same fitting interface supports continuous, binary, and survival outcomes.

| File | Contents |
| --- | --- |
| `methods.py` | rUIP, benchmark estimators, data containers, and numerical routines |
| `reproduce.py` | Simulations, clinical analyses, and JSON output |
| `figures.py` | Paper figures from the evaluation JSON |
| `core/recursion.c` | Optional C11 extension for numerical kernels |

## Installation

From the repository root, install with Python 3.11 or later and a C11 compiler. The default build tries to compile the extension.

```sh
python -m pip install ".[figures,test]"
python -c "from methods import resolve_backend; print(resolve_backend('c'))"
```

On Windows, the build uses MSVC by default. With MinGW-w64, set `$env:CC = "gcc"` in PowerShell before installing. The last command verifies that Python can load the extension.

For a compiler-free installation on macOS or Linux, set `RUIP_PURE_PYTHON=1` when installing.

```sh
RUIP_PURE_PYTHON=1 python -m pip install ".[figures,test]"
```

Set the same variable in PowerShell before running pip.

```powershell
$env:RUIP_PURE_PYTHON = "1"
python -m pip install ".[figures,test]"
Remove-Item Env:RUIP_PURE_PYTHON
```

For use in another project, copy `methods.py` and install NumPy, SciPy, and scikit-learn. The module runs on its own. The default backend `auto` uses the extension when available and otherwise uses Python. Select `backend="python"` to force Python or `backend="c"` to require the extension.

## Using rUIP on a New Application

Pass historical summaries and a current likelihood to `fit()`. Use the same estimand across studies and set `n_design` to the planned current enrollment for that estimand.

**Continuous outcome.** Supply sample means, sample sizes, and known outcome variances.

```python
from methods import CurrentData, HistoricalData, RUIP

history = HistoricalData(means=[0.0, 0.1], n=[20, 25], variance=1.0)
current = CurrentData(mean=0.2, n=12, variance=1.0)
fit = RUIP(outcome="normal").fit(history, current, n_design=10)
print(fit.summary())
```

**Binary outcome.** Supply event counts and denominators. The model fits on the log-odds scale. With `transform=True`, quantiles are on the probability scale.

```python
from methods import CurrentData, HistoricalData, RUIP

history = HistoricalData(events=[12, 15, 10], n=[50, 60, 40])
current = CurrentData(events=6, n=20)
fit = RUIP(outcome="binomial").fit(history, current, n_design=24)
print(fit.quantile([0.025, 0.5, 0.975], transform=True))
```

**Survival outcome.** Supply historical log hazard ratios, observed information, and two-arm enrollment. Use current event times and treatment indicators for a Cox partial likelihood with Breslow ties.

```python
from methods import CurrentData, HistoricalData, RUIP

history = HistoricalData(h=[-0.4, -0.3], J=[20.0, 25.0], n=[60, 70])
current = CurrentData(
    time=[1, 1, 2, 3, 4, 5, 6, 7],
    event=[1, 1, 1, 1, 0, 1, 0, 0],
    treatment=[0, 1, 1, 0, 0, 1, 1, 0],
)
fit = RUIP(outcome="cox").fit(history, current, n_design=10)
print(fit.quantile([0.025, 0.5, 0.975], transform=True))
```

Use `cox_history_summary(time, event, treatment)` to obtain historical `(h, J, n)` from individual records. With published current summaries, use `CurrentData(y=log_hr, J=information)` for a Gaussian working likelihood.

Each benchmark takes the same inputs. For example, compare the survival fit above with rMAP using the following code.

```python
from methods import RMAPPrior

benchmark = RMAPPrior(outcome="cox").fit(history, current, n_design=10)
print(benchmark.summary(transform=True))
```

Other benchmarks in `methods.py` are `NonInformativePrior`, `StudentTRMAPPrior`, `CommensuratePrior`, `NormalizedPowerPrior`, `MEMPrior`, `HorseshoePBPrior`, and `UIPPrior`. Use `prior_ess_` for the ELIR prior effective sample size and `summary()` for posterior estimates and intervals.

## Reproducing the Paper

Run these commands from the repository root. `--all` writes the evaluation JSON with the paper's eight default methods.

```sh
python reproduce.py --all
python figures.py --input results/sim_evaluation/evaluation_results.json --fig-dir manuscript/figures
python -m pytest -q tests/test_ruip.py
```

To run the simulations and clinical analyses separately, use the same JSON path for all three commands.

```sh
python reproduce.py --simulations
python reproduce.py --clinical
python reproduce.py --main9-refresh
```

`--simulations` runs Blocks 1–4, 6, and 8. `--clinical` runs the observed fits, sensitivities, and plasmodes. Use `--main9-refresh` to add the eight-method results to a complete production JSON. All reproduction commands accept `--backend auto|c|python` and an optional `--output PATH`.

```sh
python reproduce.py --smoke
python figures.py --input results/sim_evaluation/evaluation_smoke.json --fig-dir results/sim_evaluation/smoke_figures
```

The smoke run uses fewer Monte Carlo replicates and writes a separate JSON.

| Paper output | Evaluation block and figure file stem |
| --- | --- |
| Figure 1, prior hierarchy | `ruip_plate_dag` |
| Table 1 and Figure 3, primary simulations | Block 6, `main4_s1_17_global` |
| Table 2 and Figure 5, RCT operating characteristics | Block 2, `rct_operating_chars` (also `rct_operating_characteristics`) |
| Table 3, stress settings | Block 6 |
| Figures 2 and 4, trade-offs, comparators, and runtime | Blocks 2–4 and 6, `pareto_precision_robustness` and `fair_comparators_and_runtime` |
| Section 4 and Figures 6–7, observed applications and plasmodes | Blocks 1, 5, and 7, `clinical_observed_diagnostics` and `clinical_plasmode_tradeoff` |
| Supplementary Tables S1–S3 and borrowing-weight curves | Blocks 4, 6, and 8, `main4_borrowing_weights` |

The JSON also includes an `mcse_summary` for Tables 1–3 and the grid-refinement check for the UC count enumeration in Table S3.

## Contact & License

- **Corresponding author:** Huaqing Jin ([huaqingjin@mail.tsinghua.edu.cn](mailto:huaqingjin@mail.tsinghua.edu.cn))
- **Repository maintainer:** Hengtao Zhang ([@BobZhangHT](https://github.com/BobZhangHT))
- **Bug reports & questions:** [GitHub Issues](https://github.com/BobZhangHT/rUIP/issues)

Released under the [MIT License](LICENSE).
