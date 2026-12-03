# rUIP

rUIP (robust unit information prior) is a Python package for Bayesian borrowing from multiple historical studies. It estimates a single current-study parameter and accounts for two sources of disagreement: a shift shared by the historical studies relative to the current population, and departures specific to individual studies. The prior uses historical estimates, their information, and a current-study design count specified independently of the outcomes. The current likelihood updates the prior. The package supports Gaussian means, binomial probabilities, and two-arm Cox hazard ratios.

## Installation

Clone the repository and install it from the project root. The package requires Python 3.11 or later. The default build uses a C compiler. For a compiler-free installation, run the commands below.

```powershell
git clone https://github.com/BobZhangHT/rUIP.git
cd rUIP
python -m venv .venv
$env:RUIP_PURE_PYTHON = "1"
.\.venv\Scripts\python.exe -m pip install ".[test]"
```

On macOS or Linux, use `RUIP_PURE_PYTHON=1 .venv/bin/python -m pip install ".[test]"` after creating the environment. For a C-enabled build, leave `RUIP_PURE_PYTHON` unset and use a configured compiler. On Windows with MinGW-w64 GCC, set `CC=gcc` in the build environment. Use `backend="c"` to require the native extension, or `backend="python"` to select the Python implementation explicitly.

## Analyze your data

This synthetic example borrows from three historical cohorts to estimate a current event probability.

```python
from ruip import DesignInformation, RUIP

design = DesignInformation(
    sample_size=20,
    provenance="Prespecified current cohort size",
)
model = RUIP("binomial", backend="python").fit_history(
    events=[12, 15, 10],
    n=[50, 60, 40],
    design=design,
)
posterior = model.update(events=6, n=20)

print(posterior.summary())
print(posterior.quantile([0.025, 0.50, 0.975], transform=True))
print(posterior.borrowing_summary())
draws = posterior.sample(1000, random_state=42, transform=True)
```

`summary()` returns the posterior mean, standard deviation, median, and 95% equal-tail credible interval on the analysis scale. Here the analysis scale is log odds. `transform=True` returns probability-scale quantiles and draws for binomial data and hazard-ratio-scale quantiles and draws for Cox data.

| Outcome | Historical input to `fit_history` | Concurrent input to `update` |
| --- | --- | --- |
| Continuous (`normal`) | Study means `means`, sample sizes `n`, and known outcome `variance` (scalar or one per study) | Sample `mean`, `n`, and known outcome `variance` |
| Binary (`binomial`) | Event counts `events` and denominators `n` | Event count `events` and denominator `n` |
| Survival (`cox`) | Log hazard ratios `h`, positive observed information `J`, and enrolled counts `n` | Individual `time`, `event`, and `treatment` values for a two-arm Cox partial likelihood with Breslow ties |

Match the estimand across studies. Use an outcome-independent sample size for `DesignInformation` and record where it came from. For a control-arm estimand, use the appropriate control-arm design count. For a two-arm log hazard ratio, use the count for both arms. Pass `design` explicitly whenever the design count differs from the likelihood denominator or the analysis has an adaptive design. `RUIP.cox_history_summary(time, event, treatment)` computes a historical log hazard ratio and information from individual records.

Run `python scripts/smoke.py --backend python --replicates 1` with the environment's interpreter to exercise one synthetic example per outcome. For a C-enabled install, use `--backend c` and run `python -m pytest -q tests clinical` after installing the `test` extra. For a compiler-free install, exclude the three tests that require the C extension.

```text
python -m pytest -q tests clinical -k 'not installed_c_and_python_posterior_parity and not ([0.0-c] or [-1000.0-c])'
```

## Reproduce the simulation study

The S1 study used 297 scenario cells with 1,000 paired replications per cell. Exact reproduction requires the separate frozen S1 support archive. It supplies the original Windows wheel, frozen simulation design and generators, and analysis code. The public repository contains the software and launcher. Access to the support archive is pending investigator authorization. See [Contact](#contact).

With the authorized support archive, use an approved 64-bit Windows host with CPython 3.12.10 and MinGW-w64 GCC 16.1.0 on PATH. Run these commands in PowerShell from the project root. Set `$support` to the path of the supplied archive. The extraction directory must be new.

```powershell
py -3.12 -m venv .s1env
$s1python = ".\.s1env\Scripts\python.exe"
$support = "../rUIP-0.3.0-S1-locked-support-PRIVATE.zip"
& $s1python scripts/s1.py unpack $support s1-runtime
& $s1python -m pip install -r requirements-study.txt s1-runtime/ruip-0.3.0-cp312-cp312-win_amd64.whl
& $s1python scripts/s1.py inspect s1-runtime
& $s1python scripts/s1.py check s1-runtime
& $s1python scripts/s1.py smoke s1-runtime
```

`inspect` checks the frozen files, design, and installed runtime fingerprints. `check` also verifies the runtime through native execution. `smoke` fits one dataset per endpoint from a separate readiness stream. The host must permit the original extension and the compiled comparison kernels. `smoke-reference` exercises the Python study path after inspecting the locked environment.

For a full reproduction after the checks pass, use a new checkpoint directory or resume a directory with the same run identity. Start the next command only if its predecessor succeeds.

```powershell
& $s1python scripts/s1.py run s1-runtime ../s1-checkpoints
& $s1python scripts/s1.py summarize s1-runtime ../s1-checkpoints ../s1-summaries
```

## Reproduce the clinical applications

The clinical scripts fit all six study methods to published aggregate data. The applications analyze week-24 Neuropsychiatric Inventory change in memantine trials, week-16 ASAS20 response in secukinumab trials, and all-cause mortality hazard ratios from nintedanib trials. The mortality case uses published adjusted log hazard ratios in a Gaussian working likelihood because the published reports provide aggregate estimates.

The [clinical input guide](clinical/README.md) identifies the source tables, JSON fields, and commands for the primary and sensitivity analyses. Assemble the JSON inputs from those sources or use the study inputs if the investigator supplies them. Use the same environment in which you installed rUIP. For example, after assembling the memantine input, run this command with that environment's interpreter.

```powershell
New-Item -ItemType Directory -Force ../clinical-output | Out-Null
python clinical/run_continuous_npi.py --input ../clinical-inputs/continuous_input.json --output ../clinical-output/continuous.json --backend python
```

Each output records the input hash and the numerical backend. On an approved host with the native extension, select `--backend c` to use the study backend.

## Contact

Contact [Hengtao Zhang (@BobZhangHT)](https://github.com/BobZhangHT) about the software or reproduction materials. Report software problems through [GitHub Issues](https://github.com/BobZhangHT/rUIP/issues).

Released under the [MIT License](LICENSE).
