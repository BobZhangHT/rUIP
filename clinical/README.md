# Clinical analyses

The programs reproduce the six-method analyses for the three clinical examples. Assemble the summary inputs from the cited first-party publications and regulatory documents, or use the investigator-approved aggregate input files if supplied separately. Each program accepts a UTF-8 JSON object. Supply a positive integer `n_D` for the outcome-independent design cohort and a nonempty string `design_provenance` identifying its source. Preserve source trial order and use distinct trial identifiers.

The distributed runners preserve the production analysis algorithms and add explicit external `--input` and `--output` paths plus `--backend` selection. The original clinical receipt authenticates the production-runner hashes and frozen results; it does not identify these distribution wrappers as the original production files. Reproduction runs should write to new output paths and compare against separately supplied frozen results. This source release contains code, software documentation, configuration and synthetic tests only. It contains no clinical data, generated results or audit records.

## Observed-case NPI change under memantine

Use MEM-MD-10 historical placebo and the Lu-99679 current memantine and placebo arms. Use the week-24 arithmetic mean change in total NPI for observed cases in the baseline MMSE 11–19 subgroup. IQWiG Table 11 identifies randomized subgroup counts. The sponsor's appendix provides the unadjusted observed-case means, standard deviations and counts on pages A75 and A77. [IQWiG Table 11](https://www.iqwig.de/download/a05-19c_abschlussbericht_memantin_bei_alzheimer_demenz.pdf#page=65), [sponsor NPI tables](https://www.iqwig.de/download/a05-19c_dwsvb_memantin_bei_alzheimer_demenz.pdf#page=120).

The top-level keys are `n_D`, `design_provenance`, `external_working_sd`, `source` and `current`. The source has `trial_id`, `n_randomized`, `n_observed`, `mean_change` and `sd`. The current object has `trial_id` and two arm objects, `active` and `placebo`, each with the four numeric fields. Set `n_D` to the target randomized placebo subgroup count and `external_working_sd` to the historical placebo SD. One run gives the active-minus-placebo NPI difference under both the primary and pooled-current-SD working variances.

## Week-16 ASAS20 response with secukinumab

Use MEASURE 2 and MEASURE 4 historical placebo and the MEASURE 5 current secukinumab 150 mg and placebo groups. Extract the week-16 standard ASAS20 responder numerator and analysis denominator before crossover, using nonresponder imputation. The MEASURE 5 protocol gives the primary placebo design count in sections 3.1 and 9.7. For the sensitivity analysis restrict all four arms to baseline TNFi-naive participants and use the corresponding randomized placebo subgroup count. The historical subgroup counts appear in Sieper Table 2 and Kivitz Table 3. Huang Supplementary Table 4 gives the current subgroup. [MEASURE 2 results](https://clinicaltrials.gov/study/NCT01649375?tab=results), [Sieper Table 2](https://doi.org/10.1136/annrheumdis-2016-210023), [Kivitz Tables 1–3](https://doi.org/10.1007/s40744-018-0123-5), [MEASURE 5 results](https://clinicaltrials.gov/study/NCT02896127?tab=results), [MEASURE 5 protocol](https://cdn.clinicaltrials.gov/large-docs/27/NCT02896127/Prot_000.pdf), [Huang and supplementary materials](https://doi.org/10.1097/CM9.0000000000001099).

Supply `n_D`, `design_provenance`, `sources` and `current`. Each of the two source objects has `trial_id`, `events` and `n`. The current object has `trial_id`, `active` and `placebo`. Each current arm has `events` and `n`. The current arms must have both responders and nonresponders for the flat log-odds reference. Use one input file for each population.

## Vital-status mortality HR with nintedanib

Use the separate TOMORROW and INPULSIS-1 trials as history and INPULSIS-2 as the current comparison. Use the individual adjusted 150 mg twice-daily versus placebo mortality HR and its 95% limits over approximately one year. FDA Summary Review Table 4 gives the vital-status analysis. FDA Statistical Review Tables 9 and 15 document populations and follow-up. The FDA pharmacology review records the planned replicate allocation at PDF page 115. For the sensitivity, keep INPULSIS-1 as the sole historical study. [FDA HR summaries](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2014/205832Orig1s000SumR.pdf#page=10), [FDA statistical review](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2014/205832Orig1s000StatR.pdf), [planned allocation](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2014/205832Orig1s000PharmR.pdf#page=115).

Supply `n_D`, `design_provenance`, `sources` and `current`. Each row has `trial_id`, `cohort_ids` (a one-element array identifying the independent randomization), `hr`, `lower` and `upper`. Source rows also require `n_enrolled` for the selected randomized arms, and the current row requires `n_analysis` for the reported HR. Keep the separate planned design count in `n_D`. The program takes the logarithm of the printed HR and computes its working SE from the log limits.

## Commands

From the code release directory, put the five input files in a sibling directory named `clinical-inputs`. Choose an output directory that you control. Run in the source installation environment on Windows PowerShell.

```powershell
$python = ".\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force ../clinical-output | Out-Null
& $python clinical/run_continuous_npi.py --input ../clinical-inputs/continuous_input.json --output ../clinical-output/continuous.json
& $python clinical/run_binary_asas20.py --input ../clinical-inputs/binary_primary_input.json --output ../clinical-output/binary_primary.json
& $python clinical/run_binary_asas20.py --input ../clinical-inputs/binary_tnfi_naive_input.json --output ../clinical-output/binary_tnfi_naive.json
& $python clinical/run_survival_summary.py --input ../clinical-inputs/survival_primary_input.json --output ../clinical-output/survival_primary.json
& $python clinical/run_survival_summary.py --input ../clinical-inputs/survival_replicate_input.json --output ../clinical-output/survival_replicate.json
```

Each result records the input SHA-256 and the rUIP numerical backend. Use `--backend c` on a host that permits the native extension to select the original clinical backend explicitly. The synthetic tests and `--backend python` also run with the reference implementation. The three `test_*.py` files in this directory provide runnable synthetic examples of every schema and invoke each command through its normal interface.
