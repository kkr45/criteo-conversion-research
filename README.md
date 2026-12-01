# Leakage-aware sponsored-search conversion research

**ANLY 530 | KA1 | Milestone 1** · Research design and feasibility
**ANLY 530 | KA1 | Milestone 2** · Research execution and preliminary findings — see
`research/KA1_Milestone_2_Progress_Report.docx` (1,169-word body, Week 12, 23 November 2026).
**ANLY 530 | KA2 | Final Research Paper** · Conference-style manuscript — see
`research/ANLY530_KA2_Final_Research_Paper.docx` (1 December 2026).

## KA2 final — headline result (executed 2026-12-01)
- Second independent sample (seed 531) reproduces Milestone 2: B-logistic test AP 0.9566, D-logistic
  0.1853, D-GBM 0.1878. Bootstrap 95% CIs (2,000 resamples): D-logistic 0.1810 [0.176, 0.187]
  (seed 530), 0.1853 [0.180, 0.191] (seed 531); price effect B−D 0.7744 [0.768, 0.780].
- Redesigned 30-day embargo (train < 3 Sep 2020, gap 30 days, test ≥ 3 Oct 2020, n = 182,907):
  D-logistic AP 0.1689, B-logistic 0.9529 — D holds up under the embargo.
- Practical value (seed-530 test, prevalence 9.91%): D-logistic precision@10% 0.2147 [0.207, 0.223],
  recall@10% 0.2167, lift 2.17; top decile converts at 21.5%. D-GBM: precision@10% 0.2220.
- D-GBM note: Milestone 2's two output directories disagreed (0.1856 in `outputs/` vs 0.1866 in
  `outputs_final/`); the Week 13 rerun reproduced 0.1856 twice and that value is cited.
- Files: `final_run.py`, `final_thoroughness.py`, `final_patch_weekly.py`, `build_final.py`,
  `outputs/metrics_final.json`, `outputs/final_run_log.txt`, `outputs/final_thoroughness_log.txt`,
  Figures 1–4 in `outputs/` (fig1_final_pr_curves, fig2_final_reliability_D, fig4_ap_ci,
  fig5_precision_at_k). Showcase: `ANLY530_KA2_Research_Showcase.pptx` (5 slides, Option 1 —
  narrated PowerPoint with camera; narration script in `ANLY530_KA2_Showcase_Narration_Script.md`
  and in the slides' speaker notes; `build_showcase.py` rebuilds the deck). Test-score CSVs used for bootstrapping are derived row-level outputs held
  locally and are NOT committed. Reproduction: 15,995,634 rows scanned per sample, 500,000-row
  samples, seeds 530 and 531, Python 3.12.3 / pandas 3.1.1 / scikit-learn 1.9.1; main run 1,127 s.

## Reproduce the KA2 final results
```bash
pip install -r requirements.txt
# Place the Criteo file at data/CriteoSearchData (tab-separated, as released).
# Or set CRITEO_DATA=/path/to/CriteoSearchData and FINAL_OUT=/path/to/outdir.
python final_run.py            # second seed, bootstrap CIs, embargo redesign, practical value
python final_thoroughness.py   # subgroups, operating point, duplicates, overlap, nb_clicks audit
python final_patch_weekly.py   # corrected weekly subgroup bins (see outputs/final_patch_log.txt)
python build_final.py          # rebuilds research/ANLY530_KA2_Final_Research_Paper.docx from outputs/metrics_final.json
```
`final_run.py` reuses the Milestone 2 pipeline by import (`milestone2_run.py`); see its header for
the exact task list (second seed, bootstrap CIs, rolling D windows, embargo redesign, practical
value, single-feature diagnostics). `final_thoroughness.py` adds subgroups, the validation-chosen
operating point, duplicate sensitivity, sample overlap, and the `nb_clicks_1week` timing audit.
Paths in these scripts are relative to the repository root (overridable with `CRITEO_DATA` /
`FINAL_OUT`); the copies that actually produced the reported numbers used absolute paths on the
author's machine and are preserved in the run logs.

## Milestone 2 — headline result (executed 2026-11-23, test n = 100,000, prevalence 9.91%)
- `product_price` is a third outcome-derived field Milestone 1 missed: exactly 0.0 for every
  non-conversion, positive for 93.38% of conversions; alone it gives test AP 0.9401.
- Arm A (leakage diagnostic) test AP 0.9962; Arm B (Milestone 1 baseline) 0.9553; Arm C 0.9552;
  **Arm D (defensible, B minus `product_price`) 0.1810**; Arm E (categorical only) 0.1809.
  GBM matches logistic regression within 0.006 AP in every arm. Honest leakage drop (A−D) 0.8152;
  price effect (B−D) 0.7744.
- Files: `milestone2_run.py`, `diagnose_b_driver.py`, `d_sensitivity.py`, `build_report.py`,
  `notebooks/03_milestone2_ablations.ipynb` (+ executed copy), `outputs/metrics_milestone2.json`,
  `outputs/run_log.txt`, Figures 1–3 in `outputs/`. Reproduction: 15,995,634 rows scanned, 500,000-row
  sample, seed 530, chronological 60/20/20 splits, Python 3.12.3 / pandas 3.1.1 / scikit-learn 1.9.1.

## Research questions
- RQ1: How much do post-outcome fields inflate reported performance?
- RQ2: How does chronological evaluation compare with random splitting?
- RQ3: Are gains in ranking also gains in probability calibration?

Read the research protocol in `research/KA1_Milestone_1_Research_Protocol.docx`.

## Data and terms
Criteo Sponsored Search Conversion Log; each record is a click, binary `Sale` outcome within a **30-day** attribution window; 90 days of anonymized, subsampled logs. Publisher dataset page: https://ailab.criteo.com/criteo-sponsored-search-conversion-log-dataset/ . **Review the publisher's terms before use. Never commit the raw dataset or a row-level sample.** The official original is tab-separated (`CriteoSearchData`); any converted `.csv` can use commas. All model input columns should be assessed for actual availability at prediction time. Hashed identifiers are not plain-text identities, but still require responsible handling.

## Run locally
```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```
Place the downloaded file in `data/`, e.g. `data/CriteoSearchData` (tab-separated) or `data/criteo.csv` (comma-separated). In each notebook, change the `DATA_PATH` cell, then **Run All**. The exploratory notebook scans the full dataset, retaining up to 500,000 uniformly selected records by random priorities (not the first 500,000 clicks), and may take time/memory for a 6.4 GB text file. To run faster, point to an existing local sample and set `SAMPLE_ROWS` accordingly; document its selection mechanism.

## Files
- `notebooks/01_eda_and_leakage_audit.ipynb`: local schema, missingness, label prevalence, timestamp coverage, leakage proof, diagnostics.
- `notebooks/02_chronological_baseline.ipynb`: strict click-time feature logistic baseline, chronological holdout, calibration/PR metrics, and optional diagnostic leakage comparison.
- `milestone2_run.py`: Milestone 2 analysis — RQ1 audit (incl. the `product_price` audit), arms A–E, HistGradientBoosting, calibration, rolling windows, label-gap sweep; writes `outputs/metrics_milestone2.json`, `run_log.txt`, Figures 1–3.
- `notebooks/03_milestone2_ablations.ipynb` (+ `03_milestone2_ablations_executed.ipynb`): the same analysis as a notebook; `diagnose_b_driver.py` isolates what drives Arm B; `d_sensitivity.py` repeats calibration/windows/gaps on Arm D; `build_report.py` builds the Milestone 2 report from `outputs/metrics_milestone2.json`.
- `src/data_utils.py`: bounded sampling, guarded predictor selection, chronological splitting.
- `tests/test_data_utils.py`: synthetic non-sensitive verification.
- `research/references.md`: source links; `research/protocol_word_count.txt`: word-count audit.

## Key safeguards
1. Never include `Sale`, `SalesAmountInEuro`, `time_delay_for_conversion`, or `product_price` among valid predictors. `product_price` is exactly 0.0 for every non-conversion in the released file (diagnosed in Milestone 2), so it is outcome-derived as released, whatever a real-world price would be.
2. Do not normalize/encode outside of training-fold pipelines.
3. Keep test data untouched until model selection is done.
4. Treat historical splits as **retrospective**: click-time separation does not by itself guarantee that 30-day labels would have matured at train time. A 30-day gap sensitivity analysis is proposed, not asserted to solve all label-timing uncertainty.
5. Report **average precision** (non-interpolated scikit-learn AP), not a trapezoidal PR-area under the same name. Report positive prevalence and calibration.
6. Milestone 2's results are executed findings on the 500,000-row seed-530 sample (see
`outputs/metrics_milestone2.json`), not design claims. The executed notebook reproduces every
metric to within 0.001 AP.

## Reproduction record
Record input basename, number of scanned rows, sample selection, SHA256 checksum (optional for large data), timestamps, seed=530, Python and library versions, split boundaries, selected columns, and metrics. Save only aggregate outputs, not row-level source data.

## Timing
Week 10: protocol, local EDA, baselines. Week 11: model/regime controls. Week 12: ablations, metrics, interpretation. Week 13: final paper and 5-minute presentation.

## Contribution
Individual project; contributing student performs data analysis, experiment design, coding, verification, manuscript, repository and oral presentation. Replace with named/team-specific roles if a team is formed. Follow course disclosure rules for research-assistance tools.
