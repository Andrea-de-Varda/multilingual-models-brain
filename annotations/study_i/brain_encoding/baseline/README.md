# Study I BRAIN-01 encoding baselines

BRAIN-01A reproduces the original network-average DistilmBERT WITHIN and multilingual multitrain ACROSS analyses. BRAIN-01B uses the same stimuli, responses and outer test blocks with explicit nested block validation and training-only preprocessing. All 12 Study I languages are retained. The predictors are cached DistilmBERT embeddings. The original result artifacts remain untouched.

## Reproduce from repository root

BRAIN-01 can use source-only timing with the original transcripts, fROI dictionary, trusted demo embedding files and author reference results. Supplying a selected temporal run also verifies the archived source-to-TR rows. Use distinct run roots for full and pilot. The author discrepancy command writes its results separately from the baseline.

```powershell
python -m study_i_brain --pilot --run-dir runs/study_i/baseline-pilot
python -m study_i_brain --run-dir runs/study_i/baseline
python -m study_i_brain.diagnostics --run-dir runs/study_i/baseline-diagnostics --input-run baseline=runs/study_i/baseline
```

[Run selection and environment](../../../../docs/STUDY_I_REPRODUCTION.md) · [Shared encoding interface](../../../../docs/STUDY_I_SHARED_INFRASTRUCTURE.md)

## Design and checks

- **Input shape.** The source dictionary contains 41 entries. Exactly the 12 Study I languages feed this analysis. Their 24 participant series yield 3,120 finite responses, with two participants in the dictionary’s original order per study language. The reference order determines the outer ACROSS design language order. The locally available DistilmBERT caches have seven layers indexed 0–6, 768 features and one row per eligible source row. The original source-row stream was checked after the demo’s special-character substitutions and whitespace split. The cached matrices carry no token identifiers or generation revision. The check verifies the input sequence convention and row count. The frozen cache hashes identify the actual inputs used.
- **BRAIN-01A.** Source-row timing assignments match frozen TR-01. Every aligned layer and language matches the unchanged demo. The original whole-record mean-imputation convention fills 35 empty language/TRs. Both outer scalers fit on the outer training partition. Installed Himalaya 0.4.6 KernelRidgeCV and RidgeCV use sequential five-fold KFold over ordered training rows, without fresh preprocessing per inner fold. In ACROSS that row-level split can separate duplicate stimulus embeddings from different participants. The original WITHIN design uses the kernel estimator. Full-language ACROSS uses the primal Ridge estimator at 2,574 training rows × 768 dimensions. The four-language pilot has 702 ACROSS training rows and uses the kernel estimator. It is a technical check on a smaller training population.
- **BRAIN-01B.** The 35 empty TR embeddings are retained as missing until preprocessing. Each inner fit imputes and scales from its own training rows, including target scaling. The original two-second blocks remain bound together across languages and participants. The nine available outer-training blocks are grouped chronologically into five inner validation groups of sizes 2, 2, 2, 2, 1. Alpha selection minimizes the unweighted mean of the five validation MSEs in the respective training-fitted target scales. Exact ties choose the smallest alpha. After selection, preprocessing is refit on the complete outer training partition. The float64 solver diagonalizes the smaller primal or dual linear Ridge system. Full-context cached embeddings still carry preceding-stimulus context across block boundaries. The strict pipeline addresses preprocessing and validation boundaries within that fixed embedding representation.
- **Evaluation.** The primary metric concatenates the ten held-out blocks in original TR order and calculates Pearson correlation on fold-standardized targets. The two WITHIN directions or two ACROSS participant evaluations are then equally averaged. Mean fold correlations do not enter the primary score. The raw-unit columns use the inverse transformation fitted on each outer training target. Standardized and raw concatenated correlations can differ because there are ten fold-specific target transforms. The original comparison applies the demo criterion `abs(mean difference) < 0.005`.
- **Original controls.** WITHIN rolls each complete participant response series before partitioning in the full code and demo. The full ACROSS null instead rolls each participant’s training and test vectors after selection of their temporal subsets. The 26, 52, 78 and 104 shifts are all multiples of the 13-TR test size, so the full ACROSS null leaves its test targets unchanged. The demo rolls the complete series first in ACROSS. BRAIN-01A follows the full analysis for comparison with the saved controls. The reported Fisher/Stouffer results preserve separately the fixed-layer comparison and the best-real versus best-layer-per-null comparison. Four shifts cannot resolve a fine empirical permutation p-value.

WITHIN fitting keeps the test participant’s data out of training within each evaluation direction. ACROSS holds out the target language and corresponding test block across every training language. The two test participants share a single ACROSS stimulus prediction at each target TR. Both evaluation rows link to the same fit ID.

## Output schemas

| File | Unit and use |
|---|---|
| `input_inventory.json` | Study and file language orders, participant IDs, response shape and dtypes, artifact hashes, checked embedding shapes and empty TR indices. |
| `reference_metrics.csv` | Author condition, layer, shift, language and saved correlations. ACROSS author files contain only averaged participant scores. |
| `original_reproduction_metrics.csv` | Real and shifted language-level reproduced scores, with both directional/participant correlations. |
| `original_reproduction_comparison.csv` | Per-language and overall differences from the author artifacts, including both direction differences where available. |
| `strict_baseline_metrics.csv`, `matched_layer_comparison.csv` | Strict and matched original/strict summaries. Raw-unit measures are separate from the primary standardized-target Pearson metric. |
| `layer_summary.csv` | Mean and population SD across languages, separated by experiment, condition, layer and shift. |
| `fold_assignments.csv`, `fold_coverage.csv` | Sequential outer/strict-inner TR membership and missing embedding row counts per completed configuration and fold. Original effective inner row slices are recorded in the manifest. |
| `alpha_selection_summary.csv` | Fit counts by alpha, with one ACROSS fit per language/fold/shift. |
| `fmri_reliability.csv` | Descriptive participant correlation, mean, SD, quantiles, lag-one, finite counts and distribution differences. This two-participant correlation is not a formal noise ceiling. |
| `circular_shift_summary.csv`, `circular_shift_significance.csv`, `circular_shift_procedures.json` | Null scores, fixed and layer-selected Fisher/Stouffer summaries, and an indexed procedure audit. |
| `numerical_discrepancy_audit.csv`, `numerical_discrepancy_folds.csv` | Separate single-target and precision replays for shifted per-language discrepancies outside the demo tolerance. The faithful results remain the primary comparison. |
| `run_manifest.json` | Configurations, checksums, runtime, estimator defaults, fold definitions and output counts. |

Ignored local artifacts under `annotations/study_i/valence/.local/brain_encoding/baseline/` retain `oof_predictions.csv`, participant scores, block metrics and fold-fit provenance. OOF rows identify experiment, condition, embedding, layer, shift, language, participant, outer fold and TR. They distinguish original observed response, the actual scoring target, standardized target and prediction, raw prediction and residuals. Use `language, tr_index` to join a fixed OOF configuration to TR-01 and retain participant or stimulus fit identity. No associations with linguistic features or residuals were examined.

See the [notebook template](../../../../notebooks/study_i_brain_encoding_baseline.ipynb), experiment log in the local historical archive and [original reproduction documentation](../../../../README.md#study-i). The BRAIN-02 extension has its own entry point and run directory.
