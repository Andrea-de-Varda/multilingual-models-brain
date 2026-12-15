# Study I BRAIN-02

BRAIN-02A compares one linguistic and encoding record per language–passage pair. BRAIN-02B relates linguistic features to retrospective strict baseline errors on a language/TR grid. BRAIN-02C measures incremental held-out prediction under fixed nested Ridge comparisons. The frozen protocol is in [frozen specification](../../../../study_i_configs/pos_valence/analysis_spec.json), and the completed results and interpretation are in the experiment log in the local historical archive.

## Reproduce from repository root

Use the frozen specification from study_i_configs/pos_valence. Select complete baseline, temporal, contextual and positivity runs. The input-only check verifies consumed scientific artifacts. The archive option also checks diagnostics and original bundle integrity without fitting.

```powershell
python -m study_i_brain.linguistic --historical --verify-inputs --run-dir runs/study_i/brain02-input-check
python -m study_i_brain.linguistic --historical --verify-archive --run-dir runs/study_i/brain02-archive-check
```

For new fits, supply the four named prerequisite runs and omit the verification-only flag. CPU is the verified full reference. Optional CUDA uses the GPU for the embedding spectrum and CPU for small Ridge updates.

[Run selection and environment](../../../../docs/STUDY_I_REPRODUCTION.md) · [Shared encoding interface](../../../../docs/STUDY_I_SHARED_INFRASTRUCTURE.md)

## Output schemas

| Output | Grain and interpretation |
|---|---|
| `run_manifest.json` | Input manifest bindings, complete population counts, baseline replay tolerances as observed, and checksums for code and outputs. |
| `language_inventory.csv` | One row per language. Word-level POS and lexical coverage, sentence-level coverage, score ranks, source controls, response reliability, encoding metrics and passage/quality metadata. Exact score summaries remain in `language_inventory_exact.csv` locally. |
| `language_associations.csv` | Predictor, outcome, sensitivity and effective language count. Spearman and complementary Pearson with paired-language percentile intervals. Asymptotic Spearman p-values and Holm adjustment apply to the three primary comparisons. `language_leave_one_out.csv` gives the same associations for each omitted language. |
| `temporal_associations.csv` | Group-centered slopes in original predictor units. A positive primary slope denotes higher absolute response-normalized error. `temporal_by_language_leave_one_out.csv` gives each within-language effect and the pooled effect leaving that language out. |
| `temporal_boundary_missingness.csv` | One row per language and sentence scoring method. Withheld trial counts, retained or valid-score TRs, true no-event TRs, retained score failures and lexical coverage. A withheld contribution can share a TR with a retained event. |
| `encoding_configuration_registry.csv` | Ordered model inputs, nominal dimensions, representation variant and matched control. POS omits NOUN and retains distinct AUX and VERB proportions. Training-inactive dimensions vary by fold. |
| `encoding_by_participant.csv`, `encoding_by_language.csv`, `encoding_summary.csv` | Concatenated standardized and raw Pearson, raw MAE, RMSE and R². The language statistic averages two participant evaluations, and the summary averages languages equally. Missing Pearson values denote undefined correlations, including standardized MEAN predictions. |
| `encoding_paired_comparisons.csv`, `encoding_paired_by_language.csv`, `encoding_sensitivities.csv` | Paired language deltas and 95% percentile intervals over languages. A positive delta denotes improved Pearson or R², or decreased MAE/RMSE. `improved` counts strictly positive deltas. One-language Spanish slices have no interval. |
| `encoding_alphas.csv`, `feature_preprocessing_inactive_counts.csv`, `encoding_baseline_replay.csv` | Selected alpha counts per original fit unit, counts of inactive columns across partitions, and numerical checks against the frozen baseline. Exact per-fold preprocessing diagnostics are in `feature_preprocessing_folds.csv.gz` locally. |

New runs write these tables to their ignored private directory. Historical originals remain under `annotations/study_i/valence/.local/brain_encoding/linguistic_analysis/`. The `oof_predictions.csv.gz` table is keyed by scope, condition, layer, configuration, variant, language, participant, TR and outer fold. `baseline_participant_errors.csv.gz` preserves the frozen prediction/error join and common participant denominator. `temporal_join.csv.gz` preserves exact score means and matched error outcomes by language and TR. The participant-level metrics are private. The notebook template reads aggregate tables.

Temporal cluster intervals resample complete language records. The complementary conditional block bootstrap resamples the ten original contiguous 13-TR blocks with replacement inside each language and re-estimates the within-language centered effect. The encodings use training-only transforms in all five inner partitions and the outer refit. Descriptive intervals have 2,000 draws and use seed 42. Sensitivity intervals and small counts should be read alongside the original design and annotation limitations.
