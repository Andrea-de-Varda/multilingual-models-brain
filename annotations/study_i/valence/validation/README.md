# Study I independent lexical valence validation

This directory contains aggregate results. Native reference files, per-item ratings and examples with scores are under the ignored `../.local/validation/` tree. Earlier POS and valence snapshots are read as fixed inputs. The validation run checks Phase 1 file hashes, Phase 2 code and settings, NRC ZIP and member hashes, and the complete Phase 2 CSV against an offline reproduction.

## Reproduce from repository root

Supply the selected POS and lexical runs. Use offline mode for the pinned local resource files under the existing validation resource directory, or repeated --reference DATASET=LOCAL_FILE arguments for authorized copies. The parser verifies release-specific checksums. The registered publisher locations and filenames are in study_i_valence/validation/references.py. Historical mode verifies original code against the preservation snapshot.

```powershell
python -m study_i_valence.validation --offline --run-dir runs/study_i/val3 --input-run pos=runs/study_i/pos --input-run lexical=runs/study_i/lexical
```

[Run selection and environment](../../../../docs/STUDY_I_REPRODUCTION.md) · [Shared encoding interface](../../../../docs/STUDY_I_SHARED_INFRASTRUCTURE.md)

## Evaluation units

- **VAL-3A** joins unique normalized keys shared by the NRC and native dictionaries. Overlap includes the keys before native ambiguity and NRC abstention. The three ambiguous-key columns count native ambiguity, NRC abstention and their union. Native inventory size is reported in source rows and normalized keys. Blank ratings are removed from the key inventory. Equivalent duplicates collapse for agreement. Distinct ratings, POS or sense rows within a native key make that key ambiguous. Uncertainty statistics are retained locally and are descriptive rather than weights.
- **VAL-3B assigned form** uses the exact normalized key that supplied the NRC score and the matching native key. **Common surface** uses only direct native ratings of the original normalized surface. A surface with several predictions retains one mean over distinct assigned-key and prediction combinations. Counts of keys with differing predictions are explicit. **Indirect lemma** includes only tokens whose surface is absent in the native resource and whose lemma has an unambiguous native rating. Its lexical key is the lemma. Each view also reports secondary token-weighted metrics. The three views overlap and their counts cannot be added.
- **Common overlap** intersects evaluable lexical keys for each method pair and for all three methods within a given reference and view. All methods use the identical native rating per intersected key. Differences between a surface method and its fallback variant on unchanged surface estimates are mechanically zero. The separate fallback comparison holds the prediction fixed and changes only the native reference from lemma to surface on the same tokens, collapsed by surface with mixed reference lemmas excluded.
- **Coverage** uses eligible Phase 2 lexical or content tokens, including PROPN in the original content gate. A native hit requires an unambiguous rating. The native-only diagnostic uses VAL-2 as the NRC comparison and counts direct surface, lemma or either kind of native hit. Unique-type denominators use nonempty normalized keys of the specified basis. The either-form denominator combines the sets of normalized surface and lemma keys. These are counts of resource availability.
- Positive direction is expressed using the source instrument's theoretical endpoints. Mean signed error is NRC minus human. Neutral MAE and RMSE use a prediction of zero. Correlation is blank for constant scores or fewer than three pairs. Primary intervals use at least 2,000 seeded paired resamples over distinct keys, with tied Spearman ranks recomputed per resample. Intervals are blank under 10 keys and degenerate correlation draws are excluded and counted. Subgroups with fewer than 30 keys are descriptive. A form can enter multiple POS, lookup or collision strata.
- **Sensitivity** changes only the permissible NRC candidate range. For 0.25, 0.50, 0.75 or no abstention, means weight the same distinct source/score pairs as Phase 2. VAL-2 retains its surface-first rule, including when a surface key is present but abstains. Shared-key MAE and MAE of newly included keys make changes in the population visible. The 0.5 gate remains the primary policy.

## Tables

| File | Keys and contents |
|---|---|
| `native_inventory.csv` | `dataset`, language, citation, provenance, SHA-256, license evidence, instrument, actual parsed counts, and unavailable or unselected statuses. |
| `resource_agreement.csv` | `dataset`, VAL-3A lexical inventory and overlap counts, metrics, distributions, and intervals. |
| `study_agreement.csv` | `dataset, method, view, unit`, VAL-3B metrics at the primary threshold. `unit` is unique key or token. Corpus coverage columns describe NRC eligibility before native matching. |
| `common_overlap.csv`, `paired_differences.csv` | `dataset, view, method_set` with method-specific agreement or paired MAE deltas on matched keys. Deltas are right minus left. |
| `fallback_reference_pairs.csv` | `dataset`, paired VAL-2 fallback errors against the native assigned lemma and original native surface. The paired MAE delta is surface minus lemma. |
| `subgroups.csv` | `dataset, stage, method, view, threshold, dimension, group` with matched-key metrics by lookup, collision status, UPOS or broad word class. The content stratum here leaves PROPN in its own row. |
| `threshold_sensitivity.csv` | `dataset, stage, method, view, threshold` with metrics, coverage and shared, added and removed key statistics. |
| `native_coverage.csv` | `dataset, population, native_lookup_basis` with coverage and mutually exclusive counts for both sources, NRC only, native only and neither. |
| `criteria.csv` | `dataset, method`. The primary lexical decision uses VAL-2 assigned-form agreement. Coverage, overlap, Spearman and MAE each have their own flags. Missing resources make agreement gates unavailable. Contextual interpretation remains unvalidated. |
| `score_bins.csv` | `dataset, stage, method, view, reference_bin, nrc_bin`. Each axis divides [-1,1] into eight equal bins, including the upper endpoint in the last bin. Counts are over primary unique keys. |
| `validation_manifest.json` | Software, settings, complete Phase 2 verification and artifact/resource fingerprints. |
| Local `paired_items.csv`, `native_entries.csv`, `disagreements.csv` | Per-reference and per-word data, source forms, ambiguity records and illustrative absolute errors. Keep local. |

Use the [aggregate notebook](../../../../notebooks/study_i_lexical_valence_validation.ipynb) and experiment log in the local historical archive to review results.
