# Study I VAL-7 supervised positivity

The target is human-rated sentence-evoked positive affect on [1, 7]. The three baselines are the training mean (VAL-7A), word TF-IDF with Ridge (VAL-7B), and an affine fit of the fixed Cardiff signed sentiment proxy (VAL-7C). The primary probe uses XLM-R Base (VAL-7D). The alternative uses multilingual BERT (VAL-7E).

## Reproduce from repository root

The immutable split, integrity companion and accepted selection live in study_i_configs/positivity_probe. Split-only reads the original benchmark and immutable definitions without scored contextual outputs. Full fitting additionally checks the selected contextual inputs. Score reports and private predictions remain local. See the run manifest for revisions and resource fingerprints.

The full command checks benchmark and split identities, pinned models, selection criterion, layers, alphas and prediction bounds before fitting the held-out models. New compatible runs record their observed development MAEs. Historical runs also require an absolute deviation of at most `5e-7` rating points for each selected development MAE. In the archived CPU/CUDA comparison the largest development MAE difference was `6.4e-8` and the largest held-out MAE difference was `2.7e-7`. The tolerance is a replay check for development metrics. The frozen split and configurations retain their exact bytes.

```powershell
python -m study_i_valence.positivity_probe --split-only --offline --run-dir runs/study_i/val7-split
python -m study_i_valence.positivity_probe --offline --run-dir runs/study_i/positivity --input-run pos=runs/study_i/pos --input-run lexical=runs/study_i/lexical --input-run contextual=runs/study_i/contextual
```

[Run selection and environment](../../../../docs/STUDY_I_REPRODUCTION.md) · [Shared encoding interface](../../../../docs/STUDY_I_SHARED_INFRASTRUCTURE.md)

## Split and evaluation

Benchmark IDs are zero-based original row indices and require the exact benchmark CSV checksum. The split uses NFKC, casefolding, punctuation replacement and whitespace normalization for grouping. Binary character 3–5 gram cosine similarity of at least 0.80 defines edges. Connected components stay in one partition and in one development validation fold. GroupShuffleSplit uses seed 42 and GroupKFold uses five folds. Similarity audit IDs and counts are independent of labels. English TF-IDF retains stopwords and unigrams and bigrams. Its vocabulary and IDF are fitted inside each training fold. Embedding columns are unscaled. Hidden-state index zero denotes the embedding output. The cache stores float32 masked means only. Ridge fits use float64. Base encoders run in eval and inference mode and have matching pre/post parameter hashes.

The selection criterion is mean fold MAE after clipping to [1, 7]. Fold-pooled development metrics combine out-of-fold predictions. Correlations for the constant baseline are blank, including pooled development predictions with fold-specific means. Clipping fraction refers to raw values outside the prediction bounds. Signed error is prediction minus reference. Reported standard deviations and variances use the population denominator. Held-out metrics share one finite set. Bootstrap intervals use percentiles from 2,000 seed-42 group draws. A group draw includes every item in the sampled group. Paired MAE difference is XLM-R absolute error minus comparison absolute error. Intervals describe sampling uncertainty on this benchmark and are unadjusted across comparisons.

## Output schemas

| File | Unit and interpretation |
|---|---|
| `benchmark_split.csv` | Benchmark ID, component ID, partition and development fold. Test fold is blank. |
| `split_manifest.json`, `grouping_pairs.csv` | Frozen benchmark and split checksums, group sizes, settings and threshold edges. |
| `closest_templates.csv`, `similarity_audit.json` | Highest-scoring benchmark ID pairs and similarity bins, with exact text retained locally. |
| `selected_configurations.json` | Immutable choice of method settings, criterion, grid and split hash. |
| `cv_results.csv`, `cv_fold_results.csv`, `layer_results.csv` | All candidates with pooled OOF scores, individual folds, and best alpha per encoder layer, respectively. Raw and clipped scores appear where applicable. |
| `held_out_metrics.csv`, `paired_mae.csv`, `uncalibrated_cardiff.csv` | Raw and clipped test metrics and distributions with CIs for error/correlation metrics, paired primary comparisons and raw proxy correlations on the same test items. |
| `benchmark_distributions.csv` | Human rating summaries by partition. Distribution columns reuse prediction field names. |
| `transfer_summary.csv` | Language or pooled scope by method, valid and total counts, coverage, failures, distribution and raw out-of-range counts. |
| `cross_method_agreement.csv` | Scope, method pair, availability subset, pair count, correlations and same-scale absolute differences. `all_positivity_common` requires all four transferred positivity outputs. Lexical strict subsets require at least two scored content words and 60% lexical content coverage. |
| `run_manifest.json` | Environment, settings, pinned model weights, tokenizer hashes, pooling checks, input and implementation hashes, agreement input provenance and output integrity. |

Ignored local outputs include pooled arrays, snapshots, fitted regression artifacts, held-out item predictions and reviews, transfer predictions, authored challenge scores, Study I disagreement samples, and token diagnostics. Transfer records use `language`, `sentence_id` and `method`, and retain original times, fragment flag, encoder revision and layer/Ridge settings where applicable. `prediction` is bounded positivity. `raw_prediction` retains the model output. `status` and `clipped` record execution and clipping separately. Missing scores remain blank.

## Interpretation

VAL-4 had already evaluated Cardiff on all 1,000 English items, which limits the claim of an untouched external benchmark. Independent human positivity ratings in the original Study I languages are pending. Coverage, dispersion and agreement with Cardiff or lexical valence are descriptive. The 12 language samples contain different narratives, so language effects cannot be separated from narrative composition using these transfer summaries. The Stage 3 challenge examples are authored behavioral probes without human criterion ratings.
