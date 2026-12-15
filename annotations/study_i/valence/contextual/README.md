# Study I contextual polarity

VAL-4 scores original sentences with Cardiff XLM-T. VAL-5 translates with NLLB-200 before using the same Cardiff classifier. Both predict sentiment polarity on [-1,1] as positive probability minus negative probability. The English benchmark measures human positivity on [1,7]. Independent multilingual bipolar ratings are pending.

## Reproduce from repository root

Select full POS and lexical inputs. Select the corresponding VAL-3 run to include verified lexical sentence statistics needed by full VAL-7. The public-intended summaries are written to reports, and the original scored sentences, translations, caches and reviewer artifacts stay private.

```powershell
python -m study_i_valence.contextual --run full --offline --run-dir runs/study_i/contextual --input-run pos=runs/study_i/pos --input-run lexical=runs/study_i/lexical --input-run validation=runs/study_i/val3
```

Omit offline mode only when acquisition of the pinned checkpoints is intended.

[Run selection and environment](../../../../docs/STUDY_I_REPRODUCTION.md) · [Shared encoding interface](../../../../docs/STUDY_I_SHARED_INFRASTRUCTURE.md)

## Outputs

Public `pilot/` and `full/` directories contain aggregate tables:

| File | Unit and columns |
|---|---|
| `sentence_inventory.csv` | One row per language with UD, source-row and sentence counts, boundaries requiring review and presence of a final-fragment diagnostic. |
| `contextual_summary.csv` | Language and method. Coverage divides valid outputs by all recovered sentences, including flagged fragments. Distribution statistics use valid sentence outputs. |
| `method_agreement.csv` | Language. Correlations, signed and absolute differences, entropy changes and class confusion counts use jointly valid sentences. Signed differences are VAL-5 minus VAL-4. The margin diagnostic uses only pairs where both absolute proxies are at least 0.1. |
| `benchmark_metrics.csv` | One row per Cardiff output compared with English positivity. No MAE is calculated. |
| `lexical_contextual_comparison.csv` | Aggregate correlations only. One row per language, method and subset. The stricter subset uses at least two scored content words and 60% lexical content coverage. |
| `contextual_run_manifest.json` | Frozen input and benchmark checksums, model revisions and hashes, settings, statuses and reconstruction totals. |

Paired 95% percentile intervals resample complete pairs with replacement, with 2,000 draws for at least 10 pairs. Spearman ranks are recomputed for every draw. Repeated themes, speakers and adjacent sentences may violate independent-unit assumptions, particularly within a single narrative. Class confidence and entropy are model diagnostics.

Detailed files live in `../.local/contextual/<run>/`. `sentences.csv` has the original substring, half-open character offsets and source IDs, interval, counts and diagnostic flags. `contextual_valence.csv` is keyed by language, sentence ID and method and preserves three probabilities, class, entropy, token length, revision and execution status. `translations.csv` retains English text, decoding lengths and flags. `benchmark_predictions.csv` and `lexical_sentence_stats.csv` retain local sentence-level results. `qualitative_review.csv` and `constructed_challenges.csv` distinguish corpus candidates from authored probes. A terminal punctuation flag is diagnostic. Unmatched lexical scores and unavailable contextual scores remain blank.

Private review templates are in `review/` under each local run. Distribute only the relevant blinded template and [rubric](REVIEW_RUBRIC.md), and retain the ID key privately. No simulated or actual human scores were entered.

Keep weights, model caches, detailed source/translated text, restricted lexical-derived outputs and private reviewer files out of the archive. NLLB is CC BY-NC 4.0. Cardiff's weight card has no explicit license field. Public results here contain aggregates and provenance. [Cardiff model card](https://huggingface.co/cardiffnlp/twitter-xlm-roberta-base-sentiment) · [NLLB model card](https://huggingface.co/facebook/nllb-200-distilled-600M)
