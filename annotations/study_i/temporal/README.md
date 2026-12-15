# Study I TR-01 temporal features

The primary grid contains 130 two-second records per language, with key `(language, tr_index)`. Every complete table is joinable on that key. The public tables contain source timing, POS, coverage and aggregate diagnostics. The ignored local tables contain the complete unscaled feature matrices, score values and exact contribution keys.

## Reproduce from repository root

Select full POS, lexical, native validation, POS evaluation, contextual and positivity runs. TR-01 does not load fMRI or execute those experiments. The first run may use --pilot while still verifying the full upstream inventory. New reports and private exact feature/contribution tables go into separate directories.

```powershell
$r = 'runs/study_i'
python -m study_i_temporal --run-dir "$r/temporal" --input-run "pos=$r/pos" --input-run "lexical=$r/lexical" --input-run "validation=$r/val3" --input-run "pos_eval=$r/pos-eval" --input-run "contextual=$r/contextual" --input-run "positivity=$r/positivity"
```

[Run selection and environment](../../../docs/STUDY_I_REPRODUCTION.md) · [Shared encoding interface](../../../docs/STUDY_I_SHARED_INFRASTRUCTURE.md)

## Timing and representations

Full-context alignment uses intervals `(0, 2]`, `(2, 4]`, and so on through `(258, 260]`. A word inherits the last end time of its resolved linked source rows and the earliest linked start for duration provenance. Split and merged words retain their separate identities, link counts and approximate timing. Punctuation and MWT words describe the parser output. Source timing is an independent timestamp layer. Unions cap time coverage by the TR duration. Zero or otherwise invalid ending timestamps retain an explicit unassigned status. The upstream split-context function has different semantics. It drops exact 26-second block ends and uses right insertion inside each block, so internal even-second endings enter the later TR. TR-01 applies the full-context rule and adds zero hemodynamic shift.

| Complete table | Contents |
|---|---|
| `tr_inventory.csv` | TR bounds, block index and language-level quality flags. Blocks use zero-based indices 0–9. |
| `tr_source_features.csv` | Counts and rates by row ending. Original row durations and character counts include a separate non-whitespace summary. Raw overlap, union time and coverage describe timestamp intervals. |
| `tr_pos_features.csv` | Total UD words and lexical/content/function counts, 17 UPOS counts, lexical UPOS proportions, plus split, merged, MWT, approximate timing and unknown-tag counts. The lexical denominator excludes PUNCT, SYM and X. AUX has its own count and proportion. |
| `tr_lexical_features.csv` | VAL-2 counts for lexical and content words separately. A usable score must pass the frozen VAL-2 lookup and ambiguity rule. The local copy adds score means, absolute means, sums on the signed lexical scale and contributing word IDs. |
| `tr_contextual_sentence_end.csv` | Primary representation. Completed sentence endings in the current TR contribute equally. The local copy adds valid-score means, sums and sentence IDs. |
| `tr_contextual_duration_overlap.csv` | Offline sensitivity. Weighted mean divides the valid score-by-overlap sum by valid raw overlap. Exposure score divides that numerator by two seconds. The denominators and interval unions stay separate. Raw overlap can exceed union occupancy. The valid union divided by occupied union gives conditional coverage. |
| `tr_contextual_trailing_window.csv` | Completed sentence ends in `(TR end − 10 s, TR end]`. The local copy has unweighted means, sums and IDs. Age is time since the newest valid completed score and remains blank when none is available. |
| Local `tr_contextual_*_exclude_over_30_s.csv` | Same complete grid and three rules, withholding only contributions from sentences longer than 30 seconds. Primary exports retain those sentences. |
| Local `source_to_tr.csv`, `word_to_tr.csv`, `sentence_to_tr.csv` | Exact joins and statuses. The sentence table includes source interval, original ID, representation, assigned block, overlapping source blocks, earlier/later block and future-content indicators. |

`val4` and `val5` are signed Cardiff polarity on [−1, 1]. `xlmr` and `mbert` are learned, clipped positivity on [1, 7]. An exposure-weighted contribution has units of score × overlap/TR duration and is not an interval-scale prediction by itself. A no-event zero exposure describes no contributing score mass. Sentence spans can include pauses. Duration overlap can use the completed sentence score before the sentence finishes. The primary and trailing representations use only completed sentence events, but a completed sentence can include words from previous blocks. Stanza also processed contextual text and its POS labels are offline annotations.

## Missing values

- **Structural zero** represents an empty count, duration or eligible event sum. A source-ending count of zero can coexist with positive source timestamp overlap.
- **No event** represents no ending event, overlap or completed sentence inside the trailing window. The corresponding score mean and conditional coverage are blank.
- **Zero denominator** gives a blank proportion or mean. Counts record why the denominator is zero.
- **Missing annotation** describes a real eligible word or sentence with no usable score. A sum or exposure is blank when the whole contributing set is unavailable. When some scores are available, the sum uses only those scores and coverage records the missing part.
- **Excluded feature or contribution** refers to a word outside its declared POS domain or a sentence withheld in the separate long-span sensitivity. The primary TR rows and segment IDs remain in place.
- **Execution failure or unavailable source** is recorded in local contribution statuses or the run manifest, such as a prior failed translation. No linguistic feature is globally imputed or standardized.

## Diagnostics and future encoding

`language_temporal_coverage.csv` gives per-language rows, counts and usability. `feature_registry.csv` describes each analytic column’s units, source, denominator, missing behavior, dependency and proposed role. `feature_coverage.csv`, `feature_distributions.csv`, `feature_redundancy.csv` and `missingness_patterns.csv` cover finite and missing counts, population variance/quantiles, zero counts, and pairwise denominators. A near-constant feature has one exact value in at least 95% of observed TRs. Lag-one statistics use consecutive TR pairs with two valid values within the same language. Public correlations suppress estimates with fewer than ten paired TRs. Public score-level distributions omit detailed lexical scores and fine-grained contextual quantiles. The public 26-second contextual traces are means of valid TR means and only display blocks with at least five distinct valid contributing sentences. The private notebook copy displays exact lexical trajectories.

`sentence_duration_summary.csv` includes the maximum duration and its stable ID, word and duration quantiles, final-fragment warnings and boundary counts. `fold_boundary_audit.csv` counts contributions and affected TRs by original 13-TR block. `contextual_strategy_comparison.csv` uses identical, finite TR pairs for representation comparisons. `long_sentence_sensitivity.csv` reports coverage and distribution changes after withholding spans over 30 s. `sensitivity_configurations.json` records the future POS subset excluding Marathi and Tamil, with all languages in the primary exports. Vietnamese retains its segmentation warning. Only Spanish met all prior VAL-2 acceptance criteria. These criteria and TR coverage do not establish native Study I accuracy.

For BRAIN-01, reproduce the original embedding baseline before evaluating increments from linguistic features. See the readiness inventory in the local historical archive, experiment log in the local historical archive and [notebook template](../../../notebooks/study_i_temporal_features.ipynb).
