# Study I lexical valence data

These are exploratory results for VAL-1 (surface), VAL-2 (surface with lemma fallback) and VAL-2B (lemma only). Both snapshots use the same fixed Phase 1 inputs. `pilot/` covers Romanian, French, Spanish and Vietnamese. `full/` covers all 12 Study I languages.

The NRC Valence, Arousal, and Dominance Lexicon v1 was created by Saif M. Mohammad at the National Research Council Canada. This experiment uses the August 2022 translations of the 2018 English ratings. The resource license permits non-commercial research or education, requires citation and preservation of notices, and prohibits redistribution. Keep the ZIP, extracted files, candidate exports and word-level scores in the ignored `.local/` directory. When displaying detailed notebook outputs, execute a local copy or send the notebook template to `.local/`. [Official resource and terms](https://saifmohammad.com/WebPages/nrc-vad.html) · [Required v1 citation](https://aclanthology.org/P18-1017/).

## Tables and joins

The CSVs use UTF-8. Blank outcome fields indicate missing or unavailable values. An explicitly scored zero is valid neutral valence.

| File in each snapshot | Key | Contents |
|---|---|---|
| `valence_summary.csv` | `language, method` | Eligible and excluded counts, successful scores, token and type coverage, content coverage with and without PROPN, lemma additions, unmatched and ambiguous counts/rates, collision and abstention sensitivity counts, normalized score statistics and separate execution, coverage and validation status fields. |
| `pos_coverage.csv` | `language, method, upos` | Number of corpus tokens, eligible tokens, scored tokens and eligible-token coverage. Includes PUNCT, SYM, X and any unresolved UPOS as ineligible audit categories. |
| `surface_lemma_agreement.csv` | `language` | VAL-1 versus VAL-2B overlap, surface-only and lemma-only wins, independent coverage difference, changed scores, signed and absolute differences, sign reversals, scalar outcomes and form differences for the identity-lemma check, and scored lemmas behind an abstaining surface. |
| `resource_inventory.csv` | `language` | Exact resource name and member, SHA-256, source entry count, blank translations, raw range, normalized key count and counts of each collision type. The manifest also lists all translation languages found in the archive and hashes the original README. |
| `valence_run_manifest.json` | Language reports keyed by `language` | Input SHA-256 values, Phase 1 consistency and counts, official resource and acquisition, implementation fingerprint, normalization, thresholds, runtime, sample seed and language-level outcomes. |
| `.local/<run>/lexical_valence.csv` | `language, word_id` | One row per Phase 1 word, original Stage 1 fields and joined `source_row_ids` as a JSON list, lexical and content flags, normalized forms, and one result field group each for `surface_` (VAL-1), `fallback_` (VAL-2) and `lemma_` (VAL-2B). Join to Phase 1 `linguistic_words.csv` or `word_source_links.csv` on both key fields. |
| `.local/<run>/qualitative_review.csv` | `language, review_set, case, word_id` | Seeded samples of distinct surface/lemma/POS triples and separate targeted examples, with original word ID, candidate metadata and sentence context assembled from UD word surfaces. |
| `.local/<run>/collision_candidates.csv` | `language, normalized_key, entry_ordinal` | Original English and translated forms and raw scores of conflicting groups encountered by any method, in the source-file record order within each key. Exact duplicate candidate rows remain available for the audit. |

### Matching and score fields

`*_status` can be `surface_match`, `lemma_match`, `unmatched`, `ambiguous_collision`, `excluded_word` or `unavailable_resource`. `*_lookup_method` identifies the surface or lemma lookup attempted, and `*_matched_form` identifies a normalized key when one was found. VAL-2 uses the lemma only if the surface key was absent. A severe surface conflict remains ambiguous even when VAL-2B can score the lemma. Vietnamese identity lemmas use the same matching function and rules.

`*_entry_count` includes all original candidates. `*_candidate_count` counts distinct pairs of English source form and raw valence. Their unweighted mean is the assigned raw score unless the bipolar candidate range is strictly greater than 0.5. `*_raw_min`, `*_raw_max`, `*_raw_sd` (population standard deviation) and `*_normalized_range` also describe abstained groups. `*_collision` is unique, repeated equivalent, non-severely conflicting or severely conflicting. The normalization flag identifies distinct original target strings that normalize together. The translation flag identifies multiple English terms sharing at least one original target spelling within a key. The flags can coexist. Only scored words have `*_raw_valence` and `*_normalized_valence`, with the latter computed as `2 × raw − 1`.

### Denominators

- Token coverage, ambiguity and unmatched rates use all lexical UPOS tokens in a language. Excluded categories are PUNCT, SYM, X and unrecognized or missing tags. POS coverage restricts this denominator to the given UPOS.
- Content coverage restricts it to NOUN, PROPN, VERB, ADJ and ADV. `content_without_propn_coverage` removes PROPN from the population and successes. AUX stays separate from VERB.
- Surface and lemma types use separate denominators of distinct nonempty normalized forms among eligible tokens. A type is covered under a method if any occurrence is scored by that method. `missing_*_tokens` tracks empty normalized forms, which remain in the token denominator.
- `*_coverage_without_abstention` shows key hits divided by the same denominator, counting severe conflicts as hypothetical matches. Assigned scores and primary coverage keep the abstentions. `tokens_with_conflicting_scores` counts key hits with non-equivalent scores before abstention.
- Score means, medians, standard deviations and extrema use successfully scored words. Score differences use only tokens scored in both VAL-1 and VAL-2B and are lemma minus surface. A zero value has no positive or negative sign in the reversal count. `lemma_minus_surface_coverage` uses all eligible words. Rates are blank when the denominator is zero or an execution/resource failure prevents measurement.

## Reproduce from repository root

Select the full POS run and use the pinned NRC v1 resource. The generated POS coverage and lexical summaries are in reports. Per-word matches, collision candidates and the qualitative review stay private.

```powershell
python -m study_i_valence --languages all --offline --run-dir runs/study_i/lexical --input-run pos=runs/study_i/pos
```

[Run selection and environment](../../../docs/STUDY_I_REPRODUCTION.md) · [Shared encoding interface](../../../docs/STUDY_I_SHARED_INFRASTRUCTURE.md)
