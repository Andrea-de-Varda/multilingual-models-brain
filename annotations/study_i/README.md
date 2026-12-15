# Study I POS annotation data

These schemas describe exploratory Stanza predictions for the Study I transcriptions. Generate the tables into a local run. [Contribution overview](../../docs/STUDY_I_POS_VALENCE.md) · [Results and limits](../../docs/STUDY_I_POS_VALENCE_RESULTS.md)

The CSVs use UTF-8. Blank fields denote unavailable values except that `raw_text` can contain an empty source field. Times are seconds. Character offsets are zero-based, half-open Python Unicode code-point offsets into each language's scanned text. Reconstruct that text by joining the raw fields of the eligible rows with a single space in ascending source ID order. Existing whitespace, punctuation, casing and Unicode code points in the source fields are preserved. The run manifest records separate SHA-256 hashes for the reconstructed text and the original CSV bytes.

## Tables and joins

| File | Key | Fields |
|---|---|---|
| `source_rows.csv` | `language, source_row_id` | `source_row_id` is the zero-based CSV record position after the header, before filtering. The table retains `raw_text`, `start`, `end`, `in_scanned_window` and `char_start/end`. `alignment_status` is `mapped` for full coverage of non-whitespace characters, `partial` for some coverage, `unmapped` for no resolved links, `unprocessed` for eligible rows without an inference result, or blank for rows outside the input. |
| `linguistic_words.csv` | `language, word_id` | The zero-based `word_id` is unique within language. Zero-based `sentence_id` and `token_id` identify the containing Stanza sentence and token within the passage. Words from the same MWT share `token_id`, `token_surface` and parent `char_start/end`. `surface`, `lemma` and `upos` are Stanza's word fields. `is_mwt` identifies words in a parent token expanded to multiple UD words. `start/end`, `approximate_timing`, `mapping_status`, `mapping_detail`, `annotation_method` and `model_package` document the alignment and processor packages. |
| `word_source_links.csv` | `language, word_id, source_row_id` | Join to the words and source rows using both columns of each table's key. `relationship` is one of `one_to_one`, `one_row_to_many_words`, `many_rows_to_one_word`, `many_to_many` or `ambiguous_candidate`. Relationships describe the cardinality at each end of a link. |
| `validation_issues.csv` | Multiple issue records can refer to a source row | `language`, `issue`, `severity`, `source_row_id`, optional `related_source_row_id` and `detail`. A missing key can indicate a file-level issue. `outside_window` is informational. Timestamp overlaps and decreases are audit warnings. Structural, invalid timestamp or missing text errors block annotation for that language. |
| `pos_summary.csv` | `language` | Input counts and execution status, alignment counts and coverage, all 17 UPOS counts and proportions, lexical and content word counts, and unknown or unresolved counts. |
| `run_manifest.json` | `languages` keyed by dataset code | Input and reconstructed text SHA-256 hashes, runtime/dependency versions, native language codes, resolved processor packages, registry fingerprint, expected checkpoint MD5s, inference config fingerprints, elapsed time and execution and research outcomes. |

Word, token and sentence IDs are deterministic for the same input and model configuration. Use the source row IDs and spans when comparing different Stanza versions or tokenizations.

## Timing and proportions

- Valid parser token spans are linked by non-whitespace character overlap. Distinct parser tokens with overlapping spans and token text that disagrees with the source span after whitespace comparison are flagged ambiguous. Ambiguous links record candidates and carry no word timing. Missing, invalid or disconnected token offsets are recorded as unmapped.
- A resolved word inherits the minimum linked onset and maximum linked offset. Splits, MWT expansions and merges have approximate timing. A token position within a source row supplies no additional timing information.
- `source_row_coverage` divides fully mapped rows by eligible rows. `any_link_row_coverage` includes partial rows in its numerator. `split_rows` counts rows with multiple resolved words. `merged_words` counts words with multiple resolved rows. Both can occur in the same example.
- Each lexical UPOS category and the content share use the count of words tagged with a lexical UPOS category as the denominator. The lexical set excludes PUNCT, SYM and X and includes NUM. The content set is NOUN, PROPN, VERB, ADJ and ADV. AUX stays separate.
- PUNCT, SYM and X shares use all emitted UD words as the denominator. `unknown_or_unresolved` counts X and absent or invalid UPOS tags. Its proportion also uses all emitted UD words. Alignment failures are recorded separately and do not change the UPOS denominators.
- Proportions are blank for zero denominators. Annotation-dependent fields are blank when no inference result exists. The summary distinguishes measured zero counts from unavailable counts.

## Reproduce from repository root

Run POS with an explicit output root. The private directory holds the full Phase 1 snapshot, including source text, words and links. Reports hold its summary, issues and stage manifest.

```powershell
python -m study_i_pos --languages all --offline --run-dir runs/study_i/pos
```

This contribution covers POS and emotional valence within the wider Study I extension. Other properties can use the shared infrastructure.

[Run selection and environment](../../docs/STUDY_I_REPRODUCTION.md) · [Shared encoding interface](../../docs/STUDY_I_SHARED_INFRASTRUCTURE.md)
