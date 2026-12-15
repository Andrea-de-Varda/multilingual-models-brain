# Study I POS and emotional-valence results

## 1. Research objectives

We assessed how much of the Study I material could be annotated with POS and affective estimates, how those estimates behaved on external reference data, and whether they tracked or improved brain-response prediction. Annotation validity, observational association and held-out predictive value are distinct outcomes. This synthesis uses the preserved run tables and manifests. [Contribution overview](STUDY_I_POS_VALENCE.md) · [Methodology](STUDY_I_POS_VALENCE_METHODOLOGY.md)

## 2. Dataset and original encoding reproduction

Study I contributed **12 languages, 24 participants and 1,560 language/TR observations**. Language and passage identity are confounded by design. Afrikaans, Dutch and French used different excerpts from the same book as the other languages. BRAIN-01A reproduced the **DistilmBERT Study I** analysis. All seven unshifted layer means were within 3 × 10⁻⁶ of the author reference for both conditions. This reproduction covers one model in one study of the paper. A larger discrepancy persisted for one shifted language/layer result. [Original paper](https://doi.org/10.1038/s41593-026-02523-6) · [Passage design](https://pmc.ncbi.nlm.nih.gov/articles/PMC12667947/) · [Baseline design](../annotations/study_i/brain_encoding/baseline/README.md)

| Condition | Faithful layer-4 standardized Pearson (r) | Strict layer-4 standardized Pearson (r) | Strict layer-4 raw MAE |
|---|---:|---:|---:|
| WITHIN | .14250 | .13315 | 3.48460 |
| ACROSS | .13985 | .15888 | 3.29362 |

BRAIN-01B uses nested temporal validation and preprocessing fitted within training partitions. WITHIN tests the other participant on the same passage. ACROSS excludes the target language and corresponding time block from training. The two conditions differ in training size and design.

## 3. POS annotation and external evaluation

Stanza produced **8,361 words** aligned to **7,107 eligible source rows**. Complete character coverage describes the alignment and can coexist with segmentation or tagging errors. Across 16 external UD treebanks, end-to-end UPOS F1 ranged from **.796 to .988**. Marathi-UFAL and Tamil-TTB fell below both predefined thresholds for UPOS and macro F1. Vietnamese-VTB passed both, with a larger gap between aligned accuracy and end-to-end UPOS F1 than some other treebanks. External gold tests the pipelines on those treebanks. The Study I narrative annotations had no independent native-speaker gold. [External evaluation protocol](STUDY_I_EXTERNAL_EVALUATION.md)

## 4. Lexical valence

NRC surface lookup scored **25.2%** of lexical tokens and **31.3%** of content tokens. Lemma fallback raised coverage to **37.3%** and **48.7%**, respectively. French, Norwegian and Spanish reached the 60% content coverage gate. Out of the languages evaluated against native lexical norms, **Spanish alone met all four predefined point-estimate criteria**. Its content coverage was **71.7%**, with **97** assigned-form pairs, Spearman **.719** (95% interval [.583, .813]) and MAE **.186** on the normalized bipolar scale. French missed the overlap gate and Dutch missed the coverage gate. The evidence supports a provisional Spanish lexical measure. Contextual sense and compositional valence remain unvalidated. [Native lexical validation protocol](../annotations/study_i/valence/validation/README.md)

## 5. Contextual sentiment and learned positivity

Direct Cardiff polarity scored **608/608** Study I sentences and Cardiff after English translation scored **607/608**. Across languages, direct-versus-translated rank agreement ranged from **.287 to .835**. Direct signed polarity correlated **.683** with human positivity on the separate 1,000-item English benchmark. VAL-7 froze 800 development and 200 test items. Test errors below are in 1–7 positivity rating points.

| Method | Held-out MAE | Held-out Spearman |
|---|---:|---:|
| Development mean | 1.075 | — |
| TF-IDF | .986 | .328 |
| Calibrated Cardiff | .715 | .698 |
| XLM-R | .742 | .688 |
| Multilingual BERT | .773 | .622 |

The XLM-R paired MAE intervals against calibrated Cardiff and multilingual BERT included zero. All 608 Study I sentences received both encoder estimates. The English benchmark measures evoked positivity. It cannot validate expressed bipolar contextual valence or the accuracy of multilingual transfer. **VAL-6 remained deferred.** [Positivity evaluation](../annotations/study_i/valence/positivity_probe/README.md)

## 6. Cross-lingual robustness

VAL-9 scored 200 English test items translated into each of the 12 languages. The pooled translated MAEs were **.818** for calibrated Cardiff, **.889** for XLM-R and **.937** for mBERT. The paired increases from English were **+.103**, **+.147** and **+.164**, respectively. Resampling clustered by original English item. The target sentences inherited English ratings, so changes combine translation effects and predictor sensitivity. These results characterize robustness against inherited labels. Native-speaker accuracy remains unknown. **VAL-8 was blocked by unavailable official English and Spanish continuous-valence gold.** No external accuracy estimate was obtained for that task. [External evaluation protocol](STUDY_I_EXTERNAL_EVALUATION.md)

## 7. Temporal representation

TR-01 uses 130 two-second intervals per language and preserves source, word and sentence coverage separately. Before block restrictions, valid VAL-2 content means occurred at **1,134 TRs** and sentence ends at **592 TRs**. Duration overlap and trailing windows expanded coverage and changed how scores persist over time. For primary contextual brain analyses, block restriction withheld **92 sentence contributions across 92 TRs**, leaving **501 TRs** with valid direct polarity. The full encoding grid remained intact. Missing scores, withheld events and genuine absence of a sentence event are tracked separately. [Temporal schema and conventions](../annotations/study_i/temporal/README.md)

## 8. Language-level brain encoding associations

Primary BRAIN-02A estimates relate one value per language–passage pair to strict ACROSS standardized Pearson at layer 4.

| Predictor | Spearman across 12 language–passage pairs | Descriptive 95% resampling interval |
|---|---:|---:|
| Content-word proportion | .070 | [−.507, .700] |
| VAL-2 lexical valence | −.161 | [−.764, .633] |
| Direct contextual polarity | −.112 | [−.668, .543] |

All three Holm-adjusted asymptotic p-values were 1.00. The intervals are broad, and results varied with outcome scale and sensitivity. The language-level associations remain inconclusive.

## 9. Temporal prediction-error associations

BRAIN-02B averages the participants’ absolute response-SD-normalized errors at each language/TR. After adjustment, a 10 percentage-point increase in content-word proportion was associated with **.0166 lower normalized absolute ACROSS error** over 1,523 TRs. The corresponding 95% intervals were **[−.0240, −.0096]** from language resampling and **[−.0262, −.0065]** from contiguous-block resampling. The WITHIN slope was also negative (−.191 per unit proportion), and the ACROSS-minus-WITHIN slope was +.0245. ACROSS specificity is therefore unestablished. The adjusted lexical and direct sentence-polarity slopes were −.038 and +.039 per scale unit, with intervals spanning zero.

## 10. Incremental predictive contributions

Primary comparisons use strict ACROSS at layer 4. POS is compared with embeddings plus nuisance controls. Each emotional proxy is compared with embeddings plus nuisance and its matched availability controls. Positive raw MAE reduction indicates lower error.

| Added feature family | Δ standardized Pearson [95% interval] | Raw MAE reduction [95% interval] | Languages with lower MAE |
|---|---:|---:|---:|
| POS | +.00079 [−.00170, +.00321] | +.00198 [+.00028, +.00359] | 9/12 |
| Lexical valence | −.00037 [−.00261, +.00180] | +.00001 [−.00170, +.00171] | 5/12 |
| Contextual polarity | −.00044 [−.00090, +.00002] | −.00004 [−.00038, +.00037] | 5/12 |
| Learned positivity | +.00034 [−.00039, +.00106] | +.00003 [−.00064, +.00062] | 6/12 |

The primary POS MAE reduction is **about 0.06%** relative to the matched baseline MAE of 3.29446. Pearson improvement was uncertain. Excluding Marathi and Tamil reduced the estimated MAE gain to .00046 with an interval spanning zero. At layer 6 the matched gain was larger (.12251), with a disproportionate contribution from Vietnamese, Marathi and Norwegian. Adding nuisance controls had already worsened the bare layer-6 embedding baseline from MAE 3.44847 to 3.55043. POS brought it to 3.42792, making the gain against bare embeddings much smaller. The layer-6 Pearson interval also spanned zero.

## 11. Discussion and limitations

The temporal correlation may identify easier parts of these passages. It does not identify a causal role for content words in brain encoding. The held-out POS improvement is small and population-sensitive. Timing, score availability, language–passage differences and changes in Ridge regularization can all affect incremental results. Paired predictive intervals are marginal descriptive bootstrap intervals over 12 languages. They carry no multiplicity-adjusted confirmatory inference. Prior context in the original embeddings and offline annotations can cross block boundaries. Weak increments from these emotional proxies leave open what other measurements of emotion might capture.

## 12. Conclusions

The clearest result was the within-passage association between higher content-word proportion and lower error in both encoding conditions. POS added a small ACROSS raw MAE gain under the primary comparison. The language-level associations were inconclusive, and these emotional proxies showed no clear incremental predictive benefit. The benchmark limits and the sensitivity of the POS result should accompany those findings in the team report.

The preserved source tables include `original_reproduction_comparison.csv`, `metrics.csv` for POS-VAL, `valence_summary.csv`, `criteria.csv`, `method_agreement.csv`, `held_out_metrics.csv`, `inherited_label_agreement.csv`, the TR-01 conservation manifest, and the BRAIN-02 association and paired-comparison tables. Generated tables and exact item-level evidence remain in local runs. [Reproduction and archive guidance](STUDY_I_REPRODUCTION.md)
