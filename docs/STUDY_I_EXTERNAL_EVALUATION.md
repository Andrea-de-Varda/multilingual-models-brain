# Study I external annotation evaluation

POS-VAL, VAL-8 and VAL-9 characterize existing annotation methods. The evaluation uses external gold partitions where available, inherited English positivity labels for translated probes, and authored qualitative contrasts. Native Study I annotation criteria are not evaluable with current resources. VAL-6 remains deferred.

## Reproduce from repository root

Acquire pinned evaluation data explicitly. POS evaluates the selected full Stanza source run. VAL-9 uses the selected frozen positivity and contextual runs. VAL-8 publishes a local coverage/status report when official gold is unavailable.

```powershell
python -m study_i_evaluation acquire-pos
python -m study_i_evaluation acquire-val8
python -m study_i_evaluation pos --offline --run-dir runs/study_i/pos-eval --input-run pos=runs/study_i/pos
python -m study_i_evaluation val8 --offline --run-dir runs/study_i/val8
python -m study_i_evaluation val9 --offline --run-dir runs/study_i/val9 --input-run contextual=runs/study_i/contextual --input-run positivity=runs/study_i/positivity
```

[Run selection and environment](STUDY_I_REPRODUCTION.md) · [Shared encoding interface](STUDY_I_SHARED_INFRASTRUCTURE.md)

The [notebook template](../notebooks/study_i_linguistic_annotation_validation.ipynb) can display any available subset of the three experiments. Set only the run variables you want to show. A completed VAL-8 run can still report that scoring was blocked by unavailable gold.

The VAL-8 command above records gold availability when scored inputs are missing. If the official gold is available, also supply `--input-run contextual=runs/study_i/contextual` and `--input-run positivity=runs/study_i/positivity` to score it with the fixed estimators.

## POS-VAL

The Phase 1 resource is Stanza 1.11.0. All required Phase 1 processor and dependency MD5 entries match the 1.10.0 registry, whose release documents retraining on UD 2.15. We acquired the official r2.15 test, train and development files for the 16 mapped treebanks, plus upstream licenses and readmes. The resource inventory identifies each partition, package, checksum, release and source. [Stanza v1.10.0 release](https://github.com/stanfordnlp/stanza/releases/tag/v1.10.0) · [Stanza v1.10.0 training builder](https://github.com/stanfordnlp/stanza/blob/v1.10.0/stanza/utils/datasets/prepare_tokenizer_treebank.py) · [UD releases](https://universaldependencies.org/download.html).

For French, the training recipe combines GSD, ParisStories, Rhapsodie and Sequoia, alongside hand-parsed additions and supplementary lemmas. Combined development/test selection in the published recipe uses GSD. Spanish combines AnCora and GSD and uses AnCora for the published combined development/test path. The tokenizer preparation transforms GSD terminal semicolons and adds hand-parsed MWT examples for relevant processors. Spanish POS training separates XPOS schemes by suppressing the non-AnCora XPOS column. A fully enumerated checkpoint training ledger and historical hand-parsed supplement membership could not be verified. The normalized sentence audit compares each test sentence against all available component train and development texts. A repeated normalized sentence is an overlap warning and can reflect formulaic language. The audit cannot rule out reformulated copies or undisclosed examples. [Combined model documentation](https://stanfordnlp.github.io/stanza/combined_models.html).

The tokenizer receives reconstructed raw documents. We use `# text` when its character stream agrees with the surface rows. The fallback respects `SpaceAfter=No` and explicit UD spacing escapes. Raw document and paragraph breaks are retained. Longer unmarked streams are batched at raw whitespace, which can introduce an artificial segmentation edge. The primary metric uses no gold tokens. CoNLL-U projection strips enhanced dependencies and empty nodes because neither participates in the basic POS evaluation. The verified official CoNLL evaluator reports token, sentence and word precision/recall/F1 and end-to-end UPOS. The independently recovered word alignments must reproduce its word and UPOS counts before per-tag metrics are exported. Gold-supported macro F1 averages the end-to-end F1 of UPOS categories with nonzero gold support. Aligned-word accuracy uses only aligned words. Lemma agreement uses aligned words with defined gold lemmas and is omitted for Vietnamese’s identity lemmatizer.

| Output under `annotations/study_i/validation/pos/` | Contents |
|---|---|
| `metrics.csv` | Treebank-level gold/system counts, precision/recall/F1, aligned UPOS, lemma, overlap and threshold indicators. |
| `by_upos.csv` | Gold and predicted category counts and end-to-end category precision/recall/F1. |
| `split_overlap.csv` | Test-to-train/development exact normalized text matches by treebank, with separate substantive-length and same-ID diagnostics. |
| `resource_inventory.json`, `run_manifest.json` | Licensing, sources, hashes, checkpoints, training provenance and evaluator identity. |
| `pilot/` | Separate four-language replay results. |

## VAL-8

SemEval-2018 Task 1 V-reg measures the tweet author’s perceived bipolar sentiment intensity via crowd Best–Worst Scaling. The published continuous test sizes are 937 English and 648 Spanish tweets. The release is for research and its author requests citation and non-redistribution. The official archive requests returned HTTP 406. The organizer-listed redistribution links returned HTML rather than the expected archives, and the published Hugging Face loader implements multilabel emotion classification. Neither gold V-reg partition was available for this run. Place the original labeled `2018-Valence-reg-En-test-gold.txt` and `2018-Valence-reg-Es-test-gold.txt` or the official ZIP containing them in `annotations/study_i/valence/.local/external_validation/resources/` to replay. [SemEval task paper](https://aclanthology.org/S18-1001/) · [Official downloads](https://competitions.codalab.org/competitions/17751#learn_the_details-datasets) · [Author terms](https://saifmohammad.com/WebPages/SentimentEmotionLabeledData.html).

The Cardiff UMSAB audit reference contains 14,712 train and 2,592 development texts across eight languages, verified against the author repository's Git blobs. The public text files omit tweet IDs. Given gold labels, exact normalized text and comparable placeholder text are conservatively excluded from the primary comparison. Character 3–5 gram cosine of 0.85 flags near matches for review and sensitivity analysis. Missing gold leaves overlap counts unevaluable. Pretraining overlap remains unresolved. [Cardiff XLM-T paper](https://aclanthology.org/2022.lrec-1.27/) · [UMSAB repository](https://github.com/cardiffnlp/xlm-t).

| Output under `annotations/study_i/valence/external_validation/` | Contents |
|---|---|
| `resource_inventory.json` | Original task provenance, acquisition outcomes, supervised split hashes and bounded candidate rejections. |
| `metrics.csv`, `training_overlap.csv`, `paired_comparisons.csv` | Scoring and overlap status. With original gold, correlation, paired coverage and bootstrap metrics are populated. |
| `run_manifest.json` | Cohort, construct, endpoint policy and run status. |

For a future gold-backed replay, VAL-4 and VAL-5 also receive MAE/RMSE diagnostics against the operational endpoint mapping `2 × BWS − 1` and the fixed zero midpoint. BWS zero after mapping signifies the interval midpoint. Positivity probes receive correlations only. All fitted predictors remain frozen.

## VAL-9

The original 800/200 partition and five persisted folds are loaded by checksum. The split is never regenerated. Different scikit-learn versions can change GroupKFold tie ordering while agreeing on group and fold sizes. The frozen VAL-7 snapshot records scikit-learn 1.7.1. Reusing the persisted IDs therefore matters more than retaining just the random seed. The original fitted XLM-R layer 8/alpha 10, mBERT layer 8/alpha 100 and affine Cardiff calibration are verified against the original English held-out predictions.

The primary evaluation is per language. The pooled summaries resample the 200 original IDs as clusters, preserving all available language counterparts in each sampled cluster. There are 2,000 percentile-bootstrap draws with seed 42. A method-available row pairs every finite target prediction with its original English prediction and inherited label. A common row also requires every estimator to be available. The constant reference uses the original VAL-7 development mean and the exact paired subset. VAL-4 polarity receives correlation against inherited positivity but no absolute error against those labels. VAL-7C is a deterministic affine transform of the same Cardiff output.

| Output under `annotations/study_i/valence/cross_lingual_robustness/` | Contents |
|---|---|
| `translation_coverage.csv` | Valid forward and back counts, generation statuses, suspicious-script/format warnings and normalized text collisions. |
| `inherited_label_agreement.csv` | Paired language/estimator metrics against inherited English positivity, difference from original English and positivity baseline errors. |
| `english_target_consistency.csv` | Original-versus-target rank/linear agreement, signed and absolute shifts, variance ratios and distribution quantiles. |
| `round_trip.csv` | Common-trip denominators, pairwise absolute prediction shifts, back-original rank agreement, character sequence ratio and word Jaccard. |
| `behavior_protocol.json`, `behavioral_contrasts.csv` | Fixed authored expectations and observed contrasts, with descriptive rather than scored positivity expectations for negated negative expressions. |
| `run_manifest.json` | Frozen predecessor/checkpoint/selection hashes, runtime, NLLB language mapping, model settings, output hashes and bootstrap unit. |

NLLB uses greedy decoding with a 512-token input limit and 256-new-token cap. Empty or capped generations are withheld and retain their IDs. An unchanged output, collapse, repetition or mismatched script is a diagnostic warning. The script check cannot distinguish languages sharing a script. Round-trip similarity and smaller prediction shifts can reflect translation-model behavior shared across directions. Independent target-language labels and native Study I annotations remain unavailable. These diagnostics do not select a Study I annotation method.
