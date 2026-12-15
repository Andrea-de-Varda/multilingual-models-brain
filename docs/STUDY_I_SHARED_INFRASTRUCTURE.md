# Shared Study I timing and brain encoding

The shared interface accepts a complete numeric language/TR table for a declared property. POS and emotional-valence experiments have their own loaders, feature families and interpretation conventions. A teammate can use the strict design on independent properties with NumPy, pandas, SciPy and scikit-learn.

## Feature table

Use the language codes and timing from Study I. A CSV or pandas DataFrame contains one record per selected language and every integer TR from 0 to 129. Specify the population as an ordered tuple of original language codes. The reader rejects missing or unexpected keys, duplicates, malformed numerics and infinities. It returns an array ordered by language, TR and declared feature. Extra columns require definitions.

| Field | Meaning |
|---|---|
| language, tr_index | Stable stimulus key shared across participants |
| One column per feature | Numeric value in declared units. Blank or NaN is a missing measurement. Zero is observed zero, including structural no-event counts when specified. |
| Availability columns, where relevant | Numeric indicators or counts such as eligible, observed, withheld, unavailable or no-event. Give each its own definition. |

Use Feature to declare the name, meaning, units, aggregation, missingness, provenance, time of availability and boundary policy. Its optional controls field names associated declared columns. Choose the tested columns explicitly for each fit, for example eligible and valid counts for the control, then the same counts plus the score for the extension. The generic API takes the property and its control choices from the researcher.

## Runnable example

```powershell
python -m study_i_brain.features
```

This example uses fictional counts and synthetic brain responses for documentation. It bins fictional word ends in three languages, assembles and verifies the complete table, uses the original ACROSS layout, estimates strict Ridge, and reports paired participant metrics. It loads no annotation models or downloaded datasets.

### Copyable synthetic example

The table has one row per stimulus TR. For example, a row could be `ro,0,2,1.0` under the header `language,tr_index,observed_words,property_rate`. A row with zero observed words has a real zero in the count and a blank rate. Study I supplies 130 already aligned two-second samples per selected passage. The indices are 0–129, and each set of 13 consecutive TRs forms one outer block.

```python
import numpy as np
import pandas as pd

from study_i_brain.features import Feature, TRFeatures, load_features, fit_features, compare_predictions
from study_i_brain.inputs import Responses

languages = ("ro", "es")
definitions = (
    Feature(
        name="observed_words", meaning="Words with a known property value",
        units="words per TR", aggregation="count word endings",
        missingness="zero when none were observed", provenance="fictional example",
        availability="at the end of each TR", boundary="assign by word end",
    ),
    Feature(
        name="property_rate", meaning="Share of observed words with the property",
        units="proportion", aggregation="mean of binary labels on word endings",
        missingness="blank when no words were observed", provenance="fictional example",
        availability="at the end of each TR", boundary="assign by word end",
        controls=("observed_words",),
    ),
)

rng = np.random.default_rng(42)
rows, responses = [], {}
for index, language in enumerate(languages):
    observed = rng.integers(0, 6, 130)
    positive = rng.binomial(observed, 0.4)
    rate = np.divide(positive, observed, out=np.full(130, np.nan), where=observed > 0)
    rows.extend(zip([language] * 130, range(130), observed, rate))
    signal = np.nan_to_num(rate, nan=0.4)
    values = signal + rng.normal(0, 0.3, (2, 130))
    responses[language] = Responses((2 * index, 2 * index + 1), values)

table = pd.DataFrame(rows, columns=["language", "tr_index", "observed_words", "property_rate"])
features: TRFeatures = load_features(table, languages, definitions)
for condition in ("WITHIN", "ACROSS"):
    control = fit_features(features, responses, condition, "ro", columns=("observed_words",))
    extended = fit_features(features, responses, condition, "ro",
                            columns=("observed_words", "property_rate"))
    print(compare_predictions(extended, control)[["participant_id", "delta_pearson", "delta_mae_raw"]])
```

In WITHIN, each participant is scored using a model trained on the other participant. In ACROSS, the target language and the corresponding time block are excluded from training. The comparison pairs the exact same held-out observations. Positive Pearson differences indicate stronger correlations, while negative raw MAE differences indicate lower error. These are participant-level predictive contrasts.

### Using real Study I inputs

Export your numeric features using the same keys and declare their actual units, aggregation, availability and provenance in `Feature`. Pass the export as a `Path` to `load_features`. The original response array has shape `(2, 130)` per language, with participant IDs corresponding to its two rows. Use the same language order for the feature and response inputs. For the trusted upstream archive, replace the synthetic table and response construction with:

```python
from pathlib import Path
from study_i_brain.inputs import trusted_pickle, validate_responses

features: TRFeatures = load_features(Path("my_tr_features.csv"), languages, definitions)
responses = validate_responses(trusted_pickle(Path("data/dict_fROI")), languages)
```

Keep the matched control and extension calls from the synthetic example. For a partially missing feature, imputation uses observed training cells only. If a column is entirely missing in any inner or outer training partition, the shared strict solver raises an error. For a training constant, the shared solver uses a unit scaling divisor with the training center. The BRAIN-02-specific solver maps both all-missing and constant training columns to zero in training and evaluation. Both policies retain genuine observed zeros. Choose coverage controls and any eligibility rules before looking at held-out results.

## Shared modules

| Module | Interface and assumption |
|---|---|
| study_i_temporal.grid | event_bin and event_bins assign observed end times to 2-second intervals (2i, 2(i+1)], ending at 260 seconds. Invalid times return −1. overlap, union_duration and span_blocks support intervals. Retain source IDs when joining. For sentence events declare when scores become available, whether duration weighting uses future content and whether cross-block contributions are withheld. |
| study_i_brain.inputs | validate_responses and validate_embeddings check archive schemas, original identity and shapes. Access serialized original caches only from a trusted source. The upstream fROI is already shifted by three TRs (six seconds). The unshifted strict designs add zero further shift. |
| study_i_brain.design | outer_split, inner_splits and design use the fixed ten outer blocks, 13 TRs each. WITHIN trains on one participant and scores the other, in both directions. ACROSS excludes the target language and corresponding block, training on the remaining languages with participants in the original order. Shared stimulus copies stay in the same inner partition. |
| study_i_brain.solvers | strict_fit accepts outer-training/evaluation matrices and training-only responses. Each of five inner splits refits imputation, feature scaling and target scaling from that split’s training rows. Select minimum equal-fold mean validation MSE with the smallest alpha on an exact tie. Refit on outer training rows. It rejects a feature that is entirely unavailable during training and uses the original StandardScaler convention for training constants. The BRAIN-02 study-specific fitter makes both kinds of training columns inert. Both retain genuine zeros. |
| study_i_brain.engine and study_i_brain.features | Evaluate concatenated fold-standardized and raw Pearson correlations, raw MAE/RMSE and raw R² per participant. Undefined correlation and R² remain missing. Match identical held-out keys and targets before paired deltas. The generic helper reports extension minus control for every metric, so negative MAE/RMSE deltas indicate lower error. The BRAIN-02 tables use a separate positive-improvement convention and language-level resampling. |

Source-only BRAIN-01 constructs TR assignments from the original transcript row order and timestamps. It still checks trusted responses, author comparisons and the original demo embedding files. Fresh embeddings have incomplete historical checkpoint provenance. The BRAIN-01 alignment audit checks historical or selected TR-01 contributions when present. The general feature interface leaves missingness handling, feature ordering, estimands and any unmodeled timestamp uncertainty explicit.
