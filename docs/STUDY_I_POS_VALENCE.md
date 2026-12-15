# Study I contribution on POS and emotional valence

This contribution extends the narrative-listening analysis in Study I of de Varda et al. It covers part-of-speech annotation, lexical valence, contextual polarity and learned positivity. Other team members investigate additional linguistic properties. The timing and strict encoding interfaces are available for those analyses. [Original paper](https://doi.org/10.1038/s41593-026-02523-6) · [Shared infrastructure](STUDY_I_SHARED_INFRASTRUCTURE.md)

## Research questions

1. How much material can the POS and affective methods annotate, and what does external evaluation establish about their validity or robustness?
2. Are the resulting linguistic features associated with encoding performance across language–passage pairs or with prediction errors within passages?
3. Do these features improve held-out brain prediction over DistilmBERT and matched controls?

## Workflow and entry points

| Step | Purpose | Module or command prefix |
|---|---|---|
| DATA-01 and POS-1 | Audit transcript timing and align Stanza annotations | `python -m study_i_pos` |
| VAL-1, VAL-2 and VAL-3 | Match NRC lexical scores and compare with native word norms | `python -m study_i_valence` and `python -m study_i_valence.validation` |
| VAL-4, VAL-5 and VAL-7 | Estimate direct and translated polarity and train English positivity probes | `python -m study_i_valence.contextual` and `python -m study_i_valence.positivity_probe` |
| POS-VAL, VAL-8 and VAL-9 | Evaluate external POS, check official sentiment-gold availability and examine inherited-label robustness | `python -m study_i_evaluation` with `pos`, `val8` or `val9` |
| TR-01 | Construct time-aligned features and distinguish missing scores from absent events | `python -m study_i_temporal` |
| BRAIN-01 and BRAIN-02 | Reproduce the original DistilmBERT Study I baseline, then estimate associations and incremental prediction | `python -m study_i_brain` and `python -m study_i_brain.linguistic` |

Each workflow writes an isolated local run. Select completed input runs or explicitly use available historical artifacts. Several stages require separately acquired models, lexicons or evaluation resources. The versioned configuration bundle defines the reviewed VAL-7 selections, BRAIN-01 fold assignments and BRAIN-02 analyses. [Reproduction and dependencies](STUDY_I_REPRODUCTION.md) · [Methodology](STUDY_I_POS_VALENCE_METHODOLOGY.md)

## Results and notebook templates

Read the [contribution results](STUDY_I_POS_VALENCE_RESULTS.md) for the numerical synthesis and its limits. Notebook templates read aggregate reports from selected local runs.

- Annotation and validation [POS](../notebooks/study_i_pos_annotation.ipynb) · [Lexical coverage](../notebooks/study_i_lexical_valence.ipynb) · [Lexical validation](../notebooks/study_i_lexical_valence_validation.ipynb)
- Context and transfer [Contextual polarity](../notebooks/study_i_contextual_valence.ipynb) · [Learned positivity](../notebooks/study_i_positivity_probe.ipynb) · [External evaluation and robustness](../notebooks/study_i_linguistic_annotation_validation.ipynb)
- Timing and encoding [TR features](../notebooks/study_i_temporal_features.ipynb) · [Encoding baselines](../notebooks/study_i_brain_encoding_baseline.ipynb) · [Linguistic encoding analyses](../notebooks/study_i_linguistic_brain_alignment.ipynb)
