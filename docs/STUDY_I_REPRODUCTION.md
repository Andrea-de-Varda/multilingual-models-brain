# Study I POS and emotional-valence reproduction

This guide covers the POS and emotional-valence contribution to the team’s Study I extension. Consult the [shared infrastructure guide](STUDY_I_SHARED_INFRASTRUCTURE.md) for other linguistic properties and the [methodology](STUDY_I_POS_VALENCE_METHODOLOGY.md) for scientific design.

## Environment

| Work | Dependencies |
|---|---|
| Shared numeric feature interface and synthetic example | Python 3.11, NumPy 2.2.6, pandas 2.2.3, SciPy 1.15.3 and scikit-learn 1.7.1. Himalaya is needed by the faithful BRAIN-01A fitter only, v0.4.6 in the archived environment. |
| POS and external UD evaluation | The base encoding environment plus [the POS overlay](../requirements-study-i-pos.txt), Stanza 1.11.0 and emoji 2.16.0. Use the reviewed resource registry and associated checkpoints. |
| Lexical and contextual annotation | Acquire NRC and native-resource files separately. Native spreadsheets use openpyxl 3.1.5. Neural stages use PyTorch, Transformers 4.45.2, Hub 0.36.2, tokenizers 0.20.3, sentencepiece 0.2.3 and safetensors 0.8.0. VAL-7 also uses scikit-learn and joblib 1.6.0. Keep weights and dataset files local. |
| Notebooks and reports | pandas, matplotlib 3.10.3, Jupyter/ipykernel, nbformat 5.11.1, nbconvert 7.17.2. |
| Tested local environment | Python 3.11.18 in mnnlm on Windows with PyTorch 2.7.1+cu128. CPU supports the shared example and strict Ridge. CUDA is optional for specified neural and encoding stages. The exact VAL-7 split is supplied because scikit-learn tie ordering can vary across versions. |

Install the necessary subset for the intended experiment. The upstream broad requirements and POS overlay remain available for the original workflows. The listed versions describe the local environment used for verification.

## Run selection

Computational entry points accept `--run-dir`, repeatable `--input-run experiment=path`, explicit `--resume` and `--historical`. Outputs default to `runs/study_i/<timestamp>/<experiment>/<scope>`. The envelope manifest at the run root records producer/scope, status, selected options, implementation and configuration hashes, inputs and relative output checksums. Stage-specific manifests in reports include resource fingerprints, scientific settings and statistics. The private directory holds detailed scores, source-bearing tables, fit caches and predictions. Both directories are local and ignored. Keep each complete run together.

Select existing completed runs by stage key. The reader checks the named files against the selected run’s own manifest and then applies stage-specific identity and science checks. It reports missing files and the producing command before starting dependent fitting. Acquisition is an explicit step. Completed runs cannot be overwritten. Use `--resume` with identical arguments and selected inputs after a failed or incomplete attempt. After hard termination, confirm the prior process has stopped before releasing a stale .active reservation. Prefer a fresh run directory if uncertain about the prior attempt. Legacy equivalents such as `--output` and POS `--output-dir` now select the entire isolated run root.

Resume fingerprints POS transcripts, the NRC archive or selected extracted members, native reference files and direct lexical or Phase 1/2 table overrides. A file that appears, disappears or changes at the same path requires a fresh run. The guard does not hash every implicit resource directory. Use a fresh run if other external inputs changed, including model or tokenizer files, UD and SemEval resources, embeddings or responses. A run interrupted before downloading an input may also need a fresh directory after acquisition. Keep inputs stable throughout execution.

```powershell
conda activate mnnlm
python -m study_i_brain.features
python -m study_i_pos --audit-only --offline --run-dir runs/study_i/transcript-audit
python -m study_i_valence.positivity_probe --split-only --offline --run-dir runs/study_i/val7-split-check

$r = 'runs/study_i/collaboration'
python -m study_i_pos --languages all --offline --run-dir "$r/pos"
python -m study_i_valence --languages all --offline --run-dir "$r/lexical" --input-run "pos=$r/pos"
python -m study_i_valence.validation --offline --run-dir "$r/val3" --input-run "pos=$r/pos" --input-run "lexical=$r/lexical"
python -m study_i_evaluation acquire-pos
python -m study_i_evaluation pos --offline --run-dir "$r/pos-eval" --input-run "pos=$r/pos"
python -m study_i_valence.contextual --run full --offline --run-dir "$r/contextual" --input-run "pos=$r/pos" --input-run "lexical=$r/lexical" --input-run "validation=$r/val3"
python -m study_i_valence.positivity_probe --offline --run-dir "$r/positivity" --input-run "pos=$r/pos" --input-run "lexical=$r/lexical" --input-run "contextual=$r/contextual"
python -m study_i_temporal --run-dir "$r/temporal" --input-run "pos=$r/pos" --input-run "lexical=$r/lexical" --input-run "validation=$r/val3" --input-run "pos_eval=$r/pos-eval" --input-run "contextual=$r/contextual" --input-run "positivity=$r/positivity"
python -m study_i_brain --run-dir "$r/baseline"
python -m study_i_brain.linguistic --verify-inputs --run-dir "$r/brain-input-check" --input-run "baseline=$r/baseline" --input-run "temporal=$r/temporal" --input-run "contextual=$r/contextual" --input-run "positivity=$r/positivity"
```

Run the model-dependent commands after acquiring the documented resources. The BRAIN-01 example uses source-only alignment. Supplying `--input-run "temporal=$r/temporal"` also verifies the source-to-TR rows against the selected TR-01. Use the default full BRAIN-01 configuration for BRAIN-02, which needs both conditions at layers 4 and 6. Remove `--verify-inputs` and choose a new output directory to fit BRAIN-02. For VAL-9, select both the contextual and positivity runs. VAL-8 remains blocked where the original official EN/ES gold is unavailable. The seed or a substitute dataset cannot reconstruct that test.

## Exact historical verification

```powershell
python -m study_i_brain.linguistic --historical --verify-inputs --run-dir runs/study_i/historical-input-check
python -m study_i_brain.linguistic --historical --verify-archive --run-dir runs/study_i/historical-bundle-check
```

Historical mode uses the original run locations and independently preserved inventory. It checks selected original artifacts against that inventory. The archive check verifies all the parent-listed CSVs; ordinary fitting verifies consumed files. The old run manifests keep their original code hashes. Historical VAL-3 checks them against the preserved source, and regenerates missing detail only when the reviewed workflow permits checked isolated regeneration. Predictions and alpha choices require numerical comparison before claiming an exact scientific replay. Historical BRAIN-01 additionally needs the demo embedding artifacts, whose original generation checkpoint revision was not serialized. Switching backend or using newly regenerated vectors does not establish exact reproduction.

The archive created for this consolidation is in `annotations/study_i/valence/.local/preservation/stage2_original/`. Its tree contains the exact publication inputs before editing, manifests and executed notebook originals. Large assets are inventoried and remain in place. The archive is local and is required for historical compatibility. The six immutable file hashes in study_i_configs are checked by the CLI and protected by file-specific attributes. The legacy copies remain preserved with their runs.

The original benchmark used CRLF bytes. If a checkout supplies LF instead, the loader can materialize historical CRLF bytes under the ignored exact-input cache and accepts them only if the expected SHA-256 matches. The same check applies to transcript files when historical hashes are known. The original tracked files are read-only to this procedure.

## Notebook templates and tests

Set `STUDY_I_RUN_<EXPERIMENT>` to a completed run root, for example `STUDY_I_RUN_LINGUISTIC`. The external evaluation notebook accepts any subset of `STUDY_I_RUN_POS_EVAL`, `STUDY_I_RUN_VAL8` and `STUDY_I_RUN_VAL9`. Unset sections report their absence. To read historical defaults, set `STUDY_I_NOTEBOOK_HISTORICAL=1` on a machine that has those reports. Optional detailed views additionally require `STUDY_I_NOTEBOOK_PRIVATE=1`. Write executed copies under the ignored run root.

```powershell
$env:STUDY_I_NOTEBOOK_HISTORICAL = '1'
python -m nbconvert --to notebook --execute --output-dir runs/study_i/notebooks notebooks/study_i_linguistic_brain_alignment.ipynb
python -m unittest discover -s tests
```

Fixture tests require no generated reports. Opt-in integrations use `STUDY_I_POS_INTEGRATION`, `STUDY_I_VALENCE_INTEGRATION`, `STUDY_I_VAL3_INTEGRATION`, `STUDY_I_CONTEXTUAL_INTEGRATION`, `STUDY_I_POSITIVITY_INTEGRATION`, `STUDY_I_EXTERNAL_EVALUATION_INTEGRATION`, `STUDY_I_BRAIN_INTEGRATION` and `STUDY_I_LINGUISTIC_INTEGRATION` set to 1. They require the corresponding pinned original local resources, model files or upstream artifacts. A repo-local Stanza overlay can be exposed with `$env:PYTHONPATH = (Resolve-Path annotations/study_i/.cache/python).Path` when installed there.
