"""Load checksummed temporal and response artifacts without altering them."""

import json
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from study_i_brain import inputs as brain
from study_i_brain.reports import fold_assignments
from study_i_common.io import digest
from study_i_common.configs import FOLDS, FROZEN_SHA256, SPEC
from study_i_common.runs import ACTIVE, relative_file, upstream, verify_stage_source
from study_i_pos.alignment import CONTENT, LEXICAL

PUBLIC = brain.PUBLIC.parent / "linguistic_analysis"
LOCAL = brain.LOCAL.parent / "linguistic_analysis"
SPEC_SHA = FROZEN_SHA256["pos_valence/analysis_spec.json"]
KEY = ["language", "tr_index"]
METHOD = ("val4", "val5", "xlmr", "mbert")
POS = [f"{tag}_proportion" for tag in LEXICAL if tag != "NOUN"]
CONTEXT_FIELDS = ("events", "valid", "withheld", "unavailable", "no_event", "missing", "mean")


def manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def checked(path: Path, expected: str) -> Path:
    if digest(path) != expected:
        raise ValueError(f"Frozen checksum mismatch: {path}")
    return path


def grid() -> pd.MultiIndex:
    return pd.MultiIndex.from_product([brain.LANGUAGES, range(130)], names=KEY)


def complete(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.set_index(KEY, verify_integrity=True).sort_index()
    if not frame.index.equals(grid().sort_values()):
        raise ValueError("Unexpected language/TR grid")
    return frame.reindex(grid())


def contextual(contributions: pd.DataFrame, scores: pd.DataFrame, representation: str,
               restricted: bool = False, short: bool = False) -> pd.DataFrame:
    """Rebuild means from individual verified scores and count exclusions independently."""
    data = contributions.loc[contributions.representation.eq(representation)].merge(
        scores, on=["language", "sentence_id"], validate="many_to_one", indicator=True)
    if not data["_merge"].eq("both").all() or data.duplicated(KEY + ["sentence_id"]).any():
        raise ValueError("Missing or repeated sentence contribution")
    excluded = pd.Series(False, index=data.index)
    if restricted:
        excluded |= data.crosses_source_blocks | data.source_outside_assigned_block
    if short:
        excluded |= data.over_30_s
    retained = data.loc[~excluded]
    original = data.groupby(KEY).size().reindex(grid(), fill_value=0)
    events = retained.groupby(KEY).size().reindex(grid(), fill_value=0)
    result = pd.DataFrame(index=grid())
    prefix = f"{representation}_{'restricted' if restricted else 'open'}{'_short' if short else ''}"
    for method in METHOD:
        valid = retained[retained[method].notna()].copy()
        n = valid.groupby(KEY).size().reindex(grid(), fill_value=0)
        if representation == "duration_overlap":
            valid["weighted"] = valid[method] * valid.overlap_s
            group = valid.groupby(KEY)
            avg = group.weighted.sum() / group.overlap_s.sum()
        else:
            avg = valid.groupby(KEY)[method].mean()
        fields = (events, n, original-events, events-n, original.eq(0), n.eq(0), avg)
        for field, column in zip(CONTEXT_FIELDS, fields, strict=True):
            result[f"{prefix}_{method}_{field}"] = column
    return result


def aligned_oof(path: Path, responses: dict, *, include_alpha: bool = False) -> pd.DataFrame:
    keys = ["language", "participant_id", "tr_index"]
    oof = pd.read_csv(path, usecols=keys + (["selected_alpha"] if include_alpha else []) + ["condition","layer","shift","experiment","outer_fold","status",
                                         "original_observed_response","scoring_target_raw","predicted_raw",
                                         "observed_standardized","predicted_standardized","fit_id"])
    oof = oof.loc[oof.experiment.eq("BRAIN-01B") & oof["shift"].eq(0)].copy()
    if not oof.outer_fold.eq(oof.tr_index // 13).all() or not oof.status.eq("ok").all():
        raise ValueError("Unexpected OOF assignments/status")
    expected = {(lang, pid, tr) for lang, subject in responses.items() for pid in subject.participant_ids for tr in range(130)}
    for condition in ("WITHIN", "ACROSS"):
        for layer in (4, 6):
            subset = oof[oof.condition.eq(condition) & oof.layer.eq(layer)]
            if len(subset) != len(expected) or set(subset[keys].itertuples(index=False, name=None)) != expected:
                raise ValueError("Unexpected participant/TR rows")
    exact = {(lang, pid, i): val for lang, r in responses.items()
             for pid, yy in zip(r.participant_ids, r.values, strict=True) for i, val in enumerate(yy)}
    np.testing.assert_allclose(oof.original_observed_response, [exact[k] for k in oof[keys].itertuples(index=False, name=None)],
                               atol=1e-12, rtol=0)
    np.testing.assert_array_equal(oof.original_observed_response, oof.scoring_target_raw)
    across = oof[oof.condition.eq("ACROSS")].groupby(["layer", *KEY])
    if not across.predicted_raw.nunique().eq(1).all() or not across.fit_id.nunique().eq(1).all():
        raise ValueError("ACROSS predictions differ by participant")
    return oof


class LinguisticInputs(NamedTuple):
    """Verified matrices and responses in their original analysis roles."""

    spec: dict
    brain_inputs: brain.Inputs
    features: pd.DataFrame
    oof: pd.DataFrame
    words: pd.DataFrame
    scores: pd.DataFrame
    contributions: pd.DataFrame


def baseline_reports() -> Path:
    return upstream("baseline", brain.PUBLIC, "run_manifest.json","input_inventory.json","fold_assignments.csv",
                    "fmri_reliability.csv","strict_baseline_metrics.csv")


def temporal_reports() -> Path:
    return upstream("temporal", brain.TR01, "run_manifest.json","tr_source_features.csv","tr_pos_features.csv",
                    "language_quality.csv","sentence_duration_summary.csv","feature_registry.csv")


def deep_archive_check() -> None:
    """Verify all listed parent reports and private tables, including unused diagnostics."""
    for experiment, public, private, field in (
        ("baseline",baseline_reports(),brain.LOCAL/"full","local_output_sha256"),
        ("temporal",temporal_reports(),brain.TR01_LOCAL,"local_feature_sha256"),
    ):
        frozen = manifest(public/"run_manifest.json")
        verify_stage_source(experiment, "study_i_brain" if experiment=="baseline" else "study_i_temporal",
                            frozen["implementation_sha256"])
        for is_private, key in ((False,"public_csv_sha256"),(True,field)):
            files = frozen[key]
            directory = upstream(experiment, private if is_private else public, *files, private=is_private)
            for name, expected in files.items():
                checked(relative_file(directory,name),expected)


def load(*, include_alpha: bool = False) -> LinguisticInputs:
    checked(SPEC, SPEC_SHA)
    spec = manifest(SPEC)
    b = brain.load()
    baseline, temporal = baseline_reports(), temporal_reports()
    bm = manifest(baseline / "run_manifest.json")
    tm = manifest(temporal / "run_manifest.json")
    verify_stage_source("baseline","study_i_brain",bm["implementation_sha256"])
    verify_stage_source("temporal","study_i_temporal",tm["implementation_sha256"])
    inventory = manifest(baseline / "input_inventory.json")
    actual = json.loads(json.dumps(b.inventory))
    expected = {k:v for k,v in inventory.items() if k != "author_reference_sha256"}
    if expected.get("tr01_source_to_tr_sha256") is None:
        # A source-only baseline records no TR-01 bundle. Its independent event
        # assignments were just compared with the selected TR-01 in brain.load().
        actual["tr01_source_to_tr_sha256"] = None
    if actual != expected:
        raise ValueError("BRAIN-01 input inventory differs")
    for name in ("fold_assignments.csv", "fmri_reliability.csv", "strict_baseline_metrics.csv"):
        checked(baseline / name, bm["public_csv_sha256"][name])
    archived_folds = pd.read_csv(baseline / "fold_assignments.csv")
    pd.testing.assert_frame_equal(archived_folds, pd.read_csv(FOLDS), check_dtype=False)
    pd.testing.assert_frame_equal(archived_folds, pd.DataFrame(fold_assignments()), check_dtype=False)
    for name in ("tr_source_features.csv", "tr_pos_features.csv", "language_quality.csv", "sentence_duration_summary.csv", "feature_registry.csv"):
        checked(temporal / name, tm["public_csv_sha256"][name])
    def private(name: str) -> pd.DataFrame:
        directory = upstream("temporal", brain.TR01_LOCAL, name, private=True)
        return pd.read_csv(checked(directory / name, tm["local_feature_sha256"][name]))
    source = complete(pd.read_csv(temporal / "tr_source_features.csv"))
    pos = complete(pd.read_csv(temporal / "tr_pos_features.csv"))
    lex = complete(private("tr_lexical_features.csv"))
    contribution = private("sentence_to_tr.csv")
    words = private("word_to_tr.csv")
    private("source_to_tr.csv")
    legacy = brain.ROOT / "annotations/study_i/valence/.local"
    context = upstream("contextual", legacy/"contextual/full", "contextual_valence.csv", private=True)
    positivity = upstream("positivity", legacy/"positivity_probe", "transfer_predictions.csv", private=True)
    ctx = pd.read_csv(checked(context / "contextual_valence.csv", tm["inputs"]["detailed_input_sha256"]["val4_val5"]))
    posi = pd.read_csv(checked(positivity / "transfer_predictions.csv", tm["inputs"]["detailed_input_sha256"]["val7"]))
    signed = ctx.pivot(index=["language","sentence_id"], columns="method", values="sentiment_proxy")
    positivity_scores = posi.pivot(index=["language","sentence_id"], columns="method", values="prediction")
    if not signed.index.equals(positivity_scores.index):
        raise ValueError("Contextual polarity and positivity have different sentence identities")
    scores = signed.join(positivity_scores).rename(
            columns=dict(zip(["VAL-4","VAL-5","VAL-7D","VAL-7E"], METHOD, strict=True)))[list(METHOD)]
    run = ACTIVE.get()
    if (run is None or run.historical) and (len(scores) != 608 or list(scores.count()) != [608,607,608,608]):
        raise ValueError("Sentence score inventory differs")
    data = source.join(pos).join(lex[[c for c in lex if not c.endswith("_ids")]])
    for rep, restricted, short in (("sentence_end",True,False),("sentence_end",False,False),
                                   ("sentence_end",False,True),("duration_overlap",False,False),
                                   ("trailing_window",True,False)):
        data = data.join(contextual(contribution, scores.reset_index(), rep, restricted, short))
    for rep in ("sentence_end","duration_overlap","trailing_window"):
        archived = complete(private(f"tr_contextual_{rep}.csv"))
        rebuilt = contextual(contribution, scores.reset_index(), rep)
        for method in METHOD:
            np.testing.assert_allclose(archived[f"{method}_mean"], rebuilt[f"{rep}_open_{method}_mean"], atol=1e-12, rtol=0)
    baseline_private = upstream("baseline", brain.LOCAL/"full", "oof_predictions.csv", private=True)
    oof = aligned_oof(checked(baseline_private / "oof_predictions.csv", bm["local_output_sha256"]["oof_predictions.csv"]),
                      b.responses, include_alpha=include_alpha)
    return LinguisticInputs(spec, b, data, oof, words, scores, contribution)
