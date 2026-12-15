"""Verify trusted response dictionaries, cached embeddings, and author references."""

import hashlib
import json
import pickle
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from demo import demo_utils as demo
from study_i_common.io import digest
from study_i_common.configs import exact_local_file
from study_i_common.runs import ACTIVE, HISTORICAL, upstream, verify_original
from study_i_temporal.grid import N_TRS, STOP, event_bins

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "annotations/study_i/brain_encoding/baseline"
LOCAL = ROOT / "annotations/study_i/valence/.local/brain_encoding/baseline"
TR01 = ROOT / "annotations/study_i/temporal"
TR01_LOCAL = ROOT / "annotations/study_i/valence/.local/temporal/full"
LANGUAGES = tuple(demo.LANGS)
PILOT = ("ro", "fr", "es", "vi")
LAYERS = tuple(range(7))
DIMENSIONS = 768
MODEL = "distilbert-base-multilingual-cased"
REFERENCE = {"WITHIN": "monolingual_distilmbert_all", "ACROSS": "multilingual_multitrain_distilmbert_all"}


@dataclass(frozen=True)
class Responses:
    """Two original participant identifiers and their aligned responses in file order."""

    participant_ids: tuple[int, int]
    values: np.ndarray


@dataclass
class Inputs:
    """Aligned original and unimputed embeddings, responses and source hashes."""

    responses: dict[str, Responses]
    original: dict[str, dict[int, np.ndarray]]
    missing: dict[str, dict[int, np.ndarray]]
    inventory: dict


def trusted_pickle(path: Path) -> object:
    """Deserialize only the caller's known local repository artifact."""
    with path.open("rb") as stream, warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"numpy\.core\.numeric is deprecated", category=DeprecationWarning)
        return pickle.load(stream)


def validate_responses(dictionary: dict, languages: tuple[str, ...]) -> dict[str, Responses]:
    """Select Study I languages and preserve participant order from the dictionary."""
    responses = {}
    for language in languages:
        name = demo.LANGS[language]
        if name not in dictionary or not isinstance(dictionary[name], dict) or len(dictionary[name]) != 2:
            raise ValueError(f"{name} must have exactly two participant records")
        people = dictionary[name]
        ids = tuple(people)
        if any(not isinstance(identifier, (int, np.integer)) for identifier in ids):
            raise ValueError(f"{name} participant identifiers must be integers")
        series = []
        for participant, record in people.items():
            y = np.asarray(record["all"])
            if y.shape != (N_TRS,) or y.dtype.kind not in "fi" or not np.isfinite(y).all():
                raise ValueError(f"{name}/{participant}: invalid fROI all shape, data type or finite values")
            if np.ptp(y) == 0:
                raise ValueError(f"{name}/{participant}: constant fROI all response")
            series.append(y)
        responses[language] = Responses(tuple(map(int, ids)), np.stack(series))
    return responses


def token_alignment(texts: list[str], language: str) -> list[str]:
    """Check that the demo's whitespace stream has exactly one transformed token per input row."""
    def replace(text: str) -> str:
        for old, new in demo.SPECIAL_REPLACE.get(language, []):
            text = text.replace(old, new)
        return text

    tokens = replace(" ".join(texts)).split()
    per_row = [replace(text).split() for text in texts]
    bad = [i for i, words in enumerate(per_row) if len(words) != 1]
    if bad or tokens != [row[0] for row in per_row]:
        raise ValueError(f"{language}: cache extraction text is not one-to-one with source rows; first rows {bad[:8]}")
    return tokens


def validate_embeddings(payload: dict, n_source: int, dimensions: int = DIMENSIONS) -> None:
    """Validate all seven cached hidden layers and reject nonfinite rows."""
    if not isinstance(payload, dict) or set(payload) != set(LAYERS):
        raise ValueError("Cache must contain seven layers indexed 0–6")
    for layer in LAYERS:
        x = payload[layer]
        if (not isinstance(x, np.ndarray) or x.shape != (n_source, dimensions) or x.dtype.kind != "f"
                or not np.isfinite(x).all()):
            raise ValueError(f"Layer {layer} has an incompatible row count, dimension, dtype or values")


def raw_alignment(X: np.ndarray, bins: np.ndarray) -> np.ndarray:
    """Aggregate with the original NumPy mean and preserve empty rows as NaN."""
    if len(X) != len(bins) or np.any((bins < 0) | (bins >= N_TRS)):
        raise ValueError("Incompatible embedding/event assignment")
    raw = np.full((N_TRS, X.shape[1]), np.nan, dtype=X.dtype)
    for tr in np.unique(bins):
        raw[tr] = X[bins == tr].mean(axis=0)
    return raw


def source_events(transcript: pd.DataFrame) -> pd.DataFrame:
    """Keep author row identity and assign right-closed TRs to scanned source events."""
    retained = transcript.loc[transcript.end.le(STOP)]
    return pd.DataFrame({"source_row_id":retained.index, "end":retained.end.to_numpy(),
                         "tr_index":event_bins(retained.end.to_numpy())})


def load(*, source_only: bool = False) -> Inputs:
    """Load both pipelines from the same 12-language verified input inventory."""
    response_path = ROOT / "data/dict_fROI"
    active = ACTIVE.get()
    historical = active is not None and active.historical
    if historical:
        verify_original(response_path)
    response_dictionary = trusted_pickle(response_path)
    responses = validate_responses(response_dictionary, LANGUAGES)
    tr_manifest, tr, event_sha = {}, None, None
    if not source_only:
        public = upstream("temporal", TR01, "run_manifest.json")
        private = upstream("temporal", TR01_LOCAL, "source_to_tr.csv", private=True)
        tr_manifest = json.loads((public / "run_manifest.json").read_text(encoding="utf-8"))
        tr_events = private / "source_to_tr.csv"
        event_sha = digest(tr_events)
        if event_sha != tr_manifest["local_feature_sha256"][tr_events.name]:
            raise ValueError("Frozen TR-01 source-to-TR checksum mismatch")
        tr = pd.read_csv(tr_events)
    original, raw = {}, {}
    inventory = {"response_file": response_path.relative_to(ROOT).as_posix(), "response_sha256": digest(response_path),
                 "dict_language_order": list(response_dictionary), "author_model_language_order": list(LANGUAGES),
                 "non_study_response_languages": [name for name in response_dictionary if name not in demo.LANGS.values()],
                 "froi": "all", "volume_shift_already_applied_tr": 3, "additional_hemodynamic_shift_tr": 0,
                 "participants": 2 * len(responses), "participant_tr_observations": 2 * len(responses) * N_TRS,
                 "tr01_source_to_tr_sha256": event_sha, "model": MODEL,
                 "context_window_words": 100, "special_replacements": demo.SPECIAL_REPLACE, "languages": {}}
    for lang in LANGUAGES:
        source = ROOT / "transcribed" / f"{lang}.csv"
        expected = tr_manifest.get("inputs", {}).get("source_transcription_sha256", {}).get(lang)
        if historical:
            preserved = HISTORICAL / "tree/transcribed" / source.name
            expected = expected or digest(preserved)
            if digest(source) == expected:
                verify_original(source)
        if expected:
            source = exact_local_file(source, expected, ROOT/"annotations/study_i/.cache/exact")
        source_hash = digest(source)
        transcript = pd.read_csv(source)
        current = source_events(transcript)
        transcript = transcript.loc[current.source_row_id]
        strings = transcript["text"].tolist()
        if any(not isinstance(text, str) for text in strings):
            raise ValueError(f"{lang}: upstream eligible rows contain empty/non-text values")
        tokens = token_alignment(strings, lang)
        bins = current.tr_index.to_numpy()
        if tr is not None:
            audit = tr.loc[tr.language.eq(lang), current.columns].reset_index(drop=True)
            pd.testing.assert_frame_equal(audit, current.reset_index(drop=True), check_dtype=False,
                                          check_exact=True, obj=f"{lang} verified source-to-TR alignment")
        path = ROOT / "demo/cache" / f"distilmbert_{lang}"
        if not path.is_file():
            raise FileNotFoundError(f"{lang}: required original cache unavailable: {path}")
        if historical:
            verify_original(path)
        values = trusted_pickle(path)
        try:
            validate_embeddings(values, len(transcript))
        except ValueError as error:
            raise ValueError(f"{path}: {error}") from error
        raw[lang], original[lang] = {}, {}
        for layer, X in values.items():
            raw[lang][layer] = raw_alignment(X, bins)
            original[lang][layer] = demo.imputate_na(raw[lang][layer])
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*(empty slice|invalid value).*", category=RuntimeWarning)
                author = demo.preproc_align(lang, X)
            np.testing.assert_array_equal(original[lang][layer], author)
        info = responses[lang]
        inventory["languages"][lang] = {
            "response_language": demo.LANGS[lang], "participant_ids_file_order": list(info.participant_ids),
            "froi_all_dtype": [str(np.asarray(response_dictionary[demo.LANGS[lang]][pid]["all"]).dtype)
                               for pid in info.participant_ids],
            "froi_all_type": [type(response_dictionary[demo.LANGS[lang]][pid]["all"]).__name__ for pid in info.participant_ids],
            "finite_trs_per_participant": [N_TRS, N_TRS], "constant_series": 0,
            "embedding_file": path.relative_to(ROOT).as_posix(), "embedding_sha256": digest(path),
            "embedding_origin": "existing demo/cache artifact; generation checkpoint revision not serialized",
            "embedding_shapes": {layer: list(values[layer].shape) for layer in LAYERS},
            "embedding_dtypes": {layer: str(values[layer].dtype) for layer in LAYERS},
            "source_transcription_sha256": source_hash, "eligible_source_rows": len(transcript),
            "source_rows_and_whitespace_tokens_one_to_one": True,
            "ordered_transformed_text_sha256": hashlib.sha256(json.dumps(tokens, ensure_ascii=False).encode()).hexdigest(),
            "missing_embedding_trs": np.flatnonzero(~np.isfinite(raw[lang][0]).all(axis=1)).tolist(),
        }
    inventory["empty_language_trs"] = sum(len(row["missing_embedding_trs"]) for row in inventory["languages"].values())
    return Inputs(responses, original, raw, inventory)


def references() -> tuple[list[dict], dict]:
    """Load and validate real and shifted author scores as reference-only artifacts."""
    rows, checksums = [], {}
    for condition, stem in REFERENCE.items():
        for shifted in (False, True):
            name = stem + ("_circshift" if shifted else "")
            path = ROOT / "results" / name
            if ACTIVE.get() is not None and ACTIVE.get().historical:
                verify_original(path)
            data = trusted_pickle(path)
            checksums[name] = digest(path)
            scores = data if shifted else {0: data}
            expected = set(demo.SHIFTS) if shifted else {0}
            if set(scores) != expected:
                raise ValueError(f"Unexpected shifts in author artifact {name}")
            for shift, layerwise in scores.items():
                if set(layerwise) != set(LAYERS):
                    raise ValueError(f"Unexpected layer schema in {name}")
                for layer, frame in layerwise.items():
                    if condition == "WITHIN":
                        schema, lang_column, r_column = ["lang", "m1", "m2", "m"], "lang", "m"
                    else:
                        schema, lang_column, r_column = ["target_lang", "r"], "target_lang", "r"
                    if (not isinstance(frame, pd.DataFrame) or frame.columns.tolist() != schema
                            or frame[lang_column].tolist() != list(LANGUAGES)):
                        raise ValueError(f"Unexpected author reference schema or language order in {name}/{layer}")
                    if condition == "WITHIN":
                        np.testing.assert_allclose(frame.m, (frame.m1 + frame.m2) / 2, atol=1e-14, rtol=0)
                    for record in frame.to_dict("records"):
                        r = record[r_column]
                        if not np.isfinite(r) or abs(r) > 1:
                            raise ValueError(f"Invalid Pearson score in {name}/{layer}")
                        rows.append({"condition": condition, "layer": layer, "shift": shift,
                                     "language": record[lang_column], "pearson": r,
                                     "direction_1": record.get("m1"), "direction_2": record.get("m2"),
                                     "artifact": name})
    return rows, checksums
