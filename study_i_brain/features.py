"""Validate a teammate's direct TR features and use the existing strict design."""

from dataclasses import dataclass
from pathlib import Path
from collections.abc import Mapping

import numpy as np
import pandas as pd

from study_i_temporal.grid import N_TRS, event_bins
from .design import design
from .engine import measures
from .inputs import LANGUAGES, Inputs, Responses
from .solvers import strict_fit


@dataclass(frozen=True)
class Feature:
    """Documentation of one numeric covariate and its temporal availability."""

    name: str
    meaning: str
    units: str
    aggregation: str
    missingness: str
    provenance: str
    availability: str
    boundary: str
    controls: tuple[str, ...] = ()


@dataclass(frozen=True)
class TRFeatures:
    """Covariates in explicit language, TR and feature order."""

    languages: tuple[str, ...]
    definitions: tuple[Feature, ...]
    values: np.ndarray  # (language, TR, feature)


def load_features(table: pd.DataFrame | Path, languages: tuple[str, ...],
                  definitions: tuple[Feature, ...]) -> TRFeatures:
    """Accept a complete numeric grid and distinguish missing cells from zeros."""
    if not languages or len(set(languages)) != len(languages) or not set(languages) <= set(LANGUAGES):
        raise ValueError("Select ordered, unique original Study I language codes")
    if isinstance(table, Path):
        table = pd.read_csv(table, keep_default_na=False, na_values=[""])
    names = [item.name for item in definitions]
    keys = ["language", "tr_index"]
    if (not names or len(set(names)) != len(names) or set(names) & set(keys)
            or not table.columns.is_unique or set(table.columns) != set(keys+names)):
        raise ValueError("Feature definitions must match unique table columns beside language and tr_index")
    for item in definitions:
        metadata = (item.name,item.meaning,item.units,item.aggregation,item.missingness,
                    item.provenance,item.availability,item.boundary)
        if not all(isinstance(value,str) and value.strip() for value in metadata):
            raise ValueError(f"Incomplete feature definition: {item.name}")
        if set(item.controls) - (set(names) - {item.name}):
            raise ValueError(f"Unknown availability control for {item.name}")
    try:
        tr = pd.to_numeric(table.tr_index, errors="raise")
        if table.tr_index.map(lambda v:isinstance(v, (bool, np.bool_))).any() or not tr.isin(range(N_TRS)).all():
            raise ValueError("TR must be an integer from 0 to 129")
        indexed = table.assign(tr_index=tr.astype(int)).set_index(keys,verify_integrity=True)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid or duplicate language/TR keys: {error}") from error
    grid = pd.MultiIndex.from_product([languages,range(N_TRS)],names=keys)
    missing, unexpected = grid.difference(indexed.index), indexed.index.difference(grid)
    if len(missing) or len(unexpected):
        raise ValueError(f"Feature grid mismatch: {len(missing)} missing and {len(unexpected)} unexpected language/TR keys")
    try:
        values = indexed.reindex(grid)[names].apply(pd.to_numeric,errors="raise").to_numpy(float)
    except (TypeError, ValueError) as error:
        raise ValueError("Non-numeric feature value") from error
    if np.isinf(values).any():
        raise ValueError("Infinite features are invalid; use a blank cell for a missing measurement")
    return TRFeatures(languages,definitions,values.reshape(len(languages),N_TRS,len(definitions)))


def fit_features(features: TRFeatures, responses: Mapping[str, Responses], condition: str,
                 target_language: str, *, columns: tuple[str, ...] | None = None,
                 backend: str = "numpy") -> pd.DataFrame:
    """Return one held-out stimulus/participant observation per original TR."""
    langs = features.languages
    if target_language not in langs or set(responses) != set(langs):
        raise ValueError("Responses and target must match the selected languages")
    if condition not in ("WITHIN","ACROSS") or condition == "ACROSS" and len(langs)<2:
        raise ValueError("Choose WITHIN, or ACROSS with at least two languages")
    names = [definition.name for definition in features.definitions]
    columns = tuple(names) if columns is None else columns
    if not columns or len(set(columns))!=len(columns) or not set(columns)<=set(names):
        raise ValueError("Select at least one unique declared feature column")
    for language,response in responses.items():
        if (len(response.participant_ids)!=2 or len(set(response.participant_ids))!=2
                or response.values.shape!=(2,N_TRS) or not np.isfinite(response.values).all()):
            raise ValueError(f"{language}: expected two distinct participants with finite original TRs")
    indices = [names.index(name) for name in columns]
    matrices = {language:{0:values[:,indices]} for language,values in zip(langs,features.values,strict=True)}
    data = Inputs(dict(responses), matrices, matrices, {})
    records = []
    for fold in range(10):
        part = design(data,condition,target_language,langs,0,fold,(0,),True)
        fit = strict_fit(part.x_train,part.y_train,part.x_test,part.groups,backend)
        for target,(_, fit_column, slot) in enumerate(part.targets):
            # ACROSS and WITHIN report one row per evaluated participant/TR.
            raw = part.test_target_raw[:,target]
            mean, scale = fit.means[fit_column], fit.scales[fit_column]
            std = fit.prediction[:,fit_column]
            records.extend({"language":target_language,"condition":condition,"outer_fold":fold,
                            "participant_id":responses[target_language].participant_ids[slot],"tr_index":int(tr),
                            "scoring_target_raw":raw[i],"observed_standardized":(raw[i]-mean)/scale,
                            "predicted_standardized":std[i],"predicted_raw":std[i]*scale+mean,
                            "alpha":fit.alphas[fit_column]} for i,tr in enumerate(part.test_trs))
    return pd.DataFrame(records).sort_values(["participant_id","tr_index"],ignore_index=True)


def compare_predictions(extended: pd.DataFrame, control: pd.DataFrame) -> pd.DataFrame:
    """Score paired inputs by participant and report metric deltas on identical observations."""
    key = ["language","condition","participant_id","tr_index","outer_fold"]
    a,b = (frame.set_index(key,verify_integrity=True).sort_index() for frame in (extended,control))
    if not a.index.equals(b.index) or not a[["scoring_target_raw","observed_standardized"]].equals(
            b[["scoring_target_raw","observed_standardized"]]):
        raise ValueError("Held-out keys or observed responses differ between configurations")
    records = []
    for identity, fitted in a.groupby(level=key[:3]):
        x,y = measures(fitted.to_dict("records")),measures(b.loc[fitted.index].to_dict("records"))
        row = dict(zip(key[:3],identity,strict=True))
        for metric in ("pearson","pearson_raw","mae_raw","rmse_raw","r2_raw"):
            row[metric] = x[metric]
            row[f"delta_{metric}"] = None if x[metric] is None or y[metric] is None else x[metric]-y[metric]
        records.append(row)
    return pd.DataFrame(records)


def example() -> pd.DataFrame:
    """Run a fictional annotation and synthetic responses for documentation only."""
    languages = ("ro","es","fr")
    definitions = (
        Feature("event_count","Number of completed fictional word events","events/TR","word ends",
                "Zero for no events","Synthetic","known at event end","events in assigned TR"),
        Feature("marked_count","Fictional marker occurrences","markers/TR","word ends",
                "Zero if no marker","Synthetic","known at event end","events in assigned TR",("event_count",)),
    )
    rng = np.random.default_rng(42)
    rows, responses = [], {}
    for i,language in enumerate(languages):
        offsets = 2*np.arange(N_TRS)+1
        indices = event_bins(offsets)
        markers = rng.binomial(1,.4,N_TRS)
        events = 1+rng.binomial(1,.6,N_TRS)
        rows.extend({"language":language,"tr_index":tr,"event_count":count,"marked_count":marker}
                    for tr,count,marker in zip(indices,events,markers,strict=True))
        responses[language] = Responses((i*2,i*2+1), markers + rng.normal(0,.3,(2,N_TRS)))
    features = load_features(pd.DataFrame(rows),languages,definitions)
    extended = fit_features(features,responses,"ACROSS","fr")
    control = fit_features(features,responses,"ACROSS","fr",columns=("event_count",))
    return compare_predictions(extended,control)


if __name__ == "__main__":
    print("Synthetic documentation example. Responses and utterance features are fictional.")
    print(example().to_string(index=False))
