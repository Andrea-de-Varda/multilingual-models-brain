"""Verify and score held-out encoding predictions with matched comparisons."""

from pathlib import Path

import numpy as np
import pandas as pd

from .associations import corr, interval
from .encoding import feature_plan
from .inputs import LOCAL, PUBLIC

GROUP = ["scope","condition","layer","configuration","variant"]
KEY = ["language","participant_id","tr_index","outer_fold"]
METRICS = ("pearson","pearson_raw","mae","rmse","r2")
FAMILIES = ("POS","LEXICAL","CONTEXTUAL","POSITIVITY")


def validate_pair(a: pd.DataFrame, b: pd.DataFrame) -> None:
    """Require matching held-out keys and future-response scales."""
    for data in (a,b):
        if data.duplicated(KEY).any() or not data.outer_fold.eq(data.tr_index//13).all():
            raise ValueError("Duplicate prediction or wrong outer fold")
    ordered = [d.set_index(KEY).sort_index() for d in (a,b)]
    if not ordered[0].index.equals(ordered[1].index):
        raise ValueError("Nonidentical paired prediction keys")
    np.testing.assert_array_equal(ordered[0][["observed","observed_std"]],ordered[1][["observed","observed_std"]])


def validate_predictions(frame: pd.DataFrame, languages: tuple) -> None:
    """Validate all models against the same complete language/participant/TR population."""
    ref = None
    for _,g in frame.groupby(["configuration","variant"],sort=False):
        if len(g)!=260*len(languages) or set(g.language)!=set(languages):
            raise ValueError("Unexpected group size or population")
        n = g.groupby(["language","participant_id"]).tr_index.nunique()
        if not n.eq(130).all() or not n.groupby(level=0).size().eq(2).all():
            raise ValueError("Incomplete participant trajectories")
        if ref is None:
            ref = g
        validate_pair(g,ref)
        if g.condition.eq("ACROSS").all() and not g.groupby(["language","tr_index"]).predicted.nunique().eq(1).all():
            raise ValueError("ACROSS is one stimulus prediction evaluated against two people")


def replay(frame: pd.DataFrame, archive: pd.DataFrame) -> dict:
    """Require equivalent EMB-only predictions and alpha selection before interpreting increments."""
    condition, layer = frame.iloc[0][["condition","layer"]]
    new = frame[frame.configuration.eq("EMB")].set_index(KEY).sort_index()
    old = archive[archive.condition.eq(condition)&archive.layer.eq(layer)].set_index(KEY).sort_index()
    if not new.index.equals(old.index):
        raise ValueError("Baseline replay keys differ")
    row = {"condition":str(condition),"layer":int(layer),"n":len(new)}
    for a,b in (("predicted","predicted_raw"),("predicted_std","predicted_standardized"),
                ("observed","scoring_target_raw"),("observed_std","observed_standardized"),("alpha","selected_alpha")):
        x,y = new[a],old[b]
        np.testing.assert_allclose(x,y,atol=2e-8 if a!="alpha" else 0,rtol=0,err_msg=f"{condition} L{layer} {a}")
        row[f"max_abs_{a}_difference"] = float(np.max(np.abs(x-y)))
    return row


def metrics(g: pd.DataFrame) -> dict:
    obs,pred = g.observed.to_numpy(),g.predicted.to_numpy()
    error = obs-pred
    return dict(pearson=corr(g.observed_std,g.predicted_std),pearson_raw=corr(obs,pred),
                mae=np.abs(error).mean(),rmse=np.sqrt(np.mean(error**2)),
                r2=1-np.sum(error**2)/np.sum((obs-obs.mean())**2),prediction_evaluations=len(g))


def summarize(frame: pd.DataFrame) -> tuple[pd.DataFrame,pd.DataFrame,pd.DataFrame]:
    records = [{**dict(zip(GROUP+["language","participant_id"],k,strict=True)),**metrics(g)}
               for k,g in frame.groupby(GROUP+["language","participant_id"],sort=False)]
    p = pd.DataFrame(records)
    l = p.groupby(GROUP+["language"],as_index=False)[list(METRICS)].mean()
    l["participant_evaluations"] = 2
    l["tr_per_participant"] = 130
    l["unique_stimulus_predictions"] = np.where(l.condition.eq("ACROSS"),130,260)
    alpha_unit = GROUP+["language","outer_fold","alpha"]
    ac = frame[frame.condition.eq("ACROSS")].drop_duplicates(alpha_unit)[alpha_unit]
    wi = frame[frame.condition.eq("WITHIN")].drop_duplicates(alpha_unit+["participant_id"])[alpha_unit]
    alpha = pd.concat([ac,wi]).groupby(GROUP+["alpha"],as_index=False).size().rename(columns={"size":"fits"})
    return p,l,alpha


def paired_values(delta: np.ndarray, seed: int, draws: int) -> tuple:
    """Use one language as the paired resampling unit."""
    delta = delta[np.isfinite(delta)]
    if not len(delta):
        return (0,np.nan,np.nan,np.nan,0)
    indices = np.random.default_rng(seed).integers(len(delta),size=(draws,len(delta)))
    lo,hi = interval(delta[indices].mean(axis=1))
    return len(delta),delta.mean(),lo,hi,int((delta>0).sum())


def comparisons(l: pd.DataFrame, spec: dict) -> tuple[pd.DataFrame,pd.DataFrame]:
    """Report all fixed contrasts with higher values consistently denoting improvement."""
    summary, by_language = [],[]
    for group,g in l.groupby(GROUP[:3]):
        scope,cond,layer = group
        lookup = {k:x.set_index("language") for k,x in g.groupby(GROUP[3:])}
        pairs = []
        for (model,variant) in lookup:
            if variant:
                if not model.endswith("_AVAIL"):
                    pairs.append((model,variant,model+"_AVAIL","sensitivity"))
                continue
            if model!="MEAN" and ("MEAN","") in lookup:
                pairs.append((model,"","MEAN","training_mean"))
            if model=="EMB+NUISANCE":
                pairs.append((model,"","EMB","nuisance_increment"))
            family = model.split("+")[-1]
            if family in FAMILIES:
                base = model.rsplit("+",1)[0]
                matched = base if family=="POS" else model+"_AVAIL"
                if matched!=base:
                    pairs.append((model,"",base,"total_increment"))
                purpose = "primary" if scope=="full" and cond=="ACROSS" and layer==4 and model.startswith("EMB+") else "matched"
                pairs.append((model,"",matched,purpose))
        for model,variant,control,purpose in pairs:
            control_variant = variant if variant else ""
            if (control,control_variant) not in lookup:
                continue
            a,b = lookup[model,variant],lookup[control,control_variant]
            if not a.index.equals(b.index):
                raise ValueError("Comparison omits languages")
            delta = a[list(METRICS)]-b[list(METRICS)]
            delta[["mae","rmse"]] *= -1
            fixed = dict(zip(GROUP[:3],group,strict=True))|dict(configuration=model,variant=variant,control=control,comparison=purpose)
            for population in (["all","es"] if scope=="full" and layer==4 and not variant and "LEXICAL" in model else ["all"]):
                sub = delta if population=="all" else delta.loc[["es"]]
                for metric in METRICS:
                    n,avg,lo,hi,wins = paired_values(sub[metric].to_numpy(),spec["seed"],spec["bootstrap_draws"])
                    summary.append(fixed|dict(population=population,metric=metric,n=n,mean_delta=avg,
                                              ci_lo=lo if n>1 else np.nan,ci_hi=hi if n>1 else np.nan,improved=wins))
            by_language.extend(fixed|row for row in delta.reset_index().to_dict("records"))
    return pd.DataFrame(summary),pd.DataFrame(by_language)


def write_encoding(frame: pd.DataFrame, diagnostics: pd.DataFrame, verification: list[dict], spec: dict, *,
                   public_dir: Path = PUBLIC, private_dir: Path = LOCAL) -> None:
    """Write reusable aggregates and private fold-level results."""
    compression = {"method":"gzip","mtime":0}
    frame.to_csv(private_dir/"oof_predictions.csv.gz",index=False,compression=compression)
    diagnostics.to_csv(private_dir/"feature_preprocessing_folds.csv.gz",index=False,compression=compression)
    prep = diagnostics.melt(id_vars=["scope","condition","layer","language","outer_fold","inner_fold"],
                            var_name="family",value_name="inactive")
    prep["inactive"] = prep.inactive.fillna("").str.split("|")
    prep = prep.explode("inactive",ignore_index=True)
    prep = prep[prep.inactive.ne("")].assign(partition=lambda x: np.where(x.inner_fold.eq(-1),"outer","inner"))
    counts = prep.groupby(["scope","condition","layer","family","partition","inactive"],as_index=False).size()
    counts.to_csv(public_dir/"feature_preprocessing_inactive_counts.csv",index=False)
    p,l,alpha = summarize(frame)
    p.to_csv(private_dir/"encoding_by_participant.csv",index=False)
    l.to_csv(public_dir/"encoding_by_language.csv",index=False)
    l.groupby(GROUP,as_index=False)[list(METRICS)].mean().to_csv(public_dir/"encoding_summary.csv",index=False)
    alpha.to_csv(public_dir/"encoding_alphas.csv",index=False)
    paired,individual = comparisons(l,spec)
    paired.to_csv(public_dir/"encoding_paired_comparisons.csv",index=False)
    individual.to_csv(public_dir/"encoding_paired_by_language.csv",index=False)
    paired[paired.scope.eq("quality")|paired.layer.eq(6)|paired.variant.ne("")|paired.population.eq("es")].to_csv(
        public_dir/"encoding_sensitivities.csv",index=False)
    pd.DataFrame(verification).to_csv(public_dir/"encoding_baseline_replay.csv",index=False)
    rows = []
    for (name,variant),(emb,columns) in feature_plan(spec,True).items():
        family = name.split("+")[-1]
        matched = name.rsplit("+",1)[0] if family=="POS" else name+"_AVAIL" if family in FAMILIES else ""
        rows.append(dict(configuration=name,variant=variant,has_embedding=emb,embedding_dimension=768 if emb else 0,
                         linguistic_dimension=len(columns),dimension=len(columns)+768*emb,
                         linguistic_columns="|".join(columns),matched_control=matched))
    pd.DataFrame(rows).to_csv(public_dir/"encoding_configuration_registry.csv",index=False)
