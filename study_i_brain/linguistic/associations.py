"""Language and temporal associations with the archived strict predictions."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from study_i_pos.alignment import CONTENT, LEXICAL

from .inputs import KEY, LOCAL, METHOD, PUBLIC, baseline_reports, temporal_reports

PRIMARY = "sentence_end_restricted_val4"


def corr(x: np.ndarray, y: np.ndarray) -> float:
    """Return Pearson r with undefined constant-input results represented as NaN."""
    x, y = np.asarray(x), np.asarray(y)
    if len(x) < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def holm(p: np.ndarray) -> np.ndarray:
    """Adjust the fixed family of three language-level p-values."""
    order = np.argsort(p)
    result = np.empty_like(p)
    result[order] = np.minimum(1, np.maximum.accumulate(p[order]*np.arange(len(p),0,-1)))
    return result


def interval(values: np.ndarray) -> tuple[float, float]:
    finite = np.asarray(values)[np.isfinite(values)]
    return tuple(np.quantile(finite,(.025,.975))) if len(finite) else (np.nan,np.nan)


def pair(x: pd.DataFrame, predictor: str, outcome: str, seed: int,
         draws: int = 0, covariate: str | None = None) -> dict:
    """Summarize a one-predictor association and pair-resampled uncertainty."""
    arr = x[[predictor,outcome]+([covariate] if covariate else [])].dropna().to_numpy(float)
    def coefficients(a: np.ndarray) -> tuple[float,float]:
        r = rankdata(a, axis=0)
        if covariate:
            for sample in (a,r):
                z = np.column_stack((np.ones(len(sample)), sample[:,2]))
                sample[:,:2] -= z @ np.linalg.lstsq(z,sample[:,:2],rcond=None)[0]
        return corr(r[:,0],r[:,1]), corr(a[:,0],a[:,1])
    rho, pearson = coefficients(arr.copy())
    bounds = [(np.nan,np.nan)]*2
    if draws:
        rng = np.random.default_rng(seed)
        boot = np.array([coefficients(arr[ix].copy()) for ix in rng.integers(len(arr),size=(draws,len(arr)))])
        bounds = [interval(v) for v in boot.T]
    return dict(predictor=predictor,outcome=outcome,n=len(arr),spearman=rho,pearson=pearson,
                spearman_lo=bounds[0][0],spearman_hi=bounds[0][1],pearson_lo=bounds[1][0],pearson_hi=bounds[1][1],
                spearman_p=spearmanr(arr[:,0],arr[:,1]).pvalue if np.isfinite(rho) and not covariate else np.nan)


def language_analysis(s: dict, data: pd.DataFrame, words: pd.DataFrame,
                      scores: pd.DataFrame, contribution: pd.DataFrame, *,
                      public_dir: Path = PUBLIC, private_dir: Path = LOCAL) -> None:
    """Summarize language/passage observations directly from source linguistic units."""
    m = pd.read_csv(baseline_reports()/"strict_baseline_metrics.csv")
    m = m[(m.experiment=="BRAIN-01B") & m["shift"].eq(0)]
    r = pd.read_csv(baseline_reports()/"fmri_reliability.csv").set_index("language")
    l = r[["participant_pearson"]].assign(mean_lag1=r[["p1_lag1","p2_lag1"]].mean(axis=1))
    for level in (4,6):
        for condition in ("WITHIN","ACROSS"):
            subset = m[m.layer.eq(level) & m.condition.eq(condition)].set_index("language")
            for metric in ("pearson","pearson_raw"):
                l[f"{condition.lower()}_l{level}_{metric}"] = subset[metric]
        l[f"across_minus_within_l{level}"] = l[f"across_l{level}_pearson"]-l[f"within_l{level}_pearson"]
    a = data.groupby(level=0).sum(numeric_only=True)
    l["source_rate"] = a.source_count / 260
    l["source_chars_mean"] = a.source_chars_total / a.source_count
    l["source_nonspace_chars_mean"] = a.source_nonspace_chars_total / a.source_count
    l["source_timestamp_coverage"] = a.source_timestamp_coverage / 130
    for tag in (*LEXICAL,"content"):
        l[f"{tag}_proportion"] = a[f"{tag}_count"] / a.lexical_count
    w = words[words.upos.isin(CONTENT) & words.status.eq("assigned")].copy()
    w["absolute"] = w.val2_score.abs()
    grouped = w.groupby("language")
    l["val2_content_mean"] = grouped.val2_score.mean()
    l["val2_content_mean_absolute"] = grouped.absolute.mean()
    l["val2_content_coverage"] = grouped.val2_score.count()/grouped.size()
    np.testing.assert_array_equal(grouped.val2_score.count().reindex(a.index),a.val2_content_scored)
    c = contribution[contribution.representation.eq("sentence_end") & ~contribution.crosses_source_blocks &
                     ~contribution.source_outside_assigned_block]
    c = c.merge(scores.reset_index(),on=["language","sentence_id"],validate="one_to_one").groupby("language")
    for k in METHOD:
        l[f"{k}_mean"] = c[k].mean()
        l[f"{k}_sd"] = c[k].std(ddof=0)
        l[f"{k}_scored_sentences"] = c[k].count()
    quality = pd.read_csv(temporal_reports()/"language_quality.csv").set_index("language")
    duration = pd.read_csv(temporal_reports()/"sentence_duration_summary.csv").set_index("language")
    l = l.join(quality).join(duration[["sentences","crosses_blocks","over_30_s","duration_s_mean","duration_s_max"]])
    l["alice_passage"] = np.where(l.index.isin(["af","nl","fr"]),"paper reports alternate excerpt","shared excerpt")
    l.to_csv(private_dir/"language_inventory_exact.csv")
    private = ["val2_content_mean","val2_content_mean_absolute"]+[f"{k}_{j}" for k in METHOD for j in ("mean","sd")]
    public = l.drop(columns=private)
    for k in private:
        public[k+"_rank"] = l[k].rank()
    public.to_csv(public_dir/"language_inventory.csv")
    primary = s["primary_associations"]
    outcome = "across_l4_pearson"
    seed, draws = s["seed"],s["bootstrap_draws"]
    rows = [pair(l,k,outcome,seed,draws)|{"analysis":"primary"} for k in primary]
    for row,p in zip(rows,holm(np.array([r["spearman_p"] for r in rows])),strict=True):
        row["spearman_p_holm"] = p
    for k in primary:
        for y in ("across_l4_pearson_raw","across_minus_within_l4","across_l6_pearson"):
            rows.append(pair(l,k,y,seed,draws)|{"analysis":"sensitivity"})
        rows.append(pair(l,k,outcome,seed,draws,covariate="participant_pearson")|{"analysis":"partial_reliability"})
    rows.append(pair(l[l.pos_sensitivity_included],primary[0],outcome,seed,draws)|{"analysis":"pos_quality"})
    for k in ("xlmr_mean","val2_content_coverage","val2_content_mean_absolute","participant_pearson",
              "mean_lag1","source_rate","source_chars_mean","source_timestamp_coverage",*(f"{tag}_proportion" for tag in LEXICAL)):
        rows.append(pair(l,k,outcome,seed,draws)|{"analysis":"exploratory"})
    result = pd.DataFrame(rows)
    result.loc[result.analysis.ne("primary"),"spearman_p"] = np.nan
    result.to_csv(public_dir/"language_associations.csv",index=False)
    loo = [pair(l.drop(lang),k,outcome,seed)|{"omitted_language":lang} for k in primary for lang in l.index]
    pd.DataFrame(loo).drop(columns="spearman_p").to_csv(public_dir/"language_leave_one_out.csv",index=False)


def participant_errors(oof: pd.DataFrame, responses: dict) -> tuple[pd.DataFrame,pd.DataFrame]:
    """Validate matched responses, normalize descriptively and aggregate by stimulus."""
    rows = oof.copy()
    ids = ["layer",*KEY,"participant_id"]
    pairs = rows.pivot(index=ids,columns="condition",values="scoring_target_raw")
    np.testing.assert_array_equal(pairs.ACROSS,pairs.WITHIN)
    scales = {(lang,pid):float(np.std(v)) for lang, r in responses.items()
              for pid,v in zip(r.participant_ids,r.values,strict=True)}
    rows["participant_sd"] = [scales[k] for k in rows[["language","participant_id"]].itertuples(index=False,name=None)]
    if not rows.participant_sd.gt(0).all():
        raise ValueError("Nonpositive participant response scale")
    rows["residual_raw"] = rows.scoring_target_raw-rows.predicted_raw
    rows["residual_std"] = rows.observed_standardized-rows.predicted_standardized
    rows["absolute_raw"] = rows.residual_raw.abs()
    rows["squared_raw"] = rows.residual_raw**2
    rows["absolute_std"] = rows.residual_std.abs()
    rows["absolute_norm"] = rows.absolute_raw/rows.participant_sd
    keys = ["condition","layer",*KEY]
    if not rows.groupby(keys).participant_id.nunique().eq(2).all():
        raise ValueError("Every stimulus requires two participant evaluations")
    return rows,rows.groupby(keys)[["absolute_raw","squared_raw","absolute_std","absolute_norm"]].mean()


def sufficient(values: np.ndarray) -> np.ndarray:
    """Store counts, sums and cross-products in one augmented matrix."""
    x = np.column_stack((np.ones(len(values)),values))
    return x.T@x


def centered(stats: np.ndarray) -> np.ndarray:
    """Recover within-language cross-products from augmented sufficient statistics."""
    n = np.maximum(1,stats[...,0,0])
    return stats[...,1:,1:]-stats[...,1:,0,None]*stats[...,None,0,1:]/n[...,None,None]


def slope(gram: np.ndarray) -> np.ndarray:
    """Estimate the first coefficient, tolerating redundant nuisance columns."""
    x = gram[...,:-1,:-1]
    cross = gram[...,:-1,-1,None]
    inv = np.linalg.pinv(x,hermitian=True,rcond=1e-10)
    return np.where(x[...,0,0]>1e-10,(inv@cross)[...,0,0],np.nan)


def temporal_fit(t: pd.DataFrame, predictor: str, outcome: str, controls: list[str], seed: int,
                 draws: int = 0) -> tuple[dict,list[dict]]:
    """Within-language effects and pooled fixed-effect slopes with dependent bootstraps."""
    columns = [predictor,*[k for k in controls if k!=predictor],outcome]
    t = t[columns].dropna()
    groups = list(t.groupby(level="language",sort=True))
    ncols = len(columns)+1
    blocks = np.zeros((len(groups),10,ncols,ncols))
    local = []
    for j,(lang,g) in enumerate(groups):
        for block, samples in g.groupby(g.index.get_level_values("tr_index")//13):
            blocks[j,block] = sufficient(samples.to_numpy(float))
        local.append({"language":lang,"n":len(g),"slope":float(slope(centered(blocks[j].sum(axis=0))))})
    pooled = centered(blocks.sum(axis=1))
    point = float(slope(pooled.sum(axis=0)))
    cluster = block = (np.nan,np.nan)
    if draws:
        rng = np.random.default_rng(seed)
        count = len(groups)
        cluster = interval(slope(pooled[rng.integers(count,size=(draws,count))].sum(axis=1)))
        sampled = rng.integers(10,size=(draws,count,10))
        within = blocks[np.arange(count)[None,:,None],sampled].sum(axis=2)
        block = interval(slope(centered(within).sum(axis=1)))
    for j, row in enumerate(local):
        row["slope_omitting_language"] = float(slope(np.delete(pooled,j,axis=0).sum(axis=0)))
    return {"n":len(t),"languages":len(groups),"slope":point,"cluster_lo":cluster[0],"cluster_hi":cluster[1],
            "block_lo":block[0],"block_hi":block[1],"bootstrap_draws":draws},local


def temporal_analysis(s: dict, data: pd.DataFrame, oof: pd.DataFrame, responses: dict,
                      contribution: pd.DataFrame, *, public_dir: Path = PUBLIC, private_dir: Path = LOCAL) -> None:
    """Run fixed retrospective error associations and availability diagnostics."""
    participants, errors = participant_errors(oof,responses)
    compression = {"method":"gzip","mtime":0}
    participants.to_csv(private_dir/"baseline_participant_errors.csv.gz",index=False,compression=compression)
    t = data.copy()
    for level in (4,6):
        for cond in ("ACROSS","WITHIN"):
            t = t.join(errors.loc[(cond,level)].add_prefix(f"{cond.lower()}_{level}_"))
        t[f"paired_{level}_absolute_norm"] = t[f"across_{level}_absolute_norm"]-t[f"within_{level}_absolute_norm"]
    t.to_csv(private_dir/"temporal_join.csv.gz",compression=compression)
    y = "across_4_absolute_norm"
    predictors = ("content_proportion","val2_content_mean",PRIMARY+"_mean")
    ctx = ("events","valid","withheld","unavailable","no_event","missing")
    nuisance = s["nuisance"]
    controls = {predictors[0]:nuisance+["lexical_count","word_no_end_event"],
                predictors[1]:nuisance+s["lexical_availability"],
                predictors[2]:nuisance+[f"{PRIMARY}_{k}" for k in ctx]}
    results,local = [],[]
    def fit(subset: pd.DataFrame, x: str, outcome: str, label: str, adjustment: list[str], draws: int = 0) -> None:
        for cov in ([],adjustment):
            tag = {"analysis":label,"predictor":x,"outcome":outcome,"adjusted":bool(cov)}
            row, lang = temporal_fit(subset,x,outcome,cov,s["seed"],draws)
            results.append(tag|row|{"controls":"|".join(cov)})
            local.extend(tag|k for k in lang)
    for x in predictors:
        fit(t,x,y,"primary",controls[x],s["bootstrap_draws"])
        for yy in ("across_4_squared_raw","within_4_absolute_norm","paired_4_absolute_norm",
                   "across_4_absolute_raw","across_4_absolute_std","across_6_absolute_norm"):
            fit(t,x,yy,"outcome_sensitivity",controls[x])
    fit(t.loc[~t.index.get_level_values(0).isin(["mr","ta"])],predictors[0],y,"pos_quality",controls[predictors[0]])
    fit(t[t.val2_content_scored.ge(2)],predictors[1],y,"lexical_at_least_two_scores",controls[predictors[1]])
    for x in ("val2_content_coverage","val2_content_missing_mean","val2_content_mean_absolute"):
        fit(t,x,y,"lexical_availability_or_intensity",nuisance+s["lexical_availability"])
    t["retained_sentence_event"] = t[PRIMARY+"_events"].gt(0)
    for x in ("retained_sentence_event",PRIMARY+"_no_event",PRIMARY+"_withheld",PRIMARY+"_missing"):
        fit(t,x,y,"context_availability",nuisance)
    common = [f"sentence_end_restricted_{k}_mean" for k in METHOD]
    for x in common:
        fields = nuisance+[f"{x[:-5]}_{k}" for k in ctx]
        fit(t.dropna(subset=common),x,y,"identical_context_cases",fields)
    for rep in ("sentence_end_restricted_val5","sentence_end_restricted_xlmr","sentence_end_restricted_mbert",
                "sentence_end_open_val4","duration_overlap_open_val4","trailing_window_restricted_val4",
                "sentence_end_open_short_val4"):
        fit(t,rep+"_mean",y,"context_sensitivity",nuisance+[f"{rep}_{k}" for k in ctx])
    pd.DataFrame(results).to_csv(public_dir/"temporal_associations.csv",index=False)
    pd.DataFrame(local).to_csv(public_dir/"temporal_by_language_leave_one_out.csv",index=False)
    boundary = []
    for (lang,sub) in t.groupby(level=0):
        c = contribution[(contribution.language==lang) & contribution.representation.eq("sentence_end")]
        for method in METHOD:
            field = f"sentence_end_restricted_{method}"
            boundary.append({"language":lang,"method":method,"tr_count":len(sub),
                             "withheld_sentences":c.loc[c.crosses_source_blocks | c.source_outside_assigned_block,"sentence_id"].nunique(),
                             "withheld_trs":sub[f"{field}_withheld"].gt(0).sum(),
                             "remaining_event_trs":sub[f"{field}_events"].gt(0).sum(),
                             "valid_score_trs":sub[f"{field}_valid"].gt(0).sum(),
                             "no_event_trs":sub[f"{field}_no_event"].sum(),
                             "unavailable_sentences_retained":sub[f"{field}_unavailable"].sum(),
                             "missing_mean_trs":sub[f"{field}_missing"].sum(),
                             "lexical_score_trs":sub.val2_content_mean.notna().sum(),
                             "lexical_no_eligible_trs":sub.val2_content_no_eligible_words.sum()})
    pd.DataFrame(boundary).to_csv(public_dir/"temporal_boundary_missingness.csv",index=False)
