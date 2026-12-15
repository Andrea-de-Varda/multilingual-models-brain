"""Fit the fixed Ridge comparisons with shared fold-local embedding spectra."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.linalg import eigh

from study_i_brain import design as d
from study_i_brain.solvers import ALPHAS, target_scale
from study_i_common.io import digest

from .inputs import LOCAL, POS, SPEC_SHA, CONTEXT_FIELDS

PRIMARY = "sentence_end_restricted"


def feature_plan(spec: dict, variants: bool = False) -> dict:
    """Map predefined score and availability contrasts to ordered columns."""
    nu = tuple(spec["nuisance"])
    configs = {("MEAN", ""): (False, ()), ("NUISANCE", ""): (False, nu),
               ("EMB", ""): (True, ()), ("EMB+NUISANCE", ""): (True, nu)}
    for emb in (False, True):
        prefix = ("EMB+" if emb else "") + "NUISANCE+"
        configs[prefix+"POS", ""] = (emb, nu + tuple(POS))
        lex = nu + tuple(spec["lexical_availability"])
        configs[prefix+"LEXICAL_AVAIL", ""] = (emb, lex)
        configs[prefix+"LEXICAL", ""] = (emb, lex + ("val2_content_mean",))
        choices = [("CONTEXTUAL", PRIMARY+"_val4", ""), ("POSITIVITY", PRIMARY+"_xlmr", "")]
        if variants and emb:
            choices += [("CONTEXTUAL", PRIMARY+"_val5", "val5"), ("POSITIVITY", PRIMARY+"_mbert", "mbert"),
                        ("CONTEXTUAL", "sentence_end_open_val4", "unrestricted"),
                        ("CONTEXTUAL", "duration_overlap_open_val4", "duration"),
                        ("CONTEXTUAL", "trailing_window_restricted_val4", "trailing"),
                        ("CONTEXTUAL", "sentence_end_open_short_val4", "exclude_over_30")]
        for family, field, variant in choices:
            avail = nu + tuple(f"{field}_{item}" for item in CONTEXT_FIELDS[:-1])
            configs[prefix+family+"_AVAIL", variant] = emb, avail
            configs[prefix+family, variant] = emb, avail + (field+"_mean",)
    if not variants and list(sorted(k[0] for k in configs)) != sorted(spec["configurations"]):
        raise ValueError("Encoding registry differs from frozen specification")
    return configs


def preprocess(train: np.ndarray, evaluation: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit columnwise imputation/scale, making training-inactive columns inert."""
    finite = np.isfinite(train)
    count = finite.sum(axis=0)
    center = np.divide(np.where(finite, train, 0).sum(axis=0), count, out=np.zeros(train.shape[1]), where=count>0)
    a = np.where(finite, train-center, 0)
    b = np.where(np.isfinite(evaluation), evaluation-center, 0)
    # Match the strict baseline's population scaler on mean-imputed training rows.
    # A true constant remains inert even if summation perturbs its center.
    scale = np.sqrt(np.mean(a*a, axis=0))
    hi = np.max(np.where(finite, train, -np.inf), axis=0)
    lo = np.min(np.where(finite, train, np.inf), axis=0)
    active = (count>0)&(hi>lo)&(scale>0)
    a[:,~active] = 0
    b[:,~active] = 0
    scale[~active] = 1
    return a/scale, b/scale, ~active


def eigen(gram: np.ndarray, backend: str) -> tuple[np.ndarray, np.ndarray]:
    if backend == "torch_cuda":
        import torch
        vals, vecs = torch.linalg.eigh(torch.as_tensor(gram, device="cuda"))
        return vals.cpu().numpy(), vecs.cpu().numpy()
    return eigh(gram, overwrite_a=True, check_finite=False)


def ridge_predictions(x: np.ndarray, t: np.ndarray, y: np.ndarray, z: np.ndarray, w: np.ndarray,
                      plan: dict, backend: str, selected: dict | None = None) -> dict:
    """Predict Ridge across ordered alphas using one embedding eigensystem.

    x and z are (training rows, embedding or property columns), t and w
    are the corresponding evaluation rows, and y is (training rows, targets).
    In the primal system eliminate the embedding coefficients by a Schur
    complement. In the dual system use the Woodbury update for appended z,
    so the small solve has one row per added property. The alpha penalizes
    every included column equally in the fold-local standardized space.
    """
    dim = x.shape[1]
    use_emb = any(is_emb for is_emb, _ in plan.values())
    dual = x.shape[0] <= dim
    if use_emb:
        roots, basis = eigen(x@x.T if dual else x.T@x, backend)
        roots = np.maximum(roots, 0)
        right = basis.T @ (np.column_stack((y,z)) if dual else x.T@np.column_stack((y,z)))
        test = (t@x.T if dual else t)@basis
    ztz = z.T@z
    zty = z.T@y

    def prediction(is_emb: bool, columns: tuple, alpha_ix: int) -> np.ndarray:
        a = ALPHAS[alpha_ix]
        ix = np.array(columns, dtype=int)
        yt = y.shape[1]
        if is_emb:
            transformed = right[:,:yt] / (roots[:,None]+a)
            base = test@transformed
        else:
            base = np.zeros((len(t),yt))
        if not len(ix):
            return base
        small = ztz[np.ix_(ix,ix)] + a*np.eye(len(ix))
        rhs = zty[ix]
        test_small = w[:,ix]
        if is_emb:
            q = right[:,yt+ix]
            inv = q/(roots[:,None]+a)
            test_small = test_small - test@inv
            if dual:
                small = a*(q.T@inv+np.eye(len(ix)))
                rhs = a*(q.T@transformed)
            else:
                small = small - q.T@inv
                rhs = rhs - q.T@transformed
        return base+test_small@np.linalg.solve(small,rhs)

    results = {}
    for key, (emb, col) in plan.items():
        if selected is None:
            results[key] = np.stack([prediction(emb,col,k) for k in range(len(ALPHAS))])
        else:
            result = np.empty((len(t), y.shape[1]))
            for idx in set(selected[key]):
                mask = selected[key]==idx
                result[:,mask] = prediction(emb,col,int(idx))[:,mask]
            results[key] = result
    return results


def fold_fit(frame: d.Design, tr: np.ndarray, te: np.ndarray, cols: list[str], plan: dict, backend: str) -> tuple:
    """Fit all predeclared configurations on identical nested folds."""
    def prep(training: np.ndarray, x_eval: np.ndarray, z_eval: np.ndarray):
        x,t,ex = preprocess(frame.x_train[training].astype(float),x_eval.astype(float))
        z,w,ez = preprocess(tr[training], z_eval)
        y, center, scale = target_scale(frame.y_train[training])
        return (x,t,y,z,w), center, scale, ex, ez
    loss = {key:0. for key in plan}
    prep_records = []
    for j,(train,valid) in enumerate(d.inner_splits(frame.groups)):
        mats,m,s,ex,ez = prep(train,frame.x_train[valid],tr[valid])
        reference = (frame.y_train[valid]-m)/s
        for key,p in ridge_predictions(*mats, plan,backend).items():
            loss[key] += ((p-reference)**2).mean(axis=1)/5
        prep_records.append((j,ex,ez))
    selected = {key: values.argmin(axis=0) for key,values in loss.items()}
    mats,m,s,ex,ez = prep(np.arange(len(tr)),frame.x_test,te)
    prep_records.append((-1,ex,ez))
    predictions = ridge_predictions(*mats,plan,backend,selected)
    return predictions, selected, m, s, prep_records


def run_group(b, data: pd.DataFrame, spec: dict, language_set: tuple, condition: str, layer: int,
              scope: str, backend: str, *, cache_root: Path = LOCAL) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit or resume one independently checksummed population/condition/layer."""
    configs = feature_plan(spec, variants=scope=="full" and condition=="ACROSS" and layer==4)
    if scope=="quality":
        configs = {k:v for k,v in configs.items() if k[0] in ("EMB+NUISANCE","EMB+NUISANCE+POS")}
    elif layer==6:
        configs = {k:v for k,v in configs.items() if v[0]}
    cols = list(dict.fromkeys(c for _,columns in configs.values() for c in columns))
    design_plan = {k:(emb,tuple(cols.index(c) for c in names)) for k,(emb,names) in configs.items()}
    signature = hashlib.sha256(json.dumps([SPEC_SHA, scope, condition, layer,language_set,backend,b.inventory,
                                          digest(Path(__file__)), digest(Path(__file__).with_name("inputs.py")),
                                          digest(Path(__file__).parents[1]/"design.py"),
                                          digest(Path(__file__).parents[1]/"solvers.py")],
                                         sort_keys=True).encode()+np.ascontiguousarray(data[cols].to_numpy(dtype=float)).tobytes()).hexdigest()[:20]
    directory = cache_root/"cache"/f"{scope}_{condition}_{layer}_{signature}"
    directory.mkdir(parents=True,exist_ok=True)
    frames, meta = [], []
    for lang in language_set:
        saved, saved_diag = (directory/f"{lang}{suffix}.csv.gz" for suffix in ("","_prep"))
        flag = directory/f"{lang}.done"
        if flag.exists():
            if flag.read_text().split() != [digest(saved),digest(saved_diag)]:
                raise ValueError("Encoding cache checksum mismatch")
            frames.append(pd.read_csv(saved,keep_default_na=False))
            meta.append(pd.read_csv(saved_diag,keep_default_na=False))
            continue
        records, prep_rows = [], []
        for fold in range(10):
            frame = d.design(b,condition,lang,language_set,layer,fold,(0,),True)
            tr = np.concatenate([data.loc[k,cols].to_numpy(float)[frame.train_trs] for k in frame.train_languages])
            if condition=="ACROSS":
                tr = np.concatenate([tr,tr])
            te = data.loc[lang,cols].to_numpy(float)[frame.test_trs]
            pred, idx, m, s, diagnostics = fold_fit(frame,tr,te,cols,design_plan,backend)
            for j,ex,ez in diagnostics:
                prep_rows.append({"scope":scope,"condition":condition,"language":lang,"layer":layer,"outer_fold":fold,
                                  "inner_fold":j,"inactive_linguistic":"|".join(np.array(cols)[ez]),
                                  "inactive_embeddings":"|".join(map(str,np.flatnonzero(ex)))})
            for _,column,slot in frame.targets:
                y = frame.test_original_raw[:,slot if condition=="ACROSS" else column]
                for (cfg,variant),p in pred.items():
                    records.extend({"scope":scope,"condition":condition,"layer":layer,"language":lang,
                                    "participant_id":b.responses[lang].participant_ids[slot],"tr_index":int(i),"outer_fold":fold,
                                    "configuration":cfg,"variant":variant,"alpha":ALPHAS[idx[cfg,variant][column]] if cfg!="MEAN" else 0,
                                    "observed":y[k],"observed_std":(y[k]-m[column])/s[column],
                                    "predicted_std":p[k,column],"predicted":p[k,column]*s[column]+m[column]}
                                   for k,i in enumerate(frame.test_trs))
        frame_data, frame_meta = pd.DataFrame(records),pd.DataFrame(prep_rows)
        frame_data.to_csv(saved,index=False)
        frame_meta.to_csv(saved_diag,index=False)
        flag.write_text(f"{digest(saved)} {digest(saved_diag)}")
        frames.append(frame_data)
        meta.append(frame_meta)
        print(f"{scope} {condition} L{layer} {lang} complete",flush=True)
    return pd.concat(frames,ignore_index=True),pd.concat(meta,ignore_index=True)
