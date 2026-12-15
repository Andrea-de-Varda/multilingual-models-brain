"""Focused BRAIN-02 checks with synthetic data and one opt-in replay."""

import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from study_i_brain.linguistic.__main__ import populations
from study_i_brain.linguistic.associations import holm, participant_errors, temporal_fit
from study_i_brain.linguistic.encoding import ALPHAS, feature_plan, fold_fit, preprocess, ridge_predictions, run_group
from study_i_brain.linguistic.inputs import METHOD, SPEC, SPEC_SHA, aligned_oof, checked, contextual, load, manifest
from study_i_brain.linguistic.results import paired_values, replay, validate_pair, validate_predictions


def paired_fixture(n: int = 130) -> tuple[pd.DataFrame, dict]:
    records = []
    responses = SimpleNamespace(participant_ids=(4,9),values=(np.arange(n,dtype=float),2*np.arange(n,dtype=float)))
    for cond in ("ACROSS","WITHIN"):
        for pid,y in zip(responses.participant_ids,responses.values,strict=True):
            records.extend(dict(condition=cond,layer=4,language="af",participant_id=pid,tr_index=i,
                                outer_fold=i//13,scoring_target_raw=v,original_observed_response=v,
                                predicted_raw=1. if cond=="ACROSS" else 2.,observed_standardized=v,
                                predicted_standardized=0.,fit_id=f"{i//13}_{cond}",experiment="BRAIN-01B",
                                shift=0,status="ok") for i,v in enumerate(y))
    return pd.DataFrame(records),{"af":responses}


class LinguisticChecks(unittest.TestCase):
    def test_hash_rejects_modified_artifact(self):
        with TemporaryDirectory() as folder:
            p = Path(folder)/"frozen.csv"
            original = b"frozen"
            p.write_bytes(original)
            sha = hashlib.sha256(original).hexdigest()
            self.assertEqual(checked(p,sha),p)
            p.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"checksum"):
                checked(p,sha)
        checked(SPEC,SPEC_SHA)

    def test_strict_join_and_cardinality(self):
        frame,responses = paired_fixture()
        frame = pd.concat([frame,frame.assign(layer=6)],ignore_index=True)
        with TemporaryDirectory() as folder:
            p = Path(folder)/"oof.csv"
            frame.to_csv(p,index=False)
            self.assertEqual(len(aligned_oof(p,responses)),1040)
            pd.concat([frame.iloc[:-1],frame.iloc[:1]]).to_csv(p,index=False)
            with self.assertRaisesRegex(ValueError,"participant/TR"):
                aligned_oof(p,responses)

    def test_error_matching_and_participant_aggregation(self):
        frame,responses = paired_fixture(4)
        p,g = participant_errors(frame,responses)
        self.assertTrue(p.groupby("participant_id").participant_sd.nunique().eq(1).all())
        self.assertAlmostEqual(g.loc["ACROSS",4,"af",2].absolute_norm,
                               (1/np.std([0,1,2,3])+3/np.std([0,2,4,6]))/2)
        self.assertEqual(g.loc["WITHIN",4,"af",2].absolute_raw,1)
        frame.loc[0,"scoring_target_raw"] = 300
        with self.assertRaises(AssertionError):
            participant_errors(frame,responses)

    def test_restricted_preserves_withheld_missing_no_event_and_true_zero(self):
        c = pd.DataFrame(dict(language=["af"]*4,tr_index=[0,0,1,2],sentence_id=[0,1,2,3],
                              representation=["sentence_end"]*4,crosses_source_blocks=[False,True,False,False],
                              source_outside_assigned_block=[False,False,False,True],over_30_s=[False]*4))
        score = c[["language","sentence_id"]].assign(**{k:[0.,1.,np.nan,.5] for k in METHOD})
        a = contextual(c,score,"sentence_end",True).loc["af"].filter(like="_val4_")
        a.columns = [k.rsplit("_val4_",1)[1] for k in a]
        self.assertEqual(len(a),130)
        self.assertEqual(a.loc[0,["events","withheld","valid","mean"]].tolist(),[1,1,1,0])
        self.assertEqual(a.loc[1,["events","unavailable","missing"]].tolist(),[1,1,True])
        self.assertEqual(a.loc[2,["withheld","no_event","missing"]].tolist(),[1,False,True])
        self.assertTrue(a.loc[3,"no_event"])

    def test_preprocess_activates_from_training_only(self):
        train = np.array([[0.,2.,np.nan],[2.,2.,np.nan],[np.nan,2.,np.nan]])
        x,z,inert = preprocess(train,np.array([[100.,999.,1.],[np.nan,np.nan,np.nan]]))
        np.testing.assert_array_equal(inert,[False,True,True])
        np.testing.assert_allclose(x[:,0],np.array([-1,1,0])*np.sqrt(1.5))
        np.testing.assert_allclose(z[:,0],[99*np.sqrt(1.5),0])
        np.testing.assert_array_equal(z[:,1:],0)

    def test_nested_target_scales_exclude_validation_and_all_test_values(self):
        groups = np.repeat(np.arange(9),2)
        rng = np.random.default_rng(42)
        x = rng.normal(size=(18,3))
        y = np.arange(18,dtype=float)[:,None]
        frame = SimpleNamespace(groups=groups,x_train=x,x_test=np.full((2,3),200.),y_train=y)
        tr = rng.normal(size=(18,1))
        centers = []
        from study_i_brain.linguistic import encoding
        original = encoding.target_scale
        def capture(a):
            result = original(a)
            centers.append((a.copy(),result[1].item()))
            return result
        with patch.object(encoding,"target_scale",side_effect=capture):
            fold_fit(frame,tr,np.array([[500.],[np.nan]]),["a"],{("R",""):(True,(0,))},"cpu")
        self.assertEqual(sorted(len(x) for x,_ in centers),[14]*4+[16,18])
        self.assertTrue(all(c==a.mean() for a,c in centers))
        self.assertTrue(any(c!=centers[-1][1] for _,c in centers[:-1]))

    def test_shared_solver_equals_joint_ridge_for_primal_and_dual(self):
        r = np.random.default_rng(42)
        for n,d in ((13,5),(5,13)):
            x,t,z,w,y = [r.normal(size=shape) for shape in [(n,d),(4,d),(n,3),(4,3),(n,2)]]
            plan = {"joint":(True,(0,2)), "nuisance":(False,(0,2)), "embedding":(True,())}
            values = ridge_predictions(x,t,y,z,w,plan,"cpu")
            for name,(emb,ix) in plan.items():
                a = np.column_stack((x if emb else x[:,:0],z[:,ix]))
                b = np.column_stack((t if emb else t[:,:0],w[:,ix]))
                for j,alpha in enumerate(ALPHAS):
                    target = Ridge(alpha=alpha,fit_intercept=False).fit(a,y).predict(b)
                    np.testing.assert_allclose(values[name][j],target,atol=1e-8,rtol=0)

    def test_families_and_reduced_population(self):
        spec = manifest(SPEC)
        plan = feature_plan(spec,True)
        for (k,v),(emb,cols) in plan.items():
            if k.endswith(("LEXICAL","CONTEXTUAL","POSITIVITY")):
                self.assertEqual(plan[k+"_AVAIL",v],(emb,cols[:-1]))
        cols = plan["EMB+NUISANCE+POS",""][1]
        self.assertIn("AUX_proportion",cols)
        self.assertIn("VERB_proportion",cols)
        self.assertNotIn("NOUN_proportion",cols)
        self.assertNotIn("PUNCT_proportion",cols)
        self.assertEqual(populations(spec,("af","es","ta","mr"))[-1],("quality",("af","es"),4))

    def test_prediction_validation_and_paired_evaluation(self):
        rows,_ = paired_fixture()
        a = rows[rows.condition.eq("ACROSS")].rename(columns={"scoring_target_raw":"observed",
                  "observed_standardized":"observed_std","predicted_raw":"predicted"}).assign(configuration="A",variant="")
        b = a.assign(configuration="B")
        validate_predictions(pd.concat([a,b]),("af",))
        with self.assertRaises(ValueError):
            validate_pair(a,b.iloc[:-1])
        with self.assertRaises(AssertionError):
            validate_pair(a,b.assign(observed_std=500))
        with self.assertRaises(ValueError):
            validate_predictions(pd.concat([a,b.iloc[:-1]]),("af",))

    def test_bootstrap_seed_and_holm(self):
        rng = np.random.default_rng(7)
        idx = pd.MultiIndex.from_product([["af","ro","es"],range(130)],names=["language","tr_index"])
        x = rng.normal(size=len(idx))
        t = pd.DataFrame(dict(x=x,z=rng.normal(size=len(x)),y=x+rng.normal(size=len(x))),index=idx)
        a,_ = temporal_fit(t,"x","y",["z"],42,2000)
        b,_ = temporal_fit(t,"x","y",["z"],42,2000)
        self.assertEqual(a,b)
        self.assertEqual(a["languages"],3)
        self.assertEqual(a["n"],390)
        self.assertLess(a["cluster_lo"],a["cluster_hi"])
        self.assertLess(a["block_lo"],a["block_hi"])
        self.assertEqual(paired_values(np.array([1.,0.,-1.]),42,2000),paired_values(np.array([1.,0.,-1.]),42,2000))
        np.testing.assert_allclose(holm(np.array([.04,.01,.03])),[.06,.03,.06])


@unittest.skipUnless(os.getenv("STUDY_I_LINGUISTIC_INTEGRATION")=="1","requires frozen local inputs and encoding cache")
class LinguisticIntegration(unittest.TestCase):
    def test_real_input_and_numerical_replay(self):
        from study_i_brain import inputs as brain
        spec,b,data,oof,*_ = load()
        archived = pd.read_csv(brain.LOCAL/"full/oof_predictions.csv",
                               usecols=["fit_id","participant_id","tr_index","selected_alpha"])
        oof = oof.merge(archived,on=["fit_id","participant_id","tr_index"],validate="one_to_one")
        self.assertEqual((len(data),len(oof)),(1560,12480))
        population = tuple(b.responses)
        with TemporaryDirectory() as scratch, threadpool_limits(limits=3):
            frame,_ = run_group(b,data,spec,population,"WITHIN",4,"full","cpu",cache_root=Path(scratch))
        validate_predictions(frame,population)
        self.assertEqual(replay(frame,oof)["n"],3120)
