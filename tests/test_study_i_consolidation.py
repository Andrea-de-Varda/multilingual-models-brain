"""Verify run isolation, immutable inputs and the teammate feature contract."""

import argparse
from contextlib import redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from study_i_brain.features import Feature, example, load_features
from study_i_brain.inputs import source_events
from study_i_brain.solvers import feature_scaling
from study_i_brain.linguistic.encoding import preprocess
from study_i_common.configs import exact_local_file, verify_configs
from study_i_common.io import digest, write_json
from study_i_common.runs import Run, read_json, upstream, verify_history, verify_original
from study_i_valence.positivity_probe.split import freeze


def options(directory: Path, *, inputs: list[str] | None = None, resume: bool = False,
            historical: bool = False) -> argparse.Namespace:
    return argparse.Namespace(run_dir=directory,input_run=inputs or [],resume=resume,historical=historical)


class RunContracts(unittest.TestCase):
    def test_resume_rejects_an_input_changed_at_same_path(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            direct = root / "ratings.csv"
            direct.write_bytes(b"old\n")
            run = root / "replay"
            with self.assertRaisesRegex(ValueError, "interrupted"):
                with Run(options(run), "validation", "full", direct_inputs={"ratings": direct}).execute():
                    raise ValueError("interrupted")
            saved = (run / "run_manifest.json").read_bytes()
            direct.write_bytes(b"new\n")
            with self.assertRaisesRegex(ValueError, "fresh --run-dir"):
                with Run(options(run,resume=True), "validation", "full", direct_inputs={"ratings": direct}).execute():
                    self.fail("Changed input was accepted")
            self.assertEqual((run / "run_manifest.json").read_bytes(), saved)


class ExternalNotebookContracts(unittest.TestCase):
    def test_selects_each_evaluation_independently_and_reports_status(self):
        source = Path(__file__).resolve().parents[1] / "notebooks/study_i_linguistic_annotation_validation.ipynb"
        notebook = json.loads(source.read_bytes())
        cells = notebook["cells"]
        keys = ("POS_EVAL", "VAL8", "VAL9")
        for selected, status in (("POS_EVAL", "Executed but blocked"), ("VAL8", "Successfully evaluated"),
                                 ("VAL9", "Executed but blocked")):
            with self.subTest(section=selected), TemporaryDirectory() as tmp:
                root = Path(tmp)
                reports = root / "reports"
                reports.mkdir()
                write_json(root / "run_manifest.json", {
                    "status": "complete", "experiment": selected.lower(), "scope": "pilot",
                })
                (reports / "metrics.csv").write_bytes(
                    b"status\nscored\n" if selected == "VAL8" else b"status\nunavailable_test\n"
                )
                (reports / "training_overlap.csv").write_bytes(b"status\nscored\n")
                write_json(reports / "resource_inventory.json", {})
                (reports / "translation_coverage.csv").write_bytes(b"language,direction,n_ok\nes,forward,0\n")
                (reports / "inherited_label_agreement.csv").write_bytes(b"subset,n\ncommon,0\n")
                env = {f"STUDY_I_RUN_{key}": str(root) if key == selected else "" for key in keys}
                env["STUDY_I_NOTEBOOK_HISTORICAL"] = ""
                namespace = {
                    "pd": pd, "display": lambda _: None,
                    "table": lambda path, name: pd.read_csv(path / f"{name}.csv"),
                    "manifest": lambda path, name: read_json(path / f"{name}.json"),
                }
                with patch.dict(os.environ, env), redirect_stdout(io.StringIO()) as output:
                    for index in (1, 4, 6, 8, 10, 12):
                        exec(compile("".join(cells[index]["source"]), str(source), "exec"), namespace)
                self.assertIn(status, output.getvalue())
                self.assertEqual(output.getvalue().count("Not executed"), 2)

    def test_completed_run_is_immutable_and_seals_relative_paths(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"run"
            execution = Run(options(path),"pos","pilot")
            with execution.execute():
                (execution.reports/"summary.csv").write_bytes(b"x\n")
            manifest = read_json(path/"run_manifest.json")
            self.assertEqual(manifest["status"],"complete")
            self.assertEqual(manifest["outputs"],{"reports/summary.csv":digest(execution.reports/"summary.csv")})
            saved = (path/"run_manifest.json").read_bytes()
            with self.assertRaisesRegex(ValueError,"Completed run"):
                with execution.execute():
                    self.fail("Completed run entered")
            self.assertEqual(saved,(path/"run_manifest.json").read_bytes())

    def test_resume_requires_same_identity_and_records_failure(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"run"
            with self.assertRaisesRegex(ValueError,"interrupted"):
                with Run(options(path),"pos","pilot").execute():
                    raise ValueError("interrupted")
            self.assertEqual(read_json(path/"run_manifest.json")["status"],"failed")
            for scope,resume in (("full",True),("pilot",False)):
                with self.assertRaisesRegex(ValueError,"matching incomplete run"):
                    with Run(options(path,resume=resume),"pos",scope).execute():
                        self.fail("Incompatible run entered")
            with Run(options(path,resume=True),"pos","pilot").execute():
                pass
            self.assertEqual(read_json(path/"run_manifest.json")["status"],"complete")

    def test_new_reader_checks_own_files_and_scope(self):
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            source = Run(options(base/"upstream"),"pos","full")
            with source.execute():
                (source.private/"rows.csv").write_bytes(b"fresh\n")
                (source.reports/"extra.csv").write_bytes(b"diagnostic\n")
            (source.reports/"extra.csv").unlink()
            settings = options(base/"consumer",inputs=[f"pos={source.root}"])
            with Run(settings,"lexical","pilot").execute():
                checked = upstream("pos",base/"legacy","rows.csv",private=True)
                self.assertEqual((checked/"rows.csv").read_bytes(),b"fresh\n")
                with self.assertRaisesRegex(ValueError,"expected scope pilot"):
                    upstream("pos",base/"legacy","rows.csv",private=True,scope="pilot")
                with self.assertRaisesRegex(ValueError,"no selected input"):
                    upstream("contextual",base/"legacy","sentences.csv")
                with self.assertRaisesRegex(ValueError,"escapes"):
                    upstream("pos",base/"legacy","../../escape",private=True)
                (checked/"rows.csv").write_bytes(b"tampered\n")
                with self.assertRaisesRegex(ValueError,"absent or changed artifact"):
                    upstream("pos",base/"legacy","rows.csv",private=True)

    def test_historical_reader_rejects_modified_original(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            history = root/"preserved"
            history.mkdir()
            item = root/"artifact.csv"
            item.write_bytes(b"historical\n")
            write_json(history/"archived_files.json",[])
            write_json(history/"in_place_files.json",[{"path":"artifact.csv","sha256":digest(item)}])
            write_json(history/"snapshot.json",{f"{k}_sha256":digest(history/f"{k}.json")
                                               for k in ("archived_files","in_place_files")})
            with patch("study_i_common.runs.ROOT",root), patch("study_i_common.runs.HISTORICAL",history):
                verify_history()
                verify_original(item)
                item.write_bytes(b"new\n")
                with self.assertRaisesRegex(ValueError,"missing or modified"):
                    verify_original(item)

    def test_exact_input_definitions_and_verified_newline_materialization(self):
        self.assertEqual(len(verify_configs()),6)
        with TemporaryDirectory() as tmp:
            base = Path(tmp)
            file = base/"sample.csv"
            file.write_bytes(b"x\ny\n")
            wanted = hashlib.sha256(b"x\r\ny\r\n").hexdigest()
            output = exact_local_file(file,wanted,base/"cache")
            self.assertEqual(output.read_bytes(),b"x\r\ny\r\n")
            self.assertEqual(file.read_bytes(),b"x\ny\n")
            with self.assertRaisesRegex(ValueError,"neither original bytes nor CRLF"):
                exact_local_file(file,"0"*64,base/"cache")
            with self.assertRaisesRegex(FileNotFoundError,"Missing immutable"):
                freeze(base,["one"],wanted,allow_creation=False)


class FeatureContracts(unittest.TestCase):
    def setUp(self):
        self.table = pd.DataFrame(dict(language=["ro"]*130, tr_index=np.arange(130),
                                       marker=[0.,np.nan,*([1.]*128)], present=[0.,1.,*([1.]*128)]))
        stub = dict(aggregation="word end",missingness="blank when missing",provenance="fixture",
                    availability="end of event",boundary="within assigned TR")
        self.features = (Feature("marker","marker count","events/TR",controls=("present",),**stub),
                         Feature("present","availability","indicator",**stub))

    def test_complete_ordered_grid_preserves_zero_and_missing(self):
        verified = load_features(self.table.sample(frac=1,random_state=42),("ro",),self.features)
        self.assertEqual(verified.values.shape,(1,130,2))
        self.assertEqual(verified.values[0,0,0],0)
        self.assertTrue(np.isnan(verified.values[0,1,0]))
        for invalid in (self.table.iloc[:-1],pd.concat([self.table,self.table.iloc[:1]]),
                        self.table.assign(tr_index=130),self.table.assign(language="xx"),
                        self.table.assign(marker="bad"),self.table.assign(marker=np.inf)):
            with self.assertRaises(ValueError):
                load_features(invalid,("ro",),self.features)

    def test_source_only_boundary_retains_original_rows(self):
        source = pd.DataFrame({"end":[2.,2.01,26.,260.,261.]},index=[10,20,30,40,50])
        events = source_events(source)
        self.assertEqual(events.source_row_id.tolist(),[10,20,30,40])
        self.assertEqual(events.tr_index.tolist(),[0,1,12,129])

    def test_example_and_separate_inactive_policies(self):
        result = example()
        self.assertEqual(result.shape[0],2)
        self.assertTrue(result.mae_raw.lt(.4).all())
        train = np.array([[0.,2.,np.nan],[1.,2.,np.nan]])
        evaluation = np.array([[0.,9.,100.]])
        with self.assertRaisesRegex(ValueError,"all-missing"):
            feature_scaling(train,evaluation)
        _, scaled, inactive = preprocess(train,evaluation)
        np.testing.assert_array_equal(inactive,[False,True,True])
        np.testing.assert_array_equal(scaled[0,1:],0)


@unittest.skipUnless(os.getenv("STUDY_I_LINGUISTIC_INTEGRATION")=="1","requires original trusted Study I data")
class HistoricalAlignment(unittest.TestCase):
    def test_source_only_matches_frozen_alignment(self):
        from study_i_brain.inputs import load
        reference = load()
        source_only = load(source_only=True)
        for language in reference.responses:
            for layer in (4,6):
                np.testing.assert_array_equal(reference.original[language][layer],source_only.original[language][layer])
                np.testing.assert_array_equal(reference.missing[language][layer],source_only.missing[language][layer])
