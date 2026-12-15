"""Synthetic unit fixtures and opt-in real checkpoint smoke tests."""

import hashlib
import tempfile
import unittest
import os
from pathlib import Path
from unittest.mock import patch

from study_i_valence.contextual import analysis, data, models
from study_i_valence.contextual.__main__ import LOCAL, PHASE1, VALENCE, reviews


class ContextTests(unittest.TestCase):
    def test_exact_unicode_and_fragment(self):
        source = "Été! Și"
        rows = [
            {"in_scanned_window":"True","source_row_id":str(i),"raw_text":t,"char_start":str(a),
             "char_end":str(b),"start":str(i),"end":str(i+1)}
            for i,(t,a,b) in enumerate([("Été!",0,4),("Și",5,7)])
        ]
        words = [
            {"sentence_id":str(i),"word_id":str(i),"surface":"deliberately different","char_start":str(a),
             "char_end":str(b),"mapping_status":"mapped"}
            for i,(a,b) in enumerate([(0,4),(5,7)])
        ]
        sentences = data.recover("fr",words,rows,{"0":["0"],"1":["1"]},hashlib.sha256(source.encode()).hexdigest())
        self.assertEqual([(s.text,s.sentence_id,s.start,s.end) for s in sentences],[("Été!",0,0,1),("Și",1,1,2)])
        self.assertTrue(sentences[-1].potential_truncation)
        self.assertFalse(sentences[0].potential_truncation)
        with self.assertRaisesRegex(ValueError,"hash mismatch"):
            data.recover("fr",words,rows,{"0":["0"],"1":["1"]},"wrong")
        with tempfile.TemporaryDirectory() as tmp:
            reviews(sentences,[{"status":"execution_failed"},{"status":"ok","translation":"And"}],Path(tmp),42)
            reviewer = data.read_csv(Path(tmp)/"review/blinded_sentiment.csv")
            self.assertEqual(len(reviewer),2)
            self.assertNotIn("sentence_id", reviewer[0])
            self.assertNotIn("sentiment_proxy", reviewer[0])

    def test_probability_label_and_neutral(self):
        labels = models.label_order({0:"neutral",1:"positive",2:"negative"})
        result = models.sentiment([.8,.1,.1],labels)
        self.assertEqual(result["sentiment_proxy"],0)
        self.assertEqual(result["predicted_class"],"neutral")
        self.assertNotIn("sentiment_proxy",{"status":"overlength"})
        with self.assertRaises(ValueError):
            models.sentiment([.5,.4,.4],labels)
        self.assertEqual(models.preprocess(" @abc  https://a É ")," @user  http É ")

    def test_cache_and_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"cache.json"
            args = [("ro","Și."),("ro","Și.")]
            one = models.cached(path,{"revision":"a"},args,lambda rows:[{"status":"ok"}]*len(rows),8,False)
            self.assertEqual(len(one),2)
            with patch("study_i_valence.contextual.models.digest", side_effect=AssertionError):
                with self.assertRaises(FileNotFoundError):
                    models.artifacts("cardiff",Path(tmp),True)
            self.assertEqual(models.cached(path,{"revision":"a"},args,lambda _:[],8,False),one)
            self.assertNotEqual(models.cache_key({"revision":"a"},*args[0]),models.cache_key({"revision":"b"},*args[0]))

    def test_paired_denominator_and_reproducibility(self):
        p = models.sentiment([.1,.2,.7],models.LABELS)
        q = models.sentiment([.8,.1,.1],models.LABELS)
        result = analysis.agreement([p, p],[q,{"status":"translation_unavailable"}],42)
        self.assertEqual((result["pairs"],result["translated_valid"],result["margin_sign_reversals"]),(1,1,1))
        self.assertEqual(analysis.paired(list(range(12)),list(range(12)),42,False),
                         analysis.paired(list(range(12)),list(range(12)),42,False))
        self.assertIn("unchanged",models.translation_flags("Été","Été",False))
        self.assertEqual(set(models.SOURCE),set("af nl fa fr lt mr no ro es ta tr vi".split()))

    @unittest.skipUnless(os.environ.get("STUDY_I_CONTEXTUAL_INTEGRATION") == "1",
                         "requires the original POS and lexical manifests")
    def test_frozen_inventory(self):
        rows, audit = data.inventory(PHASE1,VALENCE/"full/valence_run_manifest.json")
        self.assertEqual((len(rows),audit["eligible_rows"],audit["ud_words"],audit["rows_with_multiple_sentences"]),
                         (608,7107,8361,0))

    @unittest.skipUnless(os.environ.get("STUDY_I_CONTEXTUAL_INTEGRATION") == "1","requires downloaded checkpoints")
    def test_real_models_and_overlength(self):
        path = LOCAL/"models/nllb"
        models.artifacts("nllb",path,True)
        translator = models.Nllb(path,"cpu")
        result = translator([("fr","Elle est heureuse."),("fr","bonjour "*600)])
        self.assertEqual([r["status"] for r in result],["ok","overlength"])
        del translator
        path = LOCAL/"models/cardiff"
        models.artifacts("cardiff",path,True)
        classifier = models.Cardiff(path,"cpu")
        result = classifier([("en",result[0]["translation"]),("en","word "*600)])
        self.assertEqual([r["status"] for r in result],["ok","overlength"])
