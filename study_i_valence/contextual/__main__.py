"""Run VAL-4, VAL-5 and the English positivity benchmark."""

import argparse
import gc
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import sleep

from study_i_common.io import digest, export, write_json
from study_i_common.configs import BENCHMARK_SHA, exact_local_file
from study_i_common.runs import Run, add_options, upstream
from study_i_valence.snapshot import SNAPSHOT_FILES
from study_i_pos.alignment import LANGUAGES, PILOT

from . import analysis, data, models

ROOT = Path(__file__).resolve().parents[2]
PHASE1 = ROOT / "annotations/study_i"
VALENCE = PHASE1 / "valence"
PUBLIC = VALENCE / "contextual"
LOCAL = VALENCE / ".local/contextual"
BENCHMARK = ROOT / "additional_analyses/residualize_info/features/features_semantics.csv"
CHALLENGE = {
    "en": ("She is happy.", "She is not happy.", "He hates the party.", "He does not hate the party.",
           "Wonderful, another hour stuck in traffic.", "She was glad to leave, but sad to say goodbye.",
           "The bad news turned out to be a mistake, and everyone celebrated.",
           "She walked along the path and counted the plants."),
    "ro": ("Ea este fericită.", "Ea nu este fericită."),
    "fr": ("Elle est heureuse.", "Elle n’est pas heureuse."),
    "es": ("Ella está contenta.", "Ella no está contenta."),
}


def retry_cache(path: Path, config: dict, tasks: list, backend, batch: int, force: bool) -> list:
    """Recover completed work if Windows briefly locks an atomic cache replacement."""
    for attempt in range(6):
        try:
            return models.cached(path,config,tasks,backend,batch,force)
        except PermissionError:
            if attempt == 5:
                raise
            sleep(0.25 * (attempt + 1))
    raise AssertionError("Cache retry loop did not finish")


def reviews(sentences: list[data.Sentence], translations: list[dict], out: Path, seed: int) -> None:
    """Export blinded reproducible samples and a distinct naturally occurring challenge set."""
    rng = random.Random(seed)
    chosen = []
    for language in LANGUAGES:
        group = [i for i,s in enumerate(sentences) if s.language == language]
        sampled = rng.sample(group, min(25,len(group)))
        chosen.extend(("random", i) for i in sampled)
        challenge = sorted(group, key=lambda i: (not sentences[i].potential_truncation, not sentences[i].dialogue_marker, i))
        chosen.extend(("challenge", i) for i in challenge[:3] if i not in sampled)
    rng.shuffle(chosen)
    reviewer, translate, key = [], [], []
    for n, (kind, i) in enumerate(chosen,1):
        s = sentences[i]
        item = f"C{n:04d}"
        reviewer.append({"item_id":item,"set":kind,"language":s.language,"original_sentence":s.text,
                         **dict.fromkeys(("bipolar_valence","mixed_or_ambiguous","insufficient_context","incomplete_sentence",
                                          "evoked_positive_affect","reviewer_id","notes"),"")})
        key.append({"item_id":item,"language":s.language,"sentence_id":s.sentence_id})
        if translations[i]["status"] == "ok":
            translate.append({"item_id":item,"language":s.language,"original":s.text,"english":translations[i]["translation"],
                              **dict.fromkeys(("semantic_adequacy","emotional_meaning_preserved","reviewer_id","notes"),"")})
    export(out/"review/blinded_sentiment.csv", reviewer)
    export(out/"review/blinded_translation.csv", translate)
    export(out/"review/private_id_key.csv", key)


def lexical_stats(detail: Path = VALENCE / ".local/full/lexical_valence.csv",
                  audit: Path = VALENCE / "validation/validation_manifest.json") -> tuple[dict, str | None]:
    """Use only the detailed lexical export verified by the VAL-3 manifest."""
    if not detail.is_file() or not audit.is_file():
        return {}, "Verified local VAL-2 export unavailable"
    sha = digest(detail)
    if sha != json.loads(audit.read_text(encoding="utf-8"))["phase2_integrity"]["word_sha256"]:
        return {}, "VAL-2 export hash differs from VAL-3 verification"
    by = defaultdict(list)
    for row in data.read_csv(detail):
        if row["content_word"] == "True":
            by[row["language"],int(row["sentence_id"])].append(row)
    output = {}
    for key, rows in by.items():
        vals = [float(r["fallback_normalized_valence"]) for r in rows if r["fallback_normalized_valence"]]
        output[key] = {"lexical_mean": mean(vals) if vals else None, "eligible":len(rows),"scored":len(vals),
                       "coverage":len(vals)/len(rows),"missing":sum(r["fallback_status"] == "unmatched" for r in rows),
                       "ambiguous":sum(r["fallback_status"] == "ambiguous_collision" for r in rows)}
    return output, sha


def run(args: argparse.Namespace, public: Path | None = None, private: Path | None = None) -> int:
    """Execute selected languages while preserving pilot, full and private snapshots."""
    import torch
    torch.set_num_threads(args.threads)
    os.environ.setdefault("HF_HOME",str(LOCAL/"models/hf"))
    phase1 = upstream("pos", PHASE1, *SNAPSHOT_FILES, "run_manifest.json", private=True)
    lexical = upstream("lexical", VALENCE/"full", "valence_run_manifest.json")
    all_sentences, provenance = data.inventory(phase1, lexical/"valence_run_manifest.json")
    languages = PILOT if args.run == "pilot" else LANGUAGES
    sentences = [s for s in all_sentences if s.language in languages]
    benchmark_path = exact_local_file(BENCHMARK, BENCHMARK_SHA, PHASE1/".cache/exact")
    benchmark = data.benchmark(benchmark_path) if args.run == "full" else []
    challenge = [(lang, text) for lang in (*languages,"en") for text in CHALLENGE.get(lang, ())]
    tasks = [(s.language, s.text) for s in sentences] + challenge
    private = private or LOCAL/args.run
    public = public or PUBLIC/args.run
    runtime = {p:version(p) for p in ("torch","transformers","huggingface_hub","sentencepiece","tokenizers","numpy","scipy")}
    configs, errors = {}, {}

    def open_model(name, cls):
        path = LOCAL/"models"/name
        meta = models.artifacts(name,path,args.offline)
        instance = cls(path,args.device)
        configs[name] = meta | {"device":args.device,"runtime":runtime,"implementation_sha256":digest(Path(models.__file__)),
                                "input_limit":instance.limit if name == "cardiff" else 512}
        configs[name].update({"labels": instance.labels, "preprocessing":models.PREPROCESS} if name == "cardiff"
                             else {"generation":models.GENERATION,"forced_eos_token_id":None,
                                   "language_ids":instance.codes,"language_map":models.SOURCE,"target":models.TARGET})
        return instance

    def failure(error):
        return {"status":"execution_failed","error":f"{type(error).__name__}: {error}"}

    translation_results = {}
    try:
        translator = open_model("nllb",models.Nllb)
        for lang in languages:
            source = list(dict.fromkeys(t for t in tasks if t[0] == lang))
            result = retry_cache(private/"cache"/f"nllb-{lang}.json",configs["nllb"],source,translator,args.batch,args.force)
            translation_results.update(zip(source,result,strict=True))
            print(f"NLLB {lang}: {Counter(r['status'] for r in result)}",flush=True)
    except Exception as error:
        errors["nllb"] = failure(error)["error"]
        print(errors["nllb"],file=sys.stderr,flush=True)
    finally:
        translator = None
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()
    translations = [dict(translation_results.get(t,{"status":"not_applicable" if t[0]=="en" else "execution_failed",
                                                   "error":errors.get("nllb")})) for t in tasks]
    inverse = defaultdict(set)
    for (lang, text), tr in zip(tasks,translations,strict=True):
        if tr["status"] == "ok":
            inverse[lang,tr["translation"]].add(text)
    for (lang,_),tr in zip(tasks,translations,strict=True):
        if tr["status"] == "ok" and len(inverse[lang,tr["translation"]]) > 1:
            tr["flags"] = "|".join(filter(None,(tr.get("flags"),"shared_translation_for_distinct_inputs")))
    english = [("en",r["translation"]) for r in translations if r["status"] == "ok"]
    texts = list(dict.fromkeys(tasks + english + [("en",r["text"]) for r in benchmark]))
    scores = {}
    try:
        classifier = open_model("cardiff",models.Cardiff)
        results = retry_cache(LOCAL/"cache/cardiff.json",configs["cardiff"],texts,classifier,args.batch,args.force)
        scores.update(zip(texts,results,strict=True))
    except Exception as error:
        errors["cardiff"] = failure(error)["error"]
        print(errors["cardiff"],file=sys.stderr,flush=True)
    missing = {"status":"execution_failed","error":errors.get("cardiff")}
    direct = [scores.get(t,missing) for t in tasks]
    translated = [scores.get(("en",r["translation"]),missing) if r["status"] == "ok"
                  else {"status":"translation_unavailable"} for r in translations]
    n = len(sentences)
    export(private/"sentences.csv",[asdict(s)|{"source_row_ids":json.dumps(s.source_row_ids)} for s in sentences])
    export(private/"contextual_valence.csv",[
        {"language":s.language,"sentence_id":s.sentence_id,"start":s.start,"end":s.end,"text":s.text,
         "translation":tr.get("translation"),"translation_status":tr["status"],"translation_flags":tr.get("flags"),
         "source_code":models.SOURCE[s.language],"target_code":models.TARGET,
         "translation_revision":models.MODELS["nllb"][1],"translation_input_tokens":tr.get("input_tokens"),
         "translation_output_tokens":tr.get("output_tokens"),"sentiment_revision":models.MODELS["cardiff"][1],
         "method":m} | value for s,a,b,tr in zip(sentences,direct[:n],translated[:n],translations[:n],strict=True)
        for m,value in (("VAL-4",a),("VAL-5",b))
    ])
    export(private/"constructed_challenges.csv",[
        {"language":lang,"text":text,"translation":tr.get("translation"),"translation_status":tr["status"],"method":m}|v
        for (lang,text),a,b,tr in zip(challenge,direct[n:],translated[n:],translations[n:],strict=True)
        for m,v in (("VAL-4",a),("VAL-5",b))
    ])
    summaries, comparisons, lexical_comparisons, bench_metrics, audit_examples = [], [], [], [], []
    validation = upstream("validation", VALENCE/"validation", optional=True)
    if (validation/"validation_manifest.json").is_file():
        validation = upstream("validation", VALENCE/"validation", "validation_manifest.json")
        lexical_detail = upstream("lexical", VALENCE/".local/full", "lexical_valence.csv", private=True)
        lex, lexical_provenance = lexical_stats(lexical_detail/"lexical_valence.csv", validation/"validation_manifest.json")
    else:
        lex, lexical_provenance = {}, "Verified local VAL-2 export unavailable"
    rng = random.Random(args.seed)
    for lang in languages:
        ids = [i for i,s in enumerate(sentences) if s.language == lang]
        aa, bb = ([values[i] for i in ids] for values in (direct,translated))
        comparisons.append({"language":lang}|analysis.agreement(aa,bb,args.seed))
        for method,group in (("VAL-4",aa),("VAL-5",bb)):
            good = [r["sentiment_proxy"] for r in group if r["status"] == "ok"]
            status = "execution_failure" if not good else "successful_execution" if len(good)/len(ids)>=.9 else "insufficient_output_coverage"
            summaries.append({"language":lang,"method":method,"sentences":len(ids),"valid":len(good),
                              "coverage":len(good)/len(ids),"execution_status":status,"human_validation":"pending",
                              "multilingual_interpretation":"unvalidated","fine_tuned_language":lang in {"fr","es"} if method=="VAL-4" else True,
                              "nonterminal_segments":sum(not sentences[i].terminal_punctuation for i in ids),
                              "potentially_truncated_final":sum(sentences[i].potential_truncation for i in ids),
                              "translation_flags":sum(bool(translations[i].get("flags")) for i in ids) if method=="VAL-5" else None,
                              **{f"status_{k}":v for k,v in Counter(r["status"] for r in group).items()}} | analysis.distribution(good,"proxy"))
            if lex:
                for strict in (False,True):
                    pair = [(lex[lang,sentences[i].sentence_id]["lexical_mean"],r["sentiment_proxy"])
                            for i,r in zip(ids,group,strict=True) if r["status"]=="ok"
                            and (lang,sentences[i].sentence_id) in lex
                            and lex[lang,sentences[i].sentence_id]["lexical_mean"] is not None
                            and (not strict or (lex[lang,sentences[i].sentence_id]["coverage"]>=.6
                                                and lex[lang,sentences[i].sentence_id]["scored"]>=2))]
                    lexical_comparisons.append({"language":lang,"method":method,"high_coverage_subset":strict,
                                                "lexical_gates_previously_met":lang=="es"} |
                                               analysis.paired([x for x,y in pair],[y for x,y in pair],args.seed,False))
        common = [i for i in ids if direct[i]["status"] == translated[i]["status"] == "ok"]
        worst = sorted(common,key=lambda i:abs(direct[i]["sentiment_proxy"]-translated[i]["sentiment_proxy"]),reverse=True)[:3]
        for kind,sample in (("random",rng.sample(ids,min(4,len(ids)))),("disagreement",worst),
                            ("final",[i for i in ids if sentences[i].final_segment]),
                            ("dialogue",[i for i in ids if sentences[i].dialogue_marker][:3])):
            audit_examples.extend({"sample":kind, **asdict(sentences[i]),"translation":translations[i].get("translation"),
                                   "translation_flags":translations[i].get("flags"),
                                   "direct":direct[i].get("sentiment_proxy"),"via_english":translated[i].get("sentiment_proxy")}
                                  for i in sample)
        cues = {"negation_candidate":r"\b(not|never|no)\b", "threat_candidate":r"\b(kill|execution|head off|behead)\b",
                "name_candidate":r"\bAlice\b", "contrast_candidate":r"\b(but|although|however)\b",
                "description_candidate":r"\b(garden|gate|table|tree)\b"}
        for kind, pattern in cues.items():
            matches = [i for i in ids if re.search(pattern,translations[i].get("translation",""),re.I)]
            for i in rng.sample(matches,min(2,len(matches))):
                audit_examples.append({"sample":kind, **asdict(sentences[i]),"translation":translations[i].get("translation"),
                                       "translation_flags":translations[i].get("flags"),
                                       "direct":direct[i].get("sentiment_proxy"),"via_english":translated[i].get("sentiment_proxy")})
    b_rows = [r|scores.get(("en",r["text"]),missing) for r in benchmark]
    eligible = [r for r in b_rows if r["status"]=="ok"]
    for field in ("p_positive","sentiment_proxy","p_negative") if benchmark else ():
        x = [r[field] for r in eligible]
        y = [r["human_positivity"] for r in eligible]
        bench_metrics.append({"prediction":field,"benchmark_status":"evaluated" if eligible else "execution_failure",
                              "near_constant":max(x)-min(x)<1e-6 if x else None,"total":len(benchmark)} |
                             analysis.paired(x,y,args.seed,False) | analysis.distribution(x,"prediction") |
                             analysis.distribution(y,"human"))
    export(private/"benchmark_predictions.csv",b_rows)
    export(private/"qualitative_review.csv",audit_examples)
    export(private/"translations.csv",[asdict(s)|r for s,r in zip(sentences,translations[:n],strict=True)])
    if lex:
        export(private/"lexical_sentence_stats.csv",[{"language":s.language,"sentence_id":s.sentence_id} |
               lex.get((s.language,s.sentence_id),{"lexical_mean":None,"eligible":0,"scored":0,"coverage":None,"missing":0,"ambiguous":0})
               for s in sentences])
    reviews(sentences,translations[:n],private,args.seed)
    export(public/"contextual_summary.csv",summaries)
    export(public/"sentence_inventory.csv",[
        {"language":lang,"sentences":len(group),"linked_rows":len({i for s in group for i in s.source_row_ids}),
         "ud_words":sum(s.word_count for s in group),"alignment_review":sum(s.alignment_status!="mapped" for s in group),
         "boundary_review":sum(s.boundary_status!="source_row_boundaries" for s in group),
         "nonterminal_segments":sum(not s.terminal_punctuation for s in group),
         "final_truncation_diagnostic":any(s.potential_truncation for s in group),
         "dialogue_marker_sentences":sum(s.dialogue_marker for s in group)}
        for lang in languages for group in [[s for s in sentences if s.language==lang]]
    ])
    export(public/"method_agreement.csv",comparisons)
    export(public/"benchmark_metrics.csv",bench_metrics)
    export(private/"lexical_contextual_comparison.csv",lexical_comparisons or [{"status":"unavailable","reason":lexical_provenance}])
    export(public/"lexical_contextual_comparison.csv",lexical_comparisons or [{"status":"unavailable","reason":lexical_provenance}])
    write_json(public/"contextual_run_manifest.json",{"run":args.run,"languages":languages,"runtime":runtime,"device":args.device,
        "offline":args.offline,"threads":args.threads,"batch":args.batch,"seed":args.seed,
        "implementation_sha256":{p.name:digest(p) for p in Path(__file__).parent.glob("*.py")},
        "benchmark_sha256":digest(benchmark_path),"benchmark_count":len(benchmark),"lexical_provenance":lexical_provenance,
        "detail_sha256":{p.name:digest(p) for p in sorted(private.glob("*.csv"))},
        "models":configs,"errors":errors,"inventory":provenance,"bipolar_human_criteria":"pending independent ratings"})
    return int(bool(errors))


def main() -> int:
    """Provide explicit execution, caching and device controls."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",choices=("pilot","full"),default="pilot")
    parser.add_argument("--device",choices=("cpu","cuda"),default="cpu")
    parser.add_argument("--offline",action="store_true")
    parser.add_argument("--force",action="store_true")
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--threads",type=int,default=2)
    parser.add_argument("--seed",type=int,default=42)
    add_options(parser)
    args = parser.parse_args()
    if min(args.batch,args.threads)<1:
        parser.error("Batch and thread counts must be positive")
    execution = Run(args, "contextual", args.run)
    with execution.execute():
        status = run(args, execution.reports, execution.private)
        if status:
            raise RuntimeError(f"Contextual inference reported failures; see {execution.reports}")
    return status


if __name__ == "__main__":
    sys.exit(main())
