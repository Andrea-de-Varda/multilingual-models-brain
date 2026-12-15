"""Reproduce the exact Phase 1 Stanza pipelines on external UD partitions."""

import io
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from study_i_common.io import digest, write_json
from study_i_common.runs import upstream
from study_i_common.io import export
from study_i_valence.positivity_probe.inputs import PHASE1, VALENCE

from .frozen import load_json
from .translation import canonical

UD_RELEASE = "2.15"
REGISTRY_SHA256 = "3efb2833a67c0184fac2ea9986c04f9585bfb89fb943a4ab1a6bcbed641d6be0"
TREEBANKS = {
    "ro": {"Romanian-RRT": "ro_rrt"},
    "fr": {"French-GSD": "fr_gsd", "French-ParisStories": "fr_parisstories",
           "French-Rhapsodie": "fr_rhapsodie", "French-Sequoia": "fr_sequoia"},
    "es": {"Spanish-AnCora": "es_ancora", "Spanish-GSD": "es_gsd"},
    "vi": {"Vietnamese-VTB": "vi_vtb"}, "af": {"Afrikaans-AfriBooms": "af_afribooms"},
    "nl": {"Dutch-Alpino": "nl_alpino"}, "fa": {"Persian-PerDT": "fa_perdt"},
    "lt": {"Lithuanian-ALKSNIS": "lt_alksnis"}, "mr": {"Marathi-UFAL": "mr_ufal"},
    "no": {"Norwegian-Bokmaal": "no_bokmaal"}, "ta": {"Tamil-TTB": "ta_ttb"},
    "tr": {"Turkish-IMST": "tr_imst"},
}
LOCAL = VALENCE / ".local/external_pos"
PUBLIC = PHASE1 / "validation/pos"
MODEL_DIR = PHASE1 / ".cache/models/1.11.0"


@dataclass(frozen=True)
class Sentence:
    """Reconstructed gold surface and original paragraph/document boundaries."""

    text: str
    sentence_id: str
    new_document: bool
    new_paragraph: bool
    surface_fallback: bool


def space_escape(value: str) -> str:
    """Decode UD SpacesBefore/SpacesAfter escapes."""
    escapes = {"s": " ", "t": "\t", "r": "\r", "n": "\n", "v": "\v", "f": "\f", "p": "|", "\\": "\\"}
    return re.sub(r"\\([strnvfp\\])", lambda match: escapes[match[1]], value)


def parse(conllu: str) -> list[Sentence]:
    """Recover raw sentence text from gold comments or surface-token spacing."""
    sentences = []
    for block in re.split(r"\n[ \t]*\n", conllu.strip()):
        lines = block.splitlines()
        comments = [line for line in lines if line.startswith("#")]
        reconstructed = []
        skip_through = 0
        for line in lines:
            if line.startswith("#"):
                continue
            columns = line.split("\t")
            if len(columns) != 10:
                raise ValueError(f"Malformed CoNLL-U columns at {line[:50]}")
            identifier, form, misc = columns[0], columns[1], columns[-1]
            if "." in identifier:
                continue
            if "-" in identifier:
                skip_through = int(identifier.split("-")[1])
            elif int(identifier) <= skip_through:
                continue
            attrs = dict(item.split("=", 1) for item in misc.split("|") if "=" in item)
            before = space_escape(attrs.get("SpacesBefore", ""))
            after = space_escape(attrs["SpacesAfter"]) if "SpacesAfter" in attrs else "" if attrs.get("SpaceAfter") == "No" else " "
            reconstructed.append(before + form + after)
        if not reconstructed:
            continue
        surface = "".join(reconstructed).strip()
        comment_text = next((line.split("=", 1)[1].strip() for line in comments
                             if re.match(r"^#\s+text\s*=", line)), None)
        fallback = comment_text is None or "".join(comment_text.split()) != "".join(surface.split())
        sentences.append(Sentence(surface if fallback else comment_text, next(
            (line.split("=", 1)[1].strip() for line in comments if line.startswith("# sent_id") and "=" in line),
            str(len(sentences) + 1)), any(line.startswith("# newdoc") for line in comments),
            any(line.startswith("# newpar") for line in comments), fallback))
    return sentences


def documents(sentences: list[Sentence], char_limit: int = 12000) -> list[str]:
    """Join raw text across gold sentence breaks, retaining document/paragraph separators."""
    raw_docs, parts = [], []
    for sentence in sentences:
        if parts and sentence.new_document:
            raw_docs.append("".join(parts))
            parts = []
        separator = ("\n\n" if sentence.new_paragraph else " ") if parts else ""
        parts.extend((separator, sentence.text))
    if parts:
        raw_docs.append("".join(parts))
    output = []
    for text in raw_docs:
        # Bound exceptionally long raw streams at whitespace, independently of
        # the reference token/word and sentence annotations.
        while len(text) > char_limit:
            cut = max(text.rfind(" ", 0, char_limit + 1), text.rfind("\n", 0, char_limit + 1))
            if cut <= 0:
                later = re.search(r"\s", text[char_limit:])
                if later is None:
                    break
                cut = char_limit + later.start()
            output.append(text[:cut].rstrip())
            text = text[cut:].lstrip()
        if text:
            output.append(text)
    return output


def serialize(document: Any) -> str:
    """Export Stanza's predicted token/word layers with evaluator-only dummy heads."""
    lines = []
    for sentence in document.sentences:
        for token in sentence.tokens:
            if len(token.words) > 1:
                lines.append("\t".join((f"{token.words[0].id}-{token.words[-1].id}", token.text, *("_",) * 8)))
            for word in token.words:
                lines.append("\t".join((str(word.id), word.text, word.lemma or "_", word.upos or "_",
                                        "_", "_", "0" if word.id == 1 else "1", "root" if word.id == 1 else "dep", "_", "_")))
        lines.append("")
    return "\n".join(lines) + "\n"


def alignment(gold: list, system: list) -> list[tuple[Any, Any]]:
    """Match the CoNLL evaluator's span matching and MWT form LCS tie behavior."""
    pairs = []
    i = j = 0
    while i < len(gold) and j < len(system):
        a, b = gold[i], system[j]
        if a.is_multiword or b.is_multiword:
            end = a.span.end if a.is_multiword else b.span.end
            if a.is_multiword and not b.is_multiword and b.span.start < a.span.start:
                j += 1
            elif not a.is_multiword and a.span.start < b.span.start:
                i += 1
            start_i, start_j = i, j
            while (i < len(gold) and gold[i].span.start < end) or (j < len(system) and system[j].span.start < end):
                if i < len(gold) and (j >= len(system) or gold[i].span.start <= system[j].span.start):
                    if gold[i].is_multiword:
                        end = max(end, gold[i].span.end)
                    i += 1
                else:
                    if system[j].is_multiword:
                        end = max(end, system[j].span.end)
                    j += 1
            x, y = gold[start_i:i], system[start_j:j]
            dp = [[0] * (len(y) + 1) for _ in range(len(x) + 1)]
            for p in reversed(range(len(x))):
                for q in reversed(range(len(y))):
                    same = x[p].columns[1].lower() == y[q].columns[1].lower()
                    dp[p][q] = max(dp[p + 1][q], dp[p][q + 1], dp[p + 1][q + 1] + same)
            p = q = 0
            while p < len(x) and q < len(y):
                if x[p].columns[1].lower() == y[q].columns[1].lower():
                    pairs.append((x[p], y[q]))
                    p += 1
                    q += 1
                elif dp[p][q] == dp[p + 1][q]:
                    p += 1
                else:
                    q += 1
        elif (a.span.start, a.span.end) == (b.span.start, b.span.end):
            pairs.append((a, b))
            i += 1
            j += 1
        elif a.span.start <= b.span.start:
            i += 1
        else:
            j += 1
    return pairs


def evaluate(gold_text: str, predicted: str) -> tuple[dict, list[dict], list[dict]]:
    """Check primary scores with Stanza's CoNLL-2018 evaluator and unpack categories."""
    from stanza.utils.conll18_ud_eval import evaluate as official, load_conllu

    opts = {"multiple_roots_okay": True, "no_empty_nodes": True}
    # Strip the enhanced graph and its empty nodes, which are outside the
    # basic token/word metrics and are permitted in official UD source files.
    basic = []
    for line in gold_text.splitlines():
        if not line or line.startswith("#"):
            basic.append(line)
            continue
        columns = line.split("\t")
        if "." not in columns[0]:
            columns[8] = "_"
            basic.append("\t".join(columns))
    gold = load_conllu(io.StringIO("\n".join(basic).rstrip() + "\n\n"), "gold", opts)
    system = load_conllu(io.StringIO(predicted.rstrip() + "\n\n"), "predicted", opts)
    metrics = official(gold, system)
    pairs = alignment(gold.words, system.words)
    ng, np = Counter(w.columns[3] for w in gold.words), Counter(w.columns[3] for w in system.words)
    correct = Counter(a.columns[3] for a, b in pairs if a.columns[3] == b.columns[3])
    if metrics["Words"].correct != len(pairs) or metrics["UPOS"].correct != sum(correct.values()):
        raise ValueError("Category alignment disagrees with official CoNLL scores")
    categories = [{"upos": tag, "gold": ng[tag], "predicted": np[tag], "correct": correct[tag],
                   "precision": correct[tag] / np[tag] if np[tag] else 0,
                   "recall": correct[tag] / ng[tag] if ng[tag] else 0,
                   "f1": 2 * correct[tag] / (ng[tag] + np[tag])} for tag in sorted(ng.keys() | np.keys())]
    summary = {}
    for label, name in (("Tokens", "token"), ("Sentences", "sentence"), ("Words", "word"), ("UPOS", "upos")):
        score = metrics[label]
        summary |= {f"{name}_{field}": getattr(score, field) for field in ("gold_total", "system_total", "precision", "recall", "f1")}
    lemma = [(a, b) for a, b in pairs if a.columns[2] != "_"]
    gold_matches, system_matches = {id(a) for a, _ in pairs}, {id(b) for _, b in pairs}
    summary |= {"upos_aligned_accuracy": metrics["UPOS"].aligned_accuracy, "aligned_words": len(pairs),
                "unaligned_gold": len(gold.words) - len(pairs), "unaligned_predictions": len(system.words) - len(pairs),
                "macro_f1_gold_supported": sum(r["f1"] for r in categories if r["gold"]) / len(ng),
                "lemma_aligned_n": len(lemma), "lemma_aligned_agreement": (
                    sum(a.columns[2] == b.columns[2] for a, b in lemma) / len(lemma) if lemma else None)}
    errors = [{"kind": "upos", "position": a.span.start, "gold_form": a.columns[1], "system_form": b.columns[1],
               "gold_upos": a.columns[3], "system_upos": b.columns[3]} for a, b in pairs if a.columns[3] != b.columns[3]]
    for side, words, matched in (("gold", gold.words, gold_matches), ("system", system.words, system_matches)):
        errors.extend({"kind": f"unaligned_{side}", "position": w.span.start,
                       f"{side}_form": w.columns[1], f"{side}_upos": w.columns[3]} for w in words if id(w) not in matched)
    return summary, categories, sorted(errors, key=lambda row: row["position"])


def pipeline(language: str, phase1: dict, device: str) -> tuple[Any, dict]:
    """Verify all Phase 1 processor files and construct the original raw-text pipeline."""
    import stanza
    import torch

    config = phase1["languages"][language]["model"]
    if stanza.__version__ != phase1["runtime"]["stanza"] or digest(MODEL_DIR / "resources.json") != config["resources_sha256"]:
        raise ValueError("Phase 1 runtime or Stanza resource index differs")
    hashes = {}
    for checkpoint in config["checkpoints"]:
        filename = f'{checkpoint["processor"]}/{checkpoint["package"]}.pt'
        path = MODEL_DIR / config["model_language"] / filename
        if digest(path, "md5") not in (checkpoint["md5"], checkpoint["alternate_md5"]):
            raise ValueError(f"Phase 1 Stanza checkpoint changed: {path}")
        hashes[filename] = digest(path)
    torch.manual_seed(config["seed"])
    torch.set_num_threads(config["threads"])
    return stanza.Pipeline(lang=config["model_language"], dir=str(MODEL_DIR), package=None,
                           processors=config["processors"].copy(), device=device, download_method=None,
                           resources_version=config["resources_version"], tokenize_pretokenized=False,
                           tokenize_no_ssplit=False), hashes


def dataset_info(name: str, folder: Path, short: str) -> dict:
    """Describe the pinned official test partition and local supporting provenance."""
    license_path = folder / "LICENSE.txt"
    readme = next((path for path in (folder / "README.md", folder / "README.txt") if path.exists()),
                  folder / "README.md")
    content = readme.read_text(encoding="utf-8") if readme.exists() else ""
    license_id = re.search(r"(?mi)^License:\s*(.+)", content)
    return {"treebank": name, "release": f"UD {UD_RELEASE}",
            "source": f"https://github.com/UniversalDependencies/UD_{name}/tree/r{UD_RELEASE}",
            "citation": f"https://universaldependencies.org/treebanks/{short}/index.html",
            "license": license_id[1].strip() if license_id else "See upstream treebank LICENSE",
            "resource_sha256": {file.name: digest(file) for file in sorted(folder.glob("*")) if file.is_file()},
            "license_available": license_path.exists()}


def verify_training_release(phase1: dict, registry: dict, language: str) -> None:
    """Verify all 1.11.0 entries against the published 1.10.0 UD 2.15 registry."""
    config = phase1["languages"][language]["model"]
    old_entries = registry[config["model_language"]]
    discrepancies = [entry for entry in config["checkpoints"]
                     if old_entries[entry["processor"]][entry["package"]]["md5"] != entry["md5"]]
    if discrepancies:
        raise ValueError(f"{language} Phase 1 checkpoint hashes diverge from the UD 2.15 rebuild registry")


def run(languages: tuple[str, ...], device: str, force: bool, output: Path = PUBLIC,
        *, private: Path = LOCAL) -> None:
    """Evaluate every requested treebank while retaining unavailable/failure rows."""
    import stanza
    from stanza.utils import conll18_ud_eval

    frozen_path = upstream("pos", PHASE1, "run_manifest.json") / "run_manifest.json"
    phase1 = load_json(frozen_path)
    registry_path = LOCAL / "resources/stanza-resources-1.10.0.json"
    if digest(registry_path) != REGISTRY_SHA256:
        raise ValueError("Unexpected Stanza v1.10.0 UD 2.15 registry")
    training_registry = load_json(registry_path)
    metrics, per_tag, provenance = [], [], []
    for language in languages:
        verify_training_release(phase1, training_registry, language)
        parser, hashes = pipeline(language, phase1, device)
        components = TREEBANKS[language]
        reference = {}
        for treebank, short in components.items():
            folder = LOCAL / "resources" / treebank
            for split in ("train", "dev"):
                path = folder / f"{short}-ud-{split}.conllu"
                if path.exists():
                    reference[treebank, split] = {canonical(sentence.text) for sentence in parse(path.read_text(encoding="utf-8"))}
        for treebank, short in components.items():
            folder = LOCAL / "resources" / treebank
            info = {"language": language} | dataset_info(treebank, folder, short)
            info["checkpoints_sha256"] = hashes
            info["processors"] = phase1["languages"][language]["model"]["processors"]
            path = folder / f"{short}-ud-test.conllu"
            provenance.append(info)
            identity = {"language": language, "treebank": treebank}
            if not path.exists():
                metrics.append(identity | {"status": "unavailable_test", "provenance": "test partition unavailable"})
                continue
            raw = path.read_text(encoding="utf-8")
            gold_sentences = parse(raw)
            overlap = {(name, split): sum(canonical(s.text) in values for s in gold_sentences)
                       for (name, split), values in reference.items()}
            train_hits = sum(any(canonical(s.text) in values for (_, split), values in reference.items() if split == "train")
                             for s in gold_sentences)
            dev_hits = sum(any(canonical(s.text) in values for (_, split), values in reference.items() if split == "dev")
                           for s in gold_sentences)
            info["normalized_sentence_overlap"] = {f"{name}/{split}": count for (name, split), count in overlap.items()}
            info["expected_split_policy"] = ("Stanza v1.10.0 training builders use train partitions; "
                                             "French combines GSD/ParisStories/Rhapsodie/Sequoia plus handparsed supplements"
                                             if language == "fr" else
                                             "Stanza v1.11.0 Spanish combines GSD/AnCora train; handparsed additions and train transforms"
                                             if language == "es" else "Named supervised treebank package and official held-out split")
            info["provenance_limit"] = ("Checkpoint MD5 entries match the 1.10.0 UD 2.15 model rebuild. "
                                        "No per-checkpoint ledger proves membership or rules out cross-corpus repetition.")
            info["reference_partitions_available"] = [f"{name}/{split}" for name, split in reference]
            docs = documents(gold_sentences)
            cache_path = private / "predictions" / f"{short}-{device}.conllu"
            cache_manifest = cache_path.with_suffix(".json")
            config = {"gold_sha256": digest(path), "phase1_sha256": digest(frozen_path), "checkpoint_sha256": hashes,
                      "implementation_sha256": digest(Path(__file__)), "device": device}
            if not cache_path.exists() or not cache_manifest.exists() or load_json(cache_manifest) != config or force:
                cache_path.parent.mkdir(parents=True, exist_ok=True)
                import stanza

                predicted = "".join(serialize(document) for start in range(0, len(docs), 4)
                                    for document in parser.bulk_process([
                                        stanza.Document([], text=text) for text in docs[start:start + 4]]))
                cache_path.write_text(predicted, encoding="utf-8", newline="\n")
                write_json(cache_manifest, config)
            try:
                score, tags, errors = evaluate(raw, cache_path.read_text(encoding="utf-8"))
            except (ValueError, conll18_ud_eval.UDError) as error:
                (cache_path.parent / f"{short}-failure.txt").write_text(str(error), encoding="utf-8")
                metrics.append(identity | {"status": "alignment_failed", "provenance": "provenance_unverified"})
                continue
            if info["processors"]["lemma"] == "identity":
                score |= {"lemma_aligned_n": 0, "lemma_aligned_agreement": None}
            provenance_status = ("official_test_supplement_provenance_unverified" if language in {"fr", "es"} else
                                 "official_test_recipe_supported" if (treebank, "train") in reference else
                                 "official_test_train_provenance_unverified")
            metrics.append(identity | {"status": "scored", "provenance": provenance_status,
                                       "normalized_train_matches": train_hits, "normalized_development_matches": dev_hits,
                                       "documents": len(docs), "fallback_surface_sentences": sum(s.surface_fallback for s in gold_sentences),
                                       "upos_f1_at_least_085": score["upos_f1"] >= .85,
                                       "macro_f1_at_least_075": score["macro_f1_gold_supported"] >= .75} | score)
            per_tag.extend(identity | record for record in tags)
            export(private / "errors" / f"{short}.csv", errors)
            print(f"{treebank}: token F1 {score['token_f1']:.4f}, UPOS F1 {score['upos_f1']:.4f}", flush=True)
    export(output / "metrics.csv", metrics)
    export(output / "by_upos.csv", per_tag)
    write_json(output / "resource_inventory.json", provenance)
    write_json(output / "run_manifest.json", {"phase1_manifest_sha256": digest(frozen_path), "stanza_version": stanza.__version__,
                                            "release": UD_RELEASE, "device": device, "languages": languages,
                                            "release_registry_sha256": REGISTRY_SHA256,
                                            "evaluator": "Stanza conll18_ud_eval", "evaluator_sha256": digest(Path(conll18_ud_eval.__file__)),
                                            "implementation_sha256": digest(Path(__file__))})
