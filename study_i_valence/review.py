"""Reproducible local sampling of observed lexical annotations and collisions."""

import random
from collections import defaultdict
from decimal import Decimal

from .analysis import WordResult
from .snapshot import LanguageSnapshot

REVIEW_SEED = 42
CHALLENGE_TERMS = {
    "ro": {"mare", "inimă", "roșii", "fermecătoare", "întrebă", "răspunse"},
    "fr": {"coeur", "cœur", "pauvre", "dit", "demanda", "était", "êtes"},
    "es": {"corazones", "pintar", "preguntó", "contestó", "pobre", "estaba"},
    "vi": {"hoàng hậu", "lịch sự", "alic", "alice nhận", "tại sao"},
}
POLYSEMOUS = {"ro": {"mare", "roșii"}, "fr": {"pauvre", "mars", "tourne"},
              "es": {"oído", "corazones", "poder"}, "vi": {"xuống", "nhảy"}}
NEGATION = {
    "af": {"nie"}, "nl": {"niet", "geen"}, "fa": {"نه", "نیست"}, "fr": {"ne", "pas"},
    "lt": {"ne"}, "mr": {"नाही"}, "no": {"ikke"}, "ro": {"nu"}, "es": {"no"},
    "ta": {"இல்லை"}, "tr": {"değil", "yok"}, "vi": {"không", "chẳng"},
}
FUNCTION_POS = {"ADP", "AUX", "CCONJ", "DET", "PART", "PRON", "SCONJ"}
REVIEW_FIELDS = (
    "language", "review_set", "case", "word_id", "sentence_id", "token_id", "surface", "lemma", "upos",
    "token_surface", "source_row_ids", "context_ud_words", "surface_status", "fallback_status", "lemma_status",
    "surface_valence", "fallback_valence", "lemma_valence", "fallback_collision", "normalized_range",
)
CANDIDATE_FIELDS = ("language", "normalized_key", "entry_ordinal", "english_source", "target_form", "raw_valence")


def sample_types(items: list[WordResult], seed: str, k: int) -> list[WordResult]:
    """Sample distinct normalized surface/lemma/POS triples with a fixed seed."""
    first = {}
    for item in items:
        first.setdefault((item.surface_key, item.lemma_key, item.word["upos"]), item)
    ordered = sorted(first.values(), key=lambda item: int(item.word["word_id"]))
    return random.Random(seed).sample(ordered, min(k, len(ordered)))


def review_rows(
    language: str, results: list[WordResult], snapshot: LanguageSnapshot, seed: int,
) -> tuple[list[dict], list[dict]]:
    """Build separate stratified samples and challenge sets with local sentence context."""
    sentences: dict[str, list[str]] = defaultdict(list)
    groups: dict[str, list[WordResult]] = defaultdict(list)
    candidates = {}
    for item in results:
        word = item.word
        sentences[word["sentence_id"]].append(word["surface"])
        if not item.eligible:
            continue
        surface, fallback, lemma = (item.matches[method] for method in ("VAL-1", "VAL-2", "VAL-2B"))
        groups[f"sample/{fallback.status}"].append(item)
        if item.surface_key in CHALLENGE_TERMS.get(language, set()):
            groups["challenge/preselected_form"].append(item)
        if item.surface_key in POLYSEMOUS.get(language, set()) or item.lemma_key in POLYSEMOUS.get(language, set()):
            groups["challenge/polysemous_word"].append(item)
        if language in {"ro", "fr", "es"} and fallback.status == "lemma_match":
            groups["challenge/inflection_and_lemma_fallback"].append(item)
        if language == "vi" and " " in item.surface_key:
            groups["challenge/vietnamese_multisyllable"].append(item)
        if word["upos"] == "PROPN":
            groups["challenge/proper_noun"].append(item)
        if word["is_mwt"] == "True":
            groups["challenge/multiword_token_expansion"].append(item)
        if item.surface_key in NEGATION[language]:
            groups["challenge/negation"].append(item)
        if word["upos"] in FUNCTION_POS and fallback.value is not None and abs(fallback.value) >= Decimal("0.55"):
            groups["challenge/strong_function_word"].append(item)
        if surface.value is not None and lemma.value is not None and surface.value * lemma.value < 0:
            groups["challenge/surface_lemma_sign_disagreement"].append(item)
        for match in (surface, fallback, lemma):
            if match.candidates and match.candidates.collision in {"severe_conflict", "nonsevere_conflict"}:
                candidates[match.key] = match.candidates
        if fallback.candidates and fallback.candidates.collision in {"severe_conflict", "nonsevere_conflict"}:
            groups[f"challenge/{fallback.candidates.collision}"].append(item)

    sample = []
    for group, items in sorted(groups.items()):
        subset, case = group.split("/")
        k = len(items) if case == "preselected_form" else 4 if subset == "sample" else 3
        for item in sample_types(items, f"{seed}:{language}:{group}", k):
            word = item.word
            surface, fallback, lemma = (item.matches[m] for m in ("VAL-1", "VAL-2", "VAL-2B"))
            sample.append({
                "language": language, "review_set": subset, "case": case,
                **{field: word[field] for field in ("word_id", "sentence_id", "token_id", "surface", "lemma", "upos",
                                                  "token_surface")},
                "source_row_ids": " ".join(snapshot.associations.get(word["word_id"], [])),
                "context_ud_words": " ".join(sentences[word["sentence_id"]]),
                "surface_status": surface.status, "fallback_status": fallback.status, "lemma_status": lemma.status,
                "surface_valence": surface.value, "fallback_valence": fallback.value, "lemma_valence": lemma.value,
                "fallback_collision": fallback.candidates.collision if fallback.candidates else None,
                "normalized_range": fallback.candidates.normalized_range if fallback.candidates else None,
            })
    entry_rows = [
        {"language": language, "normalized_key": key, "entry_ordinal": i, "english_source": entry.source,
         "target_form": entry.target, "raw_valence": entry.raw}
        for key, group in sorted(candidates.items()) for i, entry in enumerate(group.entries)
    ]
    return sample, entry_rows
