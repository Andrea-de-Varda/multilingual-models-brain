"""Pinned Cardiff and NLLB inference with separate content-addressed caches."""

import hashlib
import json
import math
import re
import unicodedata
from pathlib import Path

from study_i_common.io import digest, write_json

MODELS = {
    "cardiff": ("cardiffnlp/twitter-xlm-roberta-base-sentiment", "f2f1202b1bdeb07342385c3f807f9c07cd8f5cf8",
                "93316a86051c359748c5d5453e7660c69a21a57cfb477892f95f539e3e171196"),
    "nllb": ("facebook/nllb-200-distilled-600M", "f8d333a098d19b4fd9a8b18f94170487ad3f821d",
             "c266c2cfd19758b6d09c1fc31ecdf1e485509035f6b51dfe84f1ada83eefcc42"),
}
SOURCE = dict(zip("af nl fa fr lt mr no ro es ta tr vi".split(),
                  "afr_Latn nld_Latn pes_Arab fra_Latn lit_Latn mar_Deva nob_Latn ron_Latn spa_Latn tam_Taml tur_Latn vie_Latn".split(),
                  strict=True))
TARGET = "eng_Latn"
LABELS = ("negative", "neutral", "positive")
GENERATION = {"num_beams": 1, "do_sample": False, "max_new_tokens": 256, "use_cache": True}
PREPROCESS = "Cardiff model card ASCII-space user and URL placeholders"
FILES = ("config.json", "README.md", "pytorch_model.bin", "sentencepiece.bpe.model", "special_tokens_map.json")
EXTRAS = ("tokenizer.json", "tokenizer_config.json", "generation_config.json")


def preprocess(text: str) -> str:
    """Apply the exact text preprocessing example in the Cardiff model card."""
    return " ".join("@user" if t.startswith("@") and len(t) > 1 else "http" if t.startswith("http") else t
                    for t in text.split(" "))


def label_order(mapping: dict) -> tuple[str, ...]:
    """Accept only the three authoritative labels and valid class indices."""
    mapped = {int(i): str(label).lower() for i, label in mapping.items()}
    if set(mapped) != set(range(3)) or set(mapped.values()) != set(LABELS):
        raise ValueError(f"Unexpected Cardiff class mapping {mapping}")
    return tuple(mapped[i] for i in range(3))


def sentiment(values: list[float], labels: tuple[str, ...]) -> dict:
    """Validate softmax output and calculate signed polarity and entropy in nats."""
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in values) or not math.isclose(sum(values), 1, abs_tol=1e-6):
        raise ValueError("Invalid classifier probabilities")
    probs = dict(zip(labels, values, strict=True))
    return {f"p_{key}": val for key, val in probs.items()} | {
        "status": "ok", "sentiment_proxy": probs["positive"] - probs["negative"],
        "predicted_class": max(probs, key=probs.get), "max_probability": max(values),
        "entropy": -sum(p * math.log(p) for p in values if p),
    }


def artifacts(name: str, folder: Path, offline: bool) -> dict:
    """Download only pinned artifacts when needed and verify the official weight hash."""
    model, rev, weight = MODELS[name]
    required = FILES + (EXTRAS if name == "nllb" else ())
    if any(not (folder / f).is_file() for f in required):
        if offline:
            raise FileNotFoundError(f"Offline: incomplete {name} model in {folder}")
        from huggingface_hub import snapshot_download
        snapshot_download(model, revision=rev, local_dir=folder, allow_patterns=list(required))
    hashes = {f: digest(folder / f) for f in required}
    if hashes["pytorch_model.bin"] != weight:
        raise ValueError(f"{name} checkpoint SHA-256 differs from the pinned revision")
    return {"model": model, "revision": rev, "sha256": hashes,
            "license": "CC-BY-NC-4.0" if name == "nllb" else "weight license unspecified on model card"}


def cache_key(config: dict, language: str, text: str) -> str:
    """Key each inference by the complete configuration and exact input."""
    return hashlib.sha256(json.dumps([config, language, text], ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def cached(path: Path, config: dict, tasks: list[tuple[str, str]], runner, batch: int, force: bool) -> list[dict]:
    """Preserve successful work atomically and retry failed requests individually."""
    records = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    keys = [cache_key(config, *item) for item in tasks]
    pending = dict((key, item) for key, item in zip(keys, tasks, strict=True) if force or key not in records)
    work = list(pending)
    for start in range(0, len(work), batch):
        current = work[start:start + batch]
        try:
            results = runner([pending[k] for k in current])
        except Exception:
            results = []
            for key in current:
                try:
                    results.extend(runner([pending[key]]))
                except Exception as error:
                    results.append({"status": "execution_failed", "error": f"{type(error).__name__}: {error}"})
        records.update(zip(current, results, strict=True))
        write_json(path, {key: r for key, r in records.items() if r["status"] != "execution_failed"})
    return [records[key] for key in keys]


class Cardiff:
    """Evaluate the same fixed classifier for original, translated and benchmark text."""

    def __init__(self, path: Path, device: str) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch, self.device = torch, device
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=False)
        self.model = AutoModelForSequenceClassification.from_pretrained(path, local_files_only=True).to(device).eval()
        self.labels = label_order(self.model.config.id2label)
        self.limit = self.model.config.max_position_embeddings - self.model.config.pad_token_id - 1

    def __call__(self, items: list[tuple[str, str]]) -> list[dict]:
        """Return probabilities, or an explicit failure for inputs beyond the model limit."""
        encoded = self.tokenizer([preprocess(t) for _, t in items], truncation=False)["input_ids"]
        rows = [{"status": "overlength" if len(ids) > self.limit else "ok", "input_tokens": len(ids)} for ids in encoded]
        indices = [i for i, row in enumerate(rows) if row["status"] == "ok"]
        if indices:
            batch = self.tokenizer.pad({"input_ids": [encoded[i] for i in indices]}, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                probs = self.model(**batch).logits.softmax(-1).cpu().tolist()
            for i, values in zip(indices, probs, strict=True):
                rows[i].update(sentiment(values, self.labels))
        return rows


def translation_flags(source: str, translated: str, capped: bool) -> str:
    """Mark observable translation anomalies without equating them with errors."""
    flags = []
    normalized = lambda s: " ".join(unicodedata.normalize("NFC", s).casefold().split())
    if not translated.strip():
        flags.append("empty")
    if translated and normalized(source) == normalized(translated):
        flags.append("unchanged")
    if re.search(r"\b(\w+(?:\s+\w+){0,3})\s+\1\s+\1\b", translated, re.IGNORECASE):
        flags.append("repeated_phrase")
    if translated and source.rstrip().endswith((".", "!", "?")) and not translated.rstrip().endswith((".", "!", "?", '"')):
        flags.append("missing_terminal_mark")
    if capped:
        flags.append("generation_limit")
    if sum(c.isalpha() for c in translated) and any(
        c.isalpha() and "LATIN" not in unicodedata.name(c, "") for c in translated
    ):
        flags.append("non_latin_letters")
    return "|".join(flags)


class Nllb:
    """Decode independently in batches sharing the same NLLB language identifier."""

    def __init__(self, path: Path, device: str) -> None:
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        self.torch, self.device = torch, device
        self.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(path, local_files_only=True).to(device).eval()
        self.codes = {code: self.tokenizer.convert_tokens_to_ids(code) for code in (*SOURCE.values(), TARGET)}
        if self.tokenizer.unk_token_id in self.codes.values() or len(set(self.codes.values())) != len(self.codes):
            raise ValueError("NLLB language identifiers are not distinct supported tokenizer tokens")

    def __call__(self, items: list[tuple[str, str]]) -> list[dict]:
        """Translate to English with greedy decoding and no input truncation."""
        languages = {language for language, _ in items}
        if len(languages) != 1:
            raise ValueError("NLLB batch must use exactly one source language")
        self.tokenizer.src_lang = SOURCE[items[0][0]]
        encoded = self.tokenizer([text for _, text in items], truncation=False)["input_ids"]
        rows = [{"status": "ok" if len(ids) <= 512 else "overlength", "input_tokens": len(ids)} for ids in encoded]
        indices = [i for i, row in enumerate(rows) if row["status"] == "ok"]
        if indices:
            batch = self.tokenizer.pad({"input_ids": [encoded[i] for i in indices]}, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                out = self.model.generate(**batch, forced_bos_token_id=self.codes[TARGET],
                                          forced_eos_token_id=None, **GENERATION).cpu().tolist()
            decoded = self.tokenizer.batch_decode(out, skip_special_tokens=True)
            for i, ids, value in zip(indices, out, decoded, strict=True):
                length = len(ids) - ids.count(self.tokenizer.pad_token_id) - 1
                capped = length >= GENERATION["max_new_tokens"] and self.tokenizer.eos_token_id not in ids[1:]
                rows[i].update(status="generation_limit" if capped else "ok" if value.strip() else "empty",
                               translation=value, output_tokens=length,
                               flags=translation_flags(items[i][1], value, capped))
        return rows
