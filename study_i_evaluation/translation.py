"""Arbitrary pinned NLLB pairs using VAL-5 decoding, without modifying VAL-5."""

import unicodedata
from collections import Counter
from pathlib import Path

from study_i_common.io import digest
from study_i_valence.contextual.models import GENERATION, SOURCE, TARGET, Nllb, cached, translation_flags

CODES = SOURCE | {"en": TARGET}
SCRIPTS = {"fa": "ARABIC", "mr": "DEVANAGARI", "ta": "TAMIL"}


def direction(source: str, target: str) -> tuple[str, str]:
    """Resolve two explicit distinct supported language codes."""
    if source == target or source not in CODES or target not in CODES:
        raise ValueError(f"Unsupported translation direction {source}/{target}")
    return CODES[source], CODES[target]


def canonical(text: str) -> str:
    """Normalize case, Unicode composition and spaces for duplicate diagnostics."""
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def script_suspicious(text: str, target: str) -> bool:
    """Flag non-majority target script as a coarse wrong-language diagnostic."""
    letters = [unicodedata.name(char, "") for char in text if char.isalpha()]
    script = SCRIPTS.get(target, "LATIN")
    return bool(letters and sum(script in char for char in letters) < len(letters) * .5)


def decode_result(source: str, target: str, translated: str, length: int, capped: bool) -> dict:
    """Keep observable warnings separate from hard generation failures."""
    flags = translation_flags(source, translated, capped).split("|")
    if script_suspicious(translated, target):
        flags.append("target_script_mismatch")
    return {"status": "generation_limit" if capped else "ok" if translated.strip() else "empty",
            "translation": translated, "output_tokens": length, "flags": "|".join(filter(None, flags))}


class Translator(Nllb):
    """Use the frozen NLLB model with an explicit target ID for each batch."""

    def translate(self, source: str, target: str, texts: list[str]) -> list[dict]:
        """Decode independently with the VAL-5 limit, EOS and greedy settings."""
        source_code, target_code = direction(source, target)
        self.tokenizer.src_lang = source_code
        encoded = self.tokenizer(texts, truncation=False)["input_ids"]
        rows = [{"status": "ok" if len(ids) <= 512 else "overlength", "input_tokens": len(ids)} for ids in encoded]
        indices = [i for i, row in enumerate(rows) if row["status"] == "ok"]
        if indices:
            batch = self.tokenizer.pad({"input_ids": [encoded[i] for i in indices]}, return_tensors="pt").to(self.device)
            with self.torch.inference_mode():
                output = self.model.generate(**batch, forced_bos_token_id=self.codes[target_code],
                                             forced_eos_token_id=None, **GENERATION).cpu().tolist()
            decoded = self.tokenizer.batch_decode(output, skip_special_tokens=True)
            for i, ids, value in zip(indices, output, decoded, strict=True):
                length = len(ids) - ids.count(self.tokenizer.pad_token_id) - 1
                capped = length >= GENERATION["max_new_tokens"] and self.tokenizer.eos_token_id not in ids[1:]
                rows[i].update(decode_result(texts[i], target, value, length, capped))
        return rows


def settings(source: str, target: str, provenance: dict, batch: int) -> dict:
    """Bind the direction, checkpoint/tokenizer provenance and decoding settings."""
    source_code, target_code = direction(source, target)
    return provenance | {"source": source, "target": target, "source_code": source_code, "target_code": target_code,
                         "input_limit": 512, "generation": GENERATION, "forced_eos_token_id": None,
                         "batch": batch, "implementation_sha256": digest(Path(__file__))}


def run_direction(root: Path, engine: Translator, provenance: dict, source: str, target: str,
                  texts: list[str], batch: int, force: bool) -> list[dict]:
    """Cache pair-specific inference, preserving input order and explicit failures."""
    config = settings(source, target, provenance, batch)
    return cached(root / f"{source}_to_{target}.json", config, [(source, text) for text in texts],
                  lambda tasks: engine.translate(source, target, [text for _, text in tasks]), batch, force)


def collapse_flags(texts: list[str], rows: list[dict]) -> list[bool]:
    """Flag outputs shared by distinct normalized source inputs."""
    distinct: dict[str, set[str]] = {}
    for source, row in zip(texts, rows, strict=True):
        if row["status"] == "ok":
            distinct.setdefault(canonical(row["translation"]), set()).add(canonical(source))
    return [row["status"] == "ok" and len(distinct[canonical(row["translation"])]) > 1 for row in rows]


def coverage(rows: list[dict]) -> dict:
    """Summarize hard failures and nonexclusive warning counts."""
    statuses = Counter(row["status"] for row in rows)
    flags = Counter(flag for row in rows for flag in row.get("flags", "").split("|") if flag)
    return {"n_total": len(rows), "n_ok": statuses["ok"], "statuses": dict(statuses), "flags": dict(flags)}
