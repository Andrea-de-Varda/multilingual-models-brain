"""Read the NRC VAD v1 August 2022 translations and index lexical candidates."""

import csv
import hashlib
import io
import os
import re
import shutil
import tempfile
import unicodedata
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path, PurePosixPath
from statistics import mean, pstdev
from urllib.request import urlopen
from zipfile import ZipFile

from study_i_common.io import digest, write_json

HOME_PAGE = "https://saifmohammad.com/WebPages/nrc-vad.html"
DOWNLOAD_URL = "https://saifmohammad.com/WebDocs/Lexicons/NRC-VAD-Lexicon.zip"
OFFICIAL_SHA256 = "f956a7814823d22b34e67af451a33095f57635f11dae98728dee891a30a83aea"
CITATION = "https://aclanthology.org/P18-1017/"
PACKAGE = "NRC-VAD-Lexicon"
TRANSLATIONS = "OneFilePerLanguage"
SUFFIX = "-NRC-VAD-Lexicon.txt"
LANGUAGE_NAMES = {
    "af": "Afrikaans", "nl": "Dutch", "fa": "Persian", "fr": "French", "lt": "Lithuanian",
    "mr": "Marathi", "no": "Norwegian", "ro": "Romanian", "es": "Spanish", "ta": "Tamil",
    "tr": "Turkish", "vi": "Vietnamese",
}
SEVERE_RANGE = Decimal("0.5")
NORMALIZATION = "NFC, Unicode casefold, NFC again, and collapse Unicode whitespace to ASCII spaces"


def normalize(form: str) -> str:
    """Make whitespace and case comparable while preserving diacritics and punctuation."""
    folded = unicodedata.normalize("NFC", form).casefold()
    return " ".join(unicodedata.normalize("NFC", folded).split())


def normalize_score(raw: Decimal) -> Decimal:
    """Transform a finite NRC v1 score to the common bipolar scale."""
    if not raw.is_finite() or not 0 <= raw <= 1:
        raise ValueError(f"NRC v1 valence must be in [0,1], received {raw}")
    return 2 * raw - 1


@dataclass(frozen=True)
class Entry:
    source: str
    target: str
    raw: Decimal


@dataclass(frozen=True)
class CandidateGroup:
    entries: tuple[Entry, ...]
    distinct: int
    raw_mean: Decimal | None
    raw_min: Decimal
    raw_max: Decimal
    raw_sd: float
    normalized_range: Decimal
    collision: str
    normalization_collision: bool
    translation_collision: bool


@dataclass
class Lexicon:
    groups: dict[str, CandidateGroup]
    inventory: dict


def candidate_group(entries: list[Entry]) -> CandidateGroup:
    """Weight each distinct English source and raw score once within a normalized key."""
    distinct = sorted({(entry.source, entry.raw) for entry in entries})
    values = [raw for _, raw in distinct]
    target_sources: dict[str, set[str]] = defaultdict(set)
    for entry in entries:
        target_sources[entry.target].add(entry.source)
    minimum, maximum = min(values), max(values)
    spread = 2 * (maximum - minimum)
    if len(entries) == 1:
        collision = "unique"
    elif spread == 0:
        collision = "repeated_equivalent"
    elif spread > SEVERE_RANGE:
        collision = "severe_conflict"
    else:
        collision = "nonsevere_conflict"
    return CandidateGroup(
        tuple(entries), len(distinct), mean(values) if spread <= SEVERE_RANGE else None,
        minimum, maximum, float(pstdev(values)), spread, collision, len(target_sources) > 1,
        any(len(sources) > 1 for sources in target_sources.values()),
    )


def parse_translation(data: bytes, language_name: str) -> Lexicon:
    """Parse the observed UTF-8 headered five-column NRC per-language TSV."""
    header = ["English Word", "Valence", "Arousal", "Dominance", f"{language_name} Word"]
    reader = csv.reader(io.StringIO(data.decode("utf-8-sig"), newline=""), delimiter="\t",
                        quoting=csv.QUOTE_NONE, strict=True)
    if next(reader, None) != header:
        raise ValueError(f"{language_name}: unexpected NRC v1 translation header")
    entries: dict[str, list[Entry]] = defaultdict(list)
    missing, scores = 0, []
    for record_number, row in enumerate(reader, 2):
        if len(row) != len(header) or not row[0].strip():
            raise ValueError(f"{language_name} record {record_number}: malformed NRC v1 entry")
        try:
            score = Decimal(row[1])
            normalize_score(score)
        except (ArithmeticError, ValueError) as error:
            raise ValueError(f"{language_name} record {record_number}: invalid valence {row[1]!r}") from error
        scores.append(score)
        key = normalize(row[4])
        if key:
            entries[key].append(Entry(row[0], row[4], score))
        else:
            missing += 1
    if not entries:
        raise ValueError(f"{language_name}: NRC file has no usable translations")

    groups = {key: candidate_group(values) for key, values in entries.items()}
    return Lexicon(groups, {
        "entries": len(scores), "missing_translations": missing,
        "normalized_keys": len(groups), "raw_min": float(min(scores)), "raw_max": float(max(scores)),
        "repeated_equivalent_keys": sum(g.collision == "repeated_equivalent" for g in groups.values()),
        "nonsevere_conflict_keys": sum(g.collision == "nonsevere_conflict" for g in groups.values()),
        "severe_conflict_keys": sum(g.collision == "severe_conflict" for g in groups.values()),
        "normalization_collision_keys": sum(g.normalization_collision for g in groups.values()),
        "translation_collision_keys": sum(g.translation_collision for g in groups.values()),
        "duplicate_source_rows": sum(len(g.entries) - g.distinct for g in groups.values()),
    })


def acquire(cache: Path, supplied: Path | None, offline: bool) -> Path:
    """Use a supplied snapshot or cache the official, byte-verified archive."""
    if supplied is not None:
        if not supplied.exists():
            raise FileNotFoundError(f"Supplied NRC resource does not exist: {supplied}")
        return supplied
    if cache.exists():
        return cache
    if offline:
        raise FileNotFoundError(f"No NRC archive in the local cache: {cache}")
    cache.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache.parent, delete=False) as handle:
        temp = Path(handle.name)
    try:
        with urlopen(DOWNLOAD_URL, timeout=30) as incoming, temp.open("wb") as target:
            shutil.copyfileobj(incoming, target)
        if digest(temp) != OFFICIAL_SHA256:
            raise ValueError("Downloaded NRC archive differs from the verified August 2022 snapshot")
        os.replace(temp, cache)
        write_json(cache.with_suffix(".zip.acquisition.json"), {
            "source_url": DOWNLOAD_URL, "sha256": OFFICIAL_SHA256, "method": "https_download",
            "acquired_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        })
    finally:
        temp.unlink(missing_ok=True)
    return cache


class Resource:
    """Read either the original ZIP or the official extracted directory layout."""

    def __init__(self, path: Path, archive: ZipFile | None) -> None:
        self.path = path
        self.archive = archive
        if archive is None:
            self.root = path / PACKAGE if (path / PACKAGE).is_dir() else path
            names = [name.name for name in (self.root / TRANSLATIONS).glob(f"*{SUFFIX}")]
        else:
            self.root = Path(PACKAGE)
            parent = PurePosixPath(PACKAGE, TRANSLATIONS)
            names = [p.name for name in archive.namelist() if (p := PurePosixPath(name)).parent == parent]
        self.available = sorted(name.removesuffix(SUFFIX) for name in names if name.endswith(SUFFIX))
        self.hashes: dict[str, str] = {}
        notice = self.read("README.txt").decode("utf-8-sig")
        if (not re.search(r"^Version:\s*1\s*$", notice, re.MULTILINE)
                or "Automatic translations from English to 108 languages was last updated: August 2022" not in notice):
            raise ValueError("The included README does not identify NRC VAD v1 August 2022 translations")

    def read(self, member: str) -> bytes:
        """Read a resource member and fingerprint the exact bytes used."""
        if self.archive is None:
            data = (self.root / member).read_bytes()
        else:
            data = self.archive.read(f"{PACKAGE}/{member}")
        self.hashes[member] = hashlib.sha256(data).hexdigest()
        return data

    def translation(self, language: str) -> Lexicon:
        """Load the selected language without substituting a different resource."""
        name = LANGUAGE_NAMES[language]
        member = f"{TRANSLATIONS}/{name}{SUFFIX}"
        lexicon = parse_translation(self.read(member), name)
        lexicon.inventory.update(resource_language=name, member=member, sha256=self.hashes[member])
        return lexicon


@contextmanager
def open_resource(path: Path) -> Iterator[Resource]:
    """Keep the original notices in the archive or extracted directory."""
    if path.is_dir():
        yield Resource(path, None)
    else:
        with ZipFile(path) as archive:
            yield Resource(path, archive)
