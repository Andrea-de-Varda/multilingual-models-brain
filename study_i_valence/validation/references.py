"""Metadata, acquisition and parsers for directly human-rated lexical norms."""

import csv
import io
import math
import os
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from urllib.request import urlopen

from openpyxl import load_workbook

from study_i_common.io import digest
from study_i_valence.lexicon import normalize

SPRINGER = "https://static-content.springer.com/esm/art%3A10.3758%2F"


@dataclass(frozen=True)
class Spec:
    id: str
    language: str
    citation: str
    publication: str
    url: str
    filename: str
    sha256: str
    documented_items: int
    expected_rows: int
    scale: tuple[float, float]
    higher_positive: bool
    instrument: str
    raters: str
    terms: str
    headers: tuple[str, str, str | None, str | None, str | None]
    skip: int = 0
    sheet: str | None = None
    encoding: str = "utf-8-sig"
    repository: str | None = None
    notes: str | None = None
    gloss_header: str | None = None


SPECS = {
    spec.id: spec for spec in (
        Spec("stadthagen2017", "es", "Stadthagen-González et al. (2017)",
             "https://doi.org/10.3758/s13428-015-0700-2",
             f"{SPRINGER}s13428-015-0700-2/MediaObjects/13428_2015_700_MOESM1_ESM.csv", "stadthagen.csv",
             "5762b651d66ab4f73c2cde530398d8e1c5329a2f29757316010a0e89ab4a0162", 14031, 14031, (1, 9), True,
             "9-point valence rating; 5 explicitly neutral", "Native Spanish speakers from Spain",
             "Publisher supplement; separate data reuse license not identified",
             ("Word", "ValenceMean", "ValenceSD", None, None), encoding="cp1252",
             notes="Valence-rater prevalence is supplied as a percentage, not an item rater count."),
        Spec("fan2014", "fr", "Monnier and Syssau (2014), FAN", "https://doi.org/10.3758/s13428-013-0431-1",
             f"{SPRINGER}s13428-013-0431-1/MediaObjects/13428_2013_431_MOESM2_ESM.xlsx", "fan.xlsx",
             "a57a41e27ad9d65151bd2603425f4668bada9d9d697aba88417a002e10734d15", 1031, 1031, (1, 9), True,
             "9-point pictorial SAM; 5 explicitly neutral, workbook higher = happier",
             "469 native French-speaking young adults", "Publisher supplement; separate data reuse license not identified",
             ("Words", "Mean", "ET", None, "Class"), skip=2, sheet="norme",
             notes="All-rater valence mean and SD (ET). Smiling figure is printed on the left; numeric scores rise with pleasantness.",
             gloss_header="Translation"),
        Spec("moors2013", "nl", "Moors et al. (2013)", "https://doi.org/10.3758/s13428-012-0243-8",
             f"{SPRINGER}s13428-012-0243-8/MediaObjects/13428_2012_243_MOESM1_ESM.xlsx", "moors.xlsx",
             "38ed21b2aec0f9ddb9d6cc3c90f87a941470d0cd0a9174fa4e5f1737fc7a65f3", 4300, 4299, (1, 7), True,
             "7-point Likert; 4 explicitly neutral", "Dutch-speaking student samples from Belgium and the Netherlands",
             "Publisher supplement; separate data reuse license not identified",
             ("Words", "M V", "SD V", "N V", None), skip=1, sheet="4299WordNorms",
             notes="Workbook has 4,299 word records, one fewer than the title's rounded count. All-rater columns used.",
             gloss_header="Translation"),
        Spec("speed2024", "nl", "Speed and Brysbaert (2024)", "https://doi.org/10.3758/s13428-023-02239-6",
             "https://osf.io/download/s8n7p/", "speed.xlsx",
             "62a7c0c1b3e3e77b085471a1a93eeed7884266858512b07acce37cb95cd86027", 24036, 23986, (1, 5), True,
             "5-point valence rating; 3 is the neutral midpoint",
             "Native Dutch-speaking adult Ghent University students", "Author repository notice: CC BY-NC-SA 4.0",
             ("Word", "Valence", None, "N_Valence", "PoS"), sheet="Sheet1", repository="https://osf.io/9htuv/",
             notes="24,036 stimuli in methods; downloaded workbook has 23,986 rated rows. N_Valence available; no named valence SD column in this workbook."),
        Spec("kapucu2021", "tr", "Kapucu et al. (2021, online 2018)", "https://doi.org/10.1177/0033294118814722",
             "https://osf.io/download/x5sm8/", "kapucu.xlsx",
             "a1e73fd2049dfaaa39bf9c403e4932ebd420701f37d34dc990e7bf46334e2dc3", 2031, 2031, (1, 9), True,
             "9-point SAM valence; 5 is the theoretical midpoint",
             "Turkish-language ratings collected directly from participants in Türkiye",
             "Author repository workbook; separate data reuse license not identified",
             ("word", "ValenceM", "ValenceSD", "nSub", None), sheet="Norm", repository="https://osf.io/86a4g/",
             notes="Some stimuli were selected by translating ANEW words; the ratings were collected anew in Turkish."),
        Spec("mahjoubnavaz2024", "fa", "Mahjoubnavaz et al. (2024)", "https://doi.org/10.1007/s10936-024-10104-6",
             "https://github.com/SemanticPriming/semanticprimeR/releases/download/data-v1.8/Mahjoubnavaz2024.csv",
             "mahjoubnavaz.csv", "182e0fb2ba66569c8fecabb8557872891b11c07d5382c8348d3ef4d21eedd4a3",
             718, 718, (1, 9), True, "9-point Likert valence; 5 is the theoretical midpoint",
             "463 native Persian speakers rated Persian translations directly",
             "Published data-availability link; secondary CSV kept local, separate data reuse license not identified",
             ("word_persian", "valence_mean_persian", "valence_sd_persian", "valence_n_persian", None),
             repository="https://www.scidb.cn/en/s/ZfuIJn",
             notes="Versioned SemanticPrimeR transcription. Only Persian mean, SD and N columns are used; English and subgroup ratings are excluded.",
             gloss_header="word_english"),
    )
}

# Method and license documents used to resolve questions about individual files. Their hashes
# are included when the local copies are present.
SUPPORT = {"fan-doc.docx": "https://static-content.springer.com/esm/art%3A10.3758%2Fs13428-013-0431-1/MediaObjects/13428_2013_431_MOESM1_ESM.docx",
           "speed-license.txt": "https://osf.io/download/wgyh9/",
           "kapucu-paper.pdf": "https://users.metu.edu.tr/askilic/publications/KapucuKilicEtal21.pdf"}


@dataclass(frozen=True)
class Rating:
    form: str
    raw: float
    value: float
    pos: str = ""
    sense: str = ""
    sd: float | None = None
    n: int | None = None


@dataclass
class Reference:
    groups: dict[str, list[Rating]]
    row_count: int
    missing: int

    def resolve(self, key: str) -> tuple[str, Rating | None]:
        """Return equivalent duplicates once and abstain on differing scores, senses or POS."""
        ratings = self.groups.get(key)
        if not ratings:
            return "absent", None
        if len({(r.raw, r.pos, r.sense) for r in ratings}) > 1:
            return "ambiguous", None
        return "evaluable", ratings[0]


def on_bipolar(raw: float, low: float, high: float, higher_positive: bool) -> float:
    """Normalize documented theoretical endpoints and reject invalid observations."""
    if not all(map(math.isfinite, (raw, low, high))) or low >= high or not low <= raw <= high:
        raise ValueError(f"Rating {raw} is outside the documented scale [{low}, {high}]")
    val = 2 * (raw - low) / (high - low) - 1
    return val if higher_positive else -val


def numeric(cell: object) -> float | None:
    """Parse common missing values separately from a real numeric score."""
    if cell is None or str(cell).strip().lower() in {"", "na", "#n/a", "n/a"}:
        return None
    value = float(cell)
    if not math.isfinite(value):
        raise ValueError(f"Nonfinite rating statistic {cell!r}")
    return value


def from_rows(spec: Spec, rows: list[tuple], header: tuple) -> Reference:
    """Validate an observed source header and retain all distinct lexical rating records."""
    labels = [str(cell).strip() for cell in header]
    try:
        fields = (*spec.headers, spec.gloss_header)
        indices = [labels.index(field) if field is not None else None for field in fields]
    except ValueError as error:
        raise ValueError(f"{spec.id}: unexpected valence headers") from error
    groups: dict[str, list[Rating]] = defaultdict(list)
    count = missing = 0
    for i, row in enumerate(rows, spec.skip + 2):
        if not any(cell is not None and str(cell).strip() for cell in row):
            continue
        try:
            form, raw_cell, sd_cell, n_cell, pos_cell, gloss_cell = (row[j] if j is not None else None for j in indices)
            if not isinstance(form, str) or not normalize(form):
                raise ValueError("missing lexical form")
            count += 1
            raw = numeric(raw_cell)
            if raw is None:
                missing += 1
                continue
            sd, n = numeric(sd_cell), numeric(n_cell)
            if (sd is not None and sd < 0) or (n is not None and (n < 1 or not n.is_integer())):
                raise ValueError("invalid uncertainty statistic")
            value = on_bipolar(raw, *spec.scale, spec.higher_positive)
            pos = str(pos_cell).strip() if pos_cell not in (None, "#N/A") else ""
            gloss = str(gloss_cell).strip() if gloss_cell not in (None, "#N/A") else ""
            groups[normalize(form)].append(Rating(form, raw, value, pos, gloss, sd, int(n) if n is not None else None))
        except (ValueError, TypeError, IndexError) as error:
            raise ValueError(f"{spec.id} row {i}: {error}") from error
    if count != spec.expected_rows:
        raise ValueError(f"{spec.id}: expected {spec.expected_rows} source rows, found {count}")
    return Reference(dict(groups), count, missing)


def parse(spec: Spec, path: Path) -> Reference:
    """Parse the publisher workbook/CSV as supplied, using its pinned file format."""
    content = path.read_bytes()
    if spec.sheet:
        book = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
        try:
            sheet = book[spec.sheet]
            values = list(sheet.values)
            if spec.id == "fan2014" and (values[0][4], values[1][4], values[2][4]) != ("valence", "all", "Mean"):
                raise ValueError("FAN total participant valence columns differ from the original supplement")
            if spec.id == "moors2013" and values[0][2] != "All":
                raise ValueError("Moors total participant valence columns differ from the original supplement")
        finally:
            book.close()
    else:
        values = list(csv.reader(io.StringIO(content.decode(spec.encoding), newline=""), strict=True))
    return from_rows(spec, values[spec.skip + 1:], values[spec.skip])


def acquire(spec: Spec, cache: Path, manual: Path | None, offline: bool) -> Path:
    """Cache verified public resources, with an explicit local override and offline mode."""
    path = manual if manual is not None else cache / spec.filename
    if path.exists():
        if digest(path) != spec.sha256:
            raise ValueError(f"{spec.id}: local resource differs from the verified SHA-256")
        return path
    if manual is not None or offline:
        raise FileNotFoundError(f"{spec.id}: no local {spec.filename} available")
    cache.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as handle:
        temp = Path(handle.name)
    try:
        with urlopen(spec.url, timeout=30) as incoming:
            temp.write_bytes(incoming.read())
        if digest(temp) != spec.sha256:
            raise ValueError(f"{spec.id}: downloaded file differs from the verified SHA-256")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)
    return path
