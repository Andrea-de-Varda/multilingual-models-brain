"""Acquire external evaluation resources from the published release sources."""

import io
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from study_i_common.io import digest, write_json

from . import external, pos

UMSAB_COMMIT = "874214d64d96599eb869a033c22ec2cc57d19256"


def retrieve(url: str, target: Path) -> dict:
    """Keep local acquisitions immutable and reject HTML zip replacements."""
    meta = {"url": url, "local_name": target.name}
    if target.is_file() and (target.suffix != ".zip" or zipfile.is_zipfile(target)):
        return meta | {"status": "cached", "sha256": digest(target)}
    try:
        response = requests.get(url, timeout=30)
        if not response.ok:
            return meta | {"status": f"http_{response.status_code}"}
        if target.suffix == ".zip" and not zipfile.is_zipfile(io.BytesIO(response.content)):
            return meta | {"status": "response_is_not_a_zip"}
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = target.with_suffix(target.suffix + ".part")
        temporary.write_bytes(response.content)
        temporary.replace(target)
        return meta | {"status": "acquired", "sha256": digest(target)}
    except requests.RequestException as error:
        return meta | {"status": type(error).__name__}


def acquire_pos(languages: tuple[str, ...]) -> None:
    """Acquire the labeled official UD release partitions and Stanza registry."""
    root = pos.LOCAL / "resources"
    tasks = [("https://raw.githubusercontent.com/stanfordnlp/stanza-resources/main/resources_1.10.0.json",
              root / "stanza-resources-1.10.0.json")]
    for language in languages:
        for treebank, short in pos.TREEBANKS[language].items():
            base = f"https://raw.githubusercontent.com/UniversalDependencies/UD_{treebank}/r{pos.UD_RELEASE}"
            files = [f"{short}-ud-{split}.conllu" for split in ("test", "train", "dev")]
            files += ["LICENSE.txt", "README.txt" if language in {"af", "nl"} else "README.md"]
            tasks.extend((f"{base}/{file}", root / treebank / file) for file in files)
    with ThreadPoolExecutor(max_workers=8) as pool:
        log = list(pool.map(lambda task: retrieve(*task), tasks))
    write_json(pos.LOCAL / "acquisition.json", log)
    print(f"POS resource requests: {sum('sha256' in row for row in log)}/{len(log)} available.", flush=True)


def acquire_external() -> None:
    """Fetch UMSAB references and try the original public V-reg archives."""
    root = external.RESOURCES
    upstream = f"https://raw.githubusercontent.com/cardiffnlp/xlm-t/{UMSAB_COMMIT}"
    publisher = "https://saifmohammad.com/WebDocs"
    ait = f"{publisher}/AIT-2018/AIT2018-DATA"
    tasks = [
        (f"https://api.github.com/repos/cardiffnlp/xlm-t/git/trees/{UMSAB_COMMIT}?recursive=1", root / "xlm-t-tree.json"),
        (f"{publisher}/SemEval2018-Task1-AIT-Test-gold.zip", root / "SemEval2018-Task1-AIT-Test-gold.zip"),
        (f"{ait}/SemEval2018-Task1-all-data.zip", root / "SemEval2018-Task1-all-data.zip"),
        (f"{ait}/AIT2018-TEST-DATA/semeval2018englishtestfiles/2018-Valence-reg-En-test.zip",
         root / "2018-Valence-reg-En-test.zip"),
        (f"{ait}/AIT2018-TEST-DATA/semeval2018spanishtestfiles/2018-Valence-reg-Es-test.zip",
         root / "2018-Valence-reg-Es-test.zip"),
        ("https://www.dropbox.com/s/2phcvj300lcdnpl/SemEval2018-AIT-DISC.zip?dl=1", root / "SemEval2018-AIT-DISC.zip"),
        ("https://www.dropbox.com/s/t7bblsvjo5p7gy3/SemEval2018-AIT-DISC-ES.txt.zip?dl=1", root / "SemEval2018-AIT-DISC-ES.txt.zip"),
    ]
    for language in (*external.LANGUAGES, "all"):
        for split in ("train", "val"):
            filename = f"{split}_text.txt"
            tasks.append((f"{upstream}/data/sentiment/{language}/{filename}", root / "umsab" / language / filename))
    with ThreadPoolExecutor(max_workers=8) as pool:
        log = list(pool.map(lambda task: retrieve(*task), tasks))
    write_json(external.CACHE / "acquisition.json", log)
    print(f"VAL-8 resource requests: {sum('sha256' in row for row in log)}/{len(log)} available.", flush=True)
