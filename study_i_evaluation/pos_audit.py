"""Supplement official UD split provenance with exact text and ID audits."""

import re
from pathlib import Path

from study_i_common.io import export

from . import pos
from .translation import canonical


def audit(languages: tuple[str, ...], output: Path, *, private: Path = pos.LOCAL) -> None:
    """Audit expected supervised component splits without changing their official tests."""
    inventory, repeated = [], []
    for language in languages:
        components = pos.TREEBANKS[language]
        reference = {}
        for component, short in components.items():
            folder = pos.LOCAL / "resources" / component
            for split in ("train", "dev"):
                path = folder / f"{short}-ud-{split}.conllu"
                if path.exists():
                    reference[component, split] = pos.parse(path.read_text(encoding="utf-8"))
        for treebank, short in components.items():
            path = pos.LOCAL / "resources" / treebank / f"{short}-ud-test.conllu"
            if not path.exists():
                continue
            gold = pos.parse(path.read_text(encoding="utf-8"))
            for (reference_treebank, split), rows in reference.items():
                keyed = {(canonical(row.text), row.sentence_id) for row in rows}
                texts = {text for text, _ in keyed}
                ids = {identifier for _, identifier in keyed}
                matches = [(sentence, canonical(sentence.text)) for sentence in gold if canonical(sentence.text) in texts]
                matching_id = (sum((canonical(row.text), row.sentence_id) in keyed for row in gold)
                               if treebank == reference_treebank else None)
                mismatched_id = (sum(row.sentence_id in ids and (canonical(row.text), row.sentence_id) not in keyed
                                     for row in gold) if treebank == reference_treebank else None)
                long = [(sentence, text) for sentence, text in matches if len(re.findall(r"\b\w+\b", text)) >= 5]
                base = {"language": language, "test_treebank": treebank,
                        "reference_treebank": reference_treebank, "reference_partition": split}
                inventory.append(base | {"n_test": len(gold), "n_reference": len(rows),
                                          "normalized_text_matches": len(matches), "matches_with_5plus_words": len(long),
                                          "same_treebank_id_and_text": matching_id,
                                          "same_treebank_id_different_text": mismatched_id})
                repeated.extend(base | {"sentence_id": sentence.sentence_id, "text": sentence.text,
                                         "same_identifier": (text, sentence.sentence_id) in keyed}
                                for sentence, text in matches)
    export(output / "split_overlap.csv", inventory)
    export(private / "errors" / f"split_overlaps_{'-'.join(languages)}.csv", repeated)
