"""Byte-stable atomic file writers shared by the Study I commands."""

import csv
import hashlib
import json
import os
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TextIO

@contextmanager
def atomic_text(path: Path) -> Iterator[TextIO]:
    """Write a complete UTF-8 artifact before replacing the previous one."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False,
    ) as stream:
        temporary = Path(stream.name)
        try:
            yield stream
            stream.close()
            os.replace(temporary, path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


def write_json(path: Path, data: Any) -> None:
    """Serialize a manifest or inference cache entry."""
    with atomic_text(path) as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    """Write a CSV header even when there are no records."""
    with atomic_text(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(path: Path, algorithm: str = "sha256") -> str:
    """Hash the exact bytes in a local artifact."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def export(path: Path, rows: list[dict]) -> None:
    """Write all columns seen across records, including failure statuses."""
    write_csv(path, rows, list(dict.fromkeys(k for row in rows for k in row)) or ["status"])


