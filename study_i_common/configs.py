"""Exact immutable inputs and verified local materialization."""

import hashlib
from pathlib import Path

from .io import digest

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "study_i_configs"
POSITIVITY = CONFIG / "positivity_probe"
FOLDS = CONFIG / "brain_encoding/fold_assignments.csv"
SPEC = CONFIG / "pos_valence/analysis_spec.json"
BENCHMARK = ROOT / "additional_analyses/residualize_info/features/features_semantics.csv"
BENCHMARK_SHA = "21d7f24e0a96a4b51464b1aea243693625cb81410c16119817779c2e295cbccc"
FROZEN_SHA256 = {
    "positivity_probe/benchmark_split.csv":"f0ef9d70ad144f273bfbe6319956e78e15dbcda03eec02afa91db8ef6bc07c8d",
    "positivity_probe/grouping_pairs.csv":"ba56b9a8025caf0700c38421d4bc53119f0fc3a916b59f792002f68e72709261",
    "positivity_probe/split_manifest.json":"d8769def950e0330fc2d41d0fa2e327c2e824ddb71a8a029bcf040e07dbb89fe",
    "positivity_probe/selected_configurations.json":"c962b0125ff4f8bbcfa017b696b2dff27ef16a58e3dd8813b5179066bff2ceb9",
    "brain_encoding/fold_assignments.csv":"ec82fff2245b1662b13af322e55c22bd8fdb9384e6962c828cac3e58c38b7084",
    "pos_valence/analysis_spec.json":"cba50bc6fe4afa6c197d62c4aaec522f49f910203a143b3e70daea62043851fd",
}


def verify_configs() -> dict[str, str]:
    """Verify all approved scientific definitions against the reviewed bytes."""
    for name, expected in FROZEN_SHA256.items():
        if digest(CONFIG/name) != expected:
            raise ValueError(f"Immutable Study I configuration checksum differs: {name}")
    return FROZEN_SHA256.copy()


def exact_local_file(source: Path, expected: str, cache: Path) -> Path:
    """Use exact source bytes or verify the historical CRLF representation in a local cache."""
    data = source.read_bytes()
    if hashlib.sha256(data).hexdigest() == expected:
        return source
    windows = data.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    if hashlib.sha256(windows).hexdigest() != expected:
        raise ValueError(f"{source}: neither original bytes nor CRLF matches frozen SHA-256 {expected}")
    output = cache / expected / source.name
    output.parent.mkdir(parents=True, exist_ok=True)
    if not output.exists():
        from tempfile import NamedTemporaryFile
        import os
        with NamedTemporaryFile(dir=output.parent, delete=False) as stream:
            stream.write(windows)
            temporary = Path(stream.name)
        try:
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
    if digest(output) != expected:
        raise ValueError(f"Local materialized artifact checksum differs: {output}")
    return output
