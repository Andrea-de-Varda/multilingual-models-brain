"""Keep experiment runs local and select their direct prerequisites explicitly."""

import argparse
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Iterator

from .configs import ROOT, verify_configs
from .io import digest, write_json

HISTORICAL = ROOT / "annotations/study_i/valence/.local/preservation/stage2_original"
PRODUCER = {
    "pos": "study_i_pos --languages all", "lexical": "study_i_valence --languages all --offline",
    "validation": "study_i_valence.validation --offline", "contextual": "study_i_valence.contextual --run full --offline",
    "positivity": "study_i_valence.positivity_probe --offline", "pos_eval": "study_i_evaluation pos --offline",
    "temporal": "study_i_temporal", "baseline": "study_i_brain", "linguistic": "study_i_brain.linguistic",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def relative_file(directory: Path, name: str) -> Path:
    """Reject absolute paths and paths escaping their declared artifact directory."""
    path = (directory / name).resolve()
    if Path(name).is_absolute() or not path.is_relative_to(directory.resolve()):
        raise ValueError(f"Artifact path escapes its declared root: {name}")
    return path


def add_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--run-dir", type=Path, help="New run root; holds reports and private outputs.")
    parser.add_argument("--input-run", action="append", default=[], metavar="EXPERIMENT=PATH",
                        help="Select a completed prerequisite run; repeat for each required experiment.")
    parser.add_argument("--resume", action="store_true", help="Retry an incomplete run with unchanged inputs and options.")
    parser.add_argument("--historical", action="store_true",
                        help="Read verified historical prerequisites while writing to a new run directory.")


class Run:
    """One experiment, scope, configuration and set of upstream identities."""

    def __init__(self, args: argparse.Namespace, experiment: str, scope: str, *,
                 output: Path | None = None, direct_inputs: dict[str, Path] | None = None):
        if args.run_dir and output:
            raise ValueError("Choose --run-dir or the legacy output flag")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.root = (args.run_dir or output or ROOT / "runs/study_i" / stamp / experiment / scope).resolve()
        self.reports = self.root / "reports"
        self.private = self.root / "private"
        self.historical = args.historical
        self.resume = args.resume
        if self.historical and args.input_run:
            raise ValueError("Choose original --historical inputs or selected --input-run artifacts")
        self.inputs: dict[str, tuple[Path, dict]] = {}
        self.used: dict[str, str] = {}
        for item in args.input_run:
            name, sep, value = item.partition("=")
            if not sep or not value or name not in PRODUCER or name in self.inputs:
                raise ValueError(f"Expected a unique supported --input-run EXPERIMENT=PATH, received {item}")
            path = Path(value).resolve()
            manifest = path / "run_manifest.json"
            if path == self.root or not manifest.is_file():
                raise ValueError(f"{name}: missing completed input manifest {manifest}. Run python -m {PRODUCER[name]}")
            info = read_json(manifest)
            if (info.get("experiment") != name or info.get("status") != "complete"
                    or not isinstance(info.get("outputs"), dict)):
                raise ValueError(f"{name}: wrong producer or incomplete selected run {path}")
            self.inputs[name] = (path, info)
        code = {p.relative_to(ROOT).as_posix():digest(p)
                for pkg in ("study_i_common","study_i_pos","study_i_valence","study_i_temporal","study_i_evaluation","study_i_brain")
                for p in sorted((ROOT/pkg).rglob("*.py"))}
        configs = verify_configs()
        direct = {}
        for name, path in sorted((direct_inputs or {}).items()):
            resolved = path.resolve()
            direct[name] = {"path": str(resolved), "sha256": digest(resolved) if resolved.is_file() else None}
        self.identity = {
            "experiment":experiment,"scope":scope,"mode":"historical-replay" if args.historical else "new",
            "configuration":{k:str(v) if isinstance(v, Path) else v for k,v in vars(args).items()
                             if k not in {"resume","run_dir","input_run","output","output_dir","historical"}},
            "inputs":{k:{"path":str(v[0]),"manifest_sha256":digest(v[0]/"run_manifest.json")} for k,v in self.inputs.items()},
            "direct_inputs":direct,
            "implementation_sha256":code,"immutable_configuration_sha256":configs,
        }
        # Normalize tuple-valued CLI settings for a stable comparison with JSON on resume.
        self.identity = json.loads(json.dumps(self.identity, default=str))

    @contextmanager
    def execute(self) -> Iterator[None]:
        marker = self.root / "run_manifest.json"
        lock = self.root / ".active"
        existed = self.root.exists()
        self.root.mkdir(parents=True, exist_ok=True)
        try:
            with lock.open("x", encoding="utf-8") as file:
                file.write(str(os.getpid()))
        except FileExistsError as error:
            raise ValueError(f"Run is already reserved: {self.root}") from error
        try:
            previous = read_json(marker) if marker.exists() else None
            if previous and previous.get("status") == "complete":
                raise ValueError(f"Completed run is read-only: {self.root}")
            occupied = existed and any(p != lock for p in self.root.iterdir())
            if occupied and self.resume and previous and previous.get("identity", {}).get("direct_inputs") != self.identity["direct_inputs"]:
                raise ValueError(f"Direct input provenance changed or was not recorded. Choose a fresh --run-dir: {self.root}")
            if occupied and (not self.resume or not previous or previous.get("identity") != self.identity):
                raise ValueError(f"Run already has files. Resume only a matching incomplete run: {self.root}")
            write_json(marker, self.identity | {"identity":self.identity,"status":"running"})
            self.reports.mkdir(exist_ok=True)
            self.private.mkdir(exist_ok=True)
            token = ACTIVE.set(self)
            try:
                if self.historical:
                    verify_history()
                yield
                outputs = {p.relative_to(self.root).as_posix():digest(relative_file(self.root,p.relative_to(self.root).as_posix()))
                           for directory in (self.reports,self.private)
                           for p in sorted(directory.rglob("*")) if p.is_file()}
                write_json(marker, self.identity | {"identity":self.identity,"status":"complete",
                                                     "consumed_sha256":self.used,"outputs":outputs})
            except BaseException as error:
                write_json(marker, self.identity | {"identity":self.identity,"status":"failed",
                                                     "consumed_sha256":self.used,"error":str(error)})
                raise
            finally:
                ACTIVE.reset(token)
        finally:
            lock.unlink()


ACTIVE: ContextVar[Run | None] = ContextVar("study_i_run", default=None)


def upstream(experiment: str, legacy: Path, *required: str, private: bool = False,
             optional: bool = False, scope: str = "full") -> Path:
    """Resolve and verify the named consumed files under a compatible selected run."""
    run = ACTIVE.get()
    if run is None:
        return legacy
    if experiment not in run.inputs:
        if run.historical:
            for name in required:
                verify_original(legacy / name)
            return legacy
        if optional:
            return run.private / "_unavailable" / experiment
        missing = ", ".join(required) or "run directory"
        raise ValueError(f"{experiment}: no selected input run for {missing}. Use --input-run {experiment}=PATH "
                         f"after python -m {PRODUCER[experiment]}")
    root, info = run.inputs[experiment]
    if info["scope"] != scope:
        raise ValueError(f"{experiment}: expected scope {scope}, found {info['scope']} in {root}")
    kind = "private" if private else "reports"
    directory = root / kind
    for name in required:
        path = relative_file(directory, name)
        expected = info["outputs"].get(f"{kind}/{name}")
        if not path.is_file() or not expected or digest(path) != expected:
            raise ValueError(f"{experiment}: absent or changed artifact {path} in selected run {root}. "
                             f"Check the manifest or run python -m {PRODUCER[experiment]}")
        run.used[f"{experiment}/{kind}/{name}"] = expected
    return directory


def verify_history() -> Path:
    """Bind the preservation indexes to the staged snapshot of original files."""
    snapshot = HISTORICAL / "snapshot.json"
    if not snapshot.is_file():
        raise ValueError(f"Historical preservation snapshot required: {snapshot}")
    info = read_json(snapshot)
    for name in ("archived_files","in_place_files"):
        if digest(HISTORICAL / f"{name}.json") != info[f"{name}_sha256"]:
            raise ValueError(f"Historical index checksum differs: {name}")
    for row in json.loads((HISTORICAL/"archived_files.json").read_bytes()):
        if not row["path"].endswith(".py"):
            continue
        archived = relative_file(HISTORICAL, row["archived"])
        if digest(archived) != row["sha256"]:
            raise ValueError(f"Historical snapshot copy checksum differs: {archived}")
    return HISTORICAL / "tree"


def verify_original(path: Path) -> None:
    """Verify one selected legacy artifact against the preservation indexes."""
    path = path.resolve()
    name = path.relative_to(ROOT).as_posix()
    run = ACTIVE.get()
    if run is not None and name in run.used:
        return
    for group in ("archived_files","in_place_files"):
        entries = json.loads((HISTORICAL / f"{group}.json").read_bytes())
        for row in entries:
            if row["path"] == name:
                if not path.is_file() or digest(path) != row["sha256"]:
                    raise ValueError(f"Historical artifact missing or modified: {path}")
                if run is not None:
                    run.used[name] = row["sha256"]
                return
    raise ValueError(f"Historical artifact absent from the preservation inventory: {path}")


def verify_stage_source(experiment: str, package: str, hashes: dict[str, str]) -> None:
    """Verify a producer's declared implementation independently of current code bytes."""
    run = ACTIVE.get()
    if run is None:
        return
    selected = run.inputs.get(experiment)
    if selected:
        expected = selected[1]["implementation_sha256"]
        for name, sha in hashes.items():
            if expected.get(f"{package}/{name}") != sha:
                raise ValueError(f"{experiment}: stage implementation disagrees with run provenance at {name}")
    else:
        source = HISTORICAL / "tree" / package
        for name, sha in hashes.items():
            if digest(relative_file(source,name)) != sha:
                raise ValueError(f"{experiment}: historical implementation checksum differs at {name}")
