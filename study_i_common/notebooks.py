"""Select report paths for unexecuted Study I notebook templates."""

import os
from pathlib import Path

from .configs import ROOT
from .runs import read_json


def paths(experiment: str, historical_reports: str, historical_private: str = "",
          *, scope: str | None = "full", optional: bool = False) -> tuple[Path, Path] | None:
    """Use a selected completed run or an explicitly requested historical view."""
    setting = f"STUDY_I_RUN_{experiment.upper()}"
    value = os.getenv(setting)
    if value:
        root = Path(value).resolve()
        marker = root / "run_manifest.json"
        if not marker.is_file():
            raise FileNotFoundError(f"{setting}: missing run manifest {marker}")
        info = read_json(marker)
        if (info.get("status"), info.get("experiment")) != ("complete", experiment) or (
                scope is not None and info.get("scope") != scope):
            raise ValueError(f"{setting}: expected a completed {experiment} run at {root}"
                             + (f" with scope {scope}" if scope is not None else ""))
        return root/"reports", root/"private"
    if os.getenv("STUDY_I_NOTEBOOK_HISTORICAL") == "1":
        reports = ROOT/historical_reports
        if optional and not (reports/"run_manifest.json").is_file():
            return None
        return reports, ROOT/historical_private if historical_private else reports
    if optional:
        return None
    raise ValueError(f"Set {setting} to a completed run directory, or enable STUDY_I_NOTEBOOK_HISTORICAL=1 offline")
