"""Reproduce the fixed BRAIN-02 analysis from repository root."""

import argparse
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from threadpoolctl import threadpool_limits

from study_i_common.io import digest, write_json
from study_i_common.runs import Run, add_options

from .associations import language_analysis, temporal_analysis
from .encoding import run_group
from .inputs import SPEC_SHA, baseline_reports, deep_archive_check, load, temporal_reports
from .results import replay, validate_predictions, write_encoding


def populations(spec: dict, languages: tuple) -> list:
    """Use a fixed pilot, complete population and paired POS-quality subset."""
    return [("pilot",tuple(spec["pilot"]),4),("full",languages,4),("full",languages,6),
            ("quality",tuple(k for k in languages if k not in ("mr","ta")),4)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backend",choices=("cpu","torch_cuda"),default="cpu")
    ap.add_argument("--threads",type=int,default=3)
    ap.add_argument("--verify-archive", action="store_true", help="Verify all parent bundle files without fitting.")
    ap.add_argument("--verify-inputs", action="store_true", help="Verify and join only scientific inputs without fitting.")
    add_options(ap)
    args = ap.parse_args()
    if args.threads < 1:
        ap.error("--threads must be positive")
    if args.verify_archive and args.verify_inputs:
        ap.error("Choose either --verify-archive or --verify-inputs")
    scope = "archive-check" if args.verify_archive else "input-check" if args.verify_inputs else "full"
    execution = Run(args, "linguistic", scope)
    with execution.execute():
        if args.verify_archive:
            deep_archive_check()
            print("Completed deep BRAIN-01 and TR-01 bundle integrity check", flush=True)
        elif args.verify_inputs:
            inputs = load(include_alpha=True)
            print(f"Verified {len(inputs.features)} language/TR rows and {len(inputs.oof)} unshifted evaluations", flush=True)
        else:
            run(args, execution.reports, execution.private)


def run(args: argparse.Namespace, public_dir: Path, private_dir: Path) -> None:
    spec,b,data,oof,words,scores,contrib = load(include_alpha=True)
    print("Consumed BRAIN-01 and TR-01 inputs verified", flush=True)
    fits, prep, verified = [],[],[]
    with threadpool_limits(limits=args.threads):
        language_analysis(spec,data,words,scores,contrib,public_dir=public_dir,private_dir=private_dir)
        temporal_analysis(spec,data,oof,b.responses,contrib,public_dir=public_dir,private_dir=private_dir)
        for scope, languages, layer in populations(spec,tuple(b.responses)):
            for condition in ("WITHIN","ACROSS"):
                frame,diagnostics = run_group(b,data,spec,languages,condition,layer,scope,args.backend,cache_root=private_dir)
                validate_predictions(frame,languages)
                if scope=="full":
                    verified.append(replay(frame,oof))
                fits.append(frame)
                prep.append(diagnostics)
                print(f"{scope} {condition} L{layer}: {len(frame)} validated rows",flush=True)
        frame = pd.concat(fits,ignore_index=True)
        write_encoding(frame,pd.concat(prep,ignore_index=True),verified,spec,public_dir=public_dir,private_dir=private_dir)
    manifest = {
        "status":"complete", "analysis_spec_sha256":SPEC_SHA, "backend":args.backend,"threads":args.threads,
        "versions":{"python":platform.python_version(),"numpy":np.__version__,"pandas":pd.__version__,"scipy":scipy.__version__},
        "brain01_manifest_sha256":digest(baseline_reports()/"run_manifest.json"),
        "tr01_manifest_sha256":digest(temporal_reports()/"run_manifest.json"),
        "verified_inventory":{"languages":len(b.responses),"participants":sum(len(r.participant_ids) for r in b.responses.values()),
                              "language_TRs":len(data),"strict_OOF_rows":len(oof),"new_OOF_rows":len(frame)},
        "public_csv_sha256":{f.name:digest(f) for f in sorted(public_dir.glob("*.csv"))},
        "local_output_sha256":{name:digest(private_dir/name) for name in (
            "language_inventory_exact.csv","baseline_participant_errors.csv.gz","temporal_join.csv.gz",
            "oof_predictions.csv.gz","feature_preprocessing_folds.csv.gz")},
        "implementation_sha256":{f.name:digest(f) for f in sorted(Path(__file__).parent.glob("*.py"))},
        "baseline_replay":verified,
    }
    write_json(public_dir/"run_manifest.json", manifest)


if __name__=="__main__":
    main()
