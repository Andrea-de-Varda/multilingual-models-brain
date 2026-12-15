"""Run Study I POS-VAL, VAL-8 and VAL-9 without fitting annotation models."""

import argparse
from pathlib import Path
from study_i_common.runs import Run, add_options

from . import external, pos, pos_audit, resources, robustness
from .frozen import LANGUAGES, PILOT


def main() -> None:
    """Offer explicit acquisition and independently resumable experiment commands."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("pos", "val8", "val9", "acquire-pos", "acquire-val8"))
    parser.add_argument("--languages", nargs="+", choices=LANGUAGES, help="Defaults to all 12 Study I languages.")
    parser.add_argument("--pilot", action="store_true", help="Run ro, fr, es and vi in a separate aggregate directory.")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--offline", action="store_true", help="Require existing pinned model files.")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--force", action="store_true")
    add_options(parser)
    args = parser.parse_args()
    if args.batch < 1 or args.threads < 1:
        parser.error("--batch and --threads must be positive")
    if args.pilot and args.languages:
        parser.error("Use --pilot or --languages")
    languages = PILOT if args.pilot else tuple(args.languages or LANGUAGES)
    if len(set(languages)) != len(languages):
        parser.error("Languages must be distinct")
    if args.experiment.startswith("acquire"):
        if args.offline:
            parser.error("Acquisition requires network access")
        if args.experiment == "acquire-pos":
            resources.acquire_pos(languages)
        else:
            resources.acquire_external()
        return
    import torch

    torch.set_num_threads(args.threads)
    if args.experiment == "val8" and (args.pilot or args.languages):
        parser.error("VAL-8 runs the fixed English/Spanish evaluation")
    scope = "pilot" if args.pilot else "full" if set(languages) == set(LANGUAGES) else "-".join(languages)
    name = "pos_eval" if args.experiment == "pos" else args.experiment
    execution = Run(args, name, scope, output=args.output)
    with execution.execute():
        if args.experiment == "val8":
            external.run(args.device, args.offline, args.batch, args.force, execution.reports, private=execution.private)
        elif args.experiment == "pos":
            pos.run(languages, args.device, args.force, execution.reports, private=execution.private)
            pos_audit.audit(languages, execution.reports, private=execution.private)
        else:
            robustness.run(languages, args.device, args.offline, args.batch, args.force,
                           execution.reports, private=execution.private)


if __name__ == "__main__":
    main()
