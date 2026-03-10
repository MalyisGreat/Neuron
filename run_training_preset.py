from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hh_family_inference.complete_run import run_complete_workflow
from hh_family_inference.presets import load_complete_run_preset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a prepared hh_family_inference training preset.")
    parser.add_argument(
        "--preset",
        type=Path,
        default=ROOT / "training_presets" / "dandi_000570_sub-1029212302_ready.json",
        help="Path to a JSON preset file.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    config = load_complete_run_preset(args.preset)
    summary = run_complete_workflow(config)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
