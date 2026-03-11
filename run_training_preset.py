from __future__ import annotations

import argparse
from dataclasses import replace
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
    parser = argparse.ArgumentParser(description="Run a saved training preset into a timestamped output directory.")
    parser.add_argument("preset_path", nargs="?", type=Path, help="Path to a JSON training preset.")
    parser.add_argument("--preset", dest="preset_option", type=Path, default=None, help="Path to a JSON training preset.")
    parser.add_argument("--output-root", type=Path, default=None, help="Optional override for the preset output root.")
    parser.add_argument("--skip-tests", action="store_true", help="Skip the post-run pytest verification step.")
    parser.add_argument("--seed", type=int, default=None, help="Optional override for the fit seed.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    preset_path = args.preset_option or args.preset_path
    if preset_path is None:
        raise SystemExit("Provide a preset path either positionally or with --preset.")
    config = load_complete_run_preset(preset_path)
    if args.output_root is not None:
        config = replace(config, output_root=args.output_root)
    if args.skip_tests:
        config = replace(config, include_tests=False)
    if args.seed is not None:
        config = replace(config, fit=replace(config.fit, seed=args.seed))
    summary = run_complete_workflow(config)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
