from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hh_family_inference.public_source_scan import PublicSourceScanConfig, run_public_source_scan


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Scan local NWB public sources and rank them for future HH-family benchmarks.")
    parser.add_argument(
        "--scan-root",
        type=Path,
        default=ROOT / "real_data" / "dandi_000570" / "0.230706.1630",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "runs" / "public_source_scan",
    )
    parser.add_argument("--max-sweeps", type=int, default=4)
    parser.add_argument("--downsample-factor", type=int, default=10)
    parser.add_argument("--current-scale", type=float, default=1.0)
    parser.add_argument("--export-presets-dir", type=Path, default=None)
    parser.add_argument("--export-top-k", type=int, default=0)
    parser.add_argument("--preset-output-root", type=Path, default=None)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    summary = run_public_source_scan(
        PublicSourceScanConfig(
            scan_root=args.scan_root,
            output_root=args.output_root,
            max_sweeps=args.max_sweeps,
            downsample_factor=args.downsample_factor,
            current_scale=args.current_scale,
            export_presets_dir=args.export_presets_dir,
            export_top_k=args.export_top_k,
            preset_output_root=args.preset_output_root,
        )
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
