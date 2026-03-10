from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hh_family_inference.long_benchmark import LongBenchmarkConfig, default_long_benchmark_scenarios, run_long_benchmark


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a longer repeated-seed benchmark with leakage audits and graph-ready outputs.")
    parser.add_argument("--output-root", type=Path, default=ROOT / "runs" / "long_benchmark")
    parser.add_argument("--synthetic-seed", dest="synthetic_seeds", type=int, action="append", default=[0, 1, 2])
    parser.add_argument("--real-seed", dest="real_seeds", type=int, action="append", default=[0, 1, 2])
    parser.add_argument("--scenario", dest="scenarios", action="append", default=[], help="Optional scenario_id filter.")
    parser.add_argument("--skip-bluepyopt-baseline", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    scenarios = default_long_benchmark_scenarios()
    if args.scenarios:
        selected = set(args.scenarios)
        scenarios = tuple(item for item in scenarios if item.scenario_id in selected)
        if not scenarios:
            raise SystemExit("No matching long benchmark scenarios were selected.")
    summary = run_long_benchmark(
        LongBenchmarkConfig(
            output_root=args.output_root,
            synthetic_seeds=tuple(args.synthetic_seeds),
            real_seeds=tuple(args.real_seeds),
            scenarios=scenarios,
            include_bluepyopt_baseline=not args.skip_bluepyopt_baseline,
        )
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
