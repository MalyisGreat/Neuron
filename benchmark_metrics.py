from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"

if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from hh_family_inference.metrics import run_benchmark_metrics
from hh_family_inference.visualization import save_benchmark_artifacts


def run_metrics() -> dict[str, float]:
    return run_benchmark_metrics()


def main() -> int:
    output = ROOT / "benchmarks" / "latest-metrics.json"
    if len(sys.argv) > 1 and sys.argv[1] == "--output" and len(sys.argv) > 2:
        output = Path(sys.argv[2]).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    metrics = run_metrics()
    output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    save_benchmark_artifacts(metrics, output)
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
