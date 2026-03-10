from __future__ import annotations

import time

from .backends import TorchHHBackend
from .benchmarks import BenchmarkFactory
from .fitting import FitConfig
from .pipeline import FamilyInferencePipeline, PipelineConfig


def run_benchmark_metrics() -> dict[str, float]:
    backend = TorchHHBackend()
    factory = BenchmarkFactory()
    config = PipelineConfig(
        shortlist_size=6,
        top_k=3,
        fit=FitConfig(population_size=1, refine_starts=1, coordinate_rounds=0, gradient_steps=0, seed=0),
    )
    pipeline = FamilyInferencePipeline(backend, config)
    metrics: dict[str, float] = {}
    start = time.perf_counter()
    correct = 0
    holdout_losses = []
    for name in factory.names():
        case = factory.build(name, backend)
        case_start = time.perf_counter()
        report = pipeline.run(case.dataset)
        top_family = report.ranked_families[0]
        is_correct = 1.0 if top_family.motif_id == case.ground_truth_motif_id else 0.0
        correct += int(is_correct)
        holdout_losses.append(top_family.holdout_total_loss)
        metrics[f"{name}_protocol_adequacy"] = round(report.protocol_assessment.adequacy_score, 6)
        metrics[f"{name}_confidence_score"] = round(report.family_assessments[top_family.rank].support_score, 6)
        metrics[f"{name}_top1_correct"] = is_correct
        metrics[f"{name}_holdout_loss"] = round(top_family.holdout_total_loss, 6)
        metrics[f"{name}_runtime_s"] = round(time.perf_counter() - case_start, 6)
    metrics["top1_accuracy"] = correct / len(factory.names())
    metrics["mean_holdout_loss"] = round(sum(holdout_losses) / len(holdout_losses), 6)
    metrics["total_runtime_s"] = round(time.perf_counter() - start, 6)
    return metrics
