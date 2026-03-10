from __future__ import annotations

from dataclasses import dataclass
import math

from .features import DatasetFeatures
from .library import MotifTemplate


@dataclass(frozen=True)
class RetrievalCandidate:
    motif: MotifTemplate
    score: float
    reasons: tuple[str, ...]


class MotifRetriever:
    def __init__(self, motif_library: tuple[MotifTemplate, ...]):
        self._motif_library = motif_library

    def shortlist(
        self,
        dataset_features: DatasetFeatures,
        limit: int = 3,
        *,
        diversity_bonus: float = 0.0,
        priority_tags: tuple[str, ...] = ("delay", "rebound", "adaptation", "bursting"),
    ) -> tuple[RetrievalCandidate, ...]:
        candidates = [self._score_motif(dataset_features, motif) for motif in self._motif_library]
        candidates.sort(key=lambda item: item.score, reverse=True)
        if diversity_bonus <= 0.0 or limit <= 1:
            return tuple(candidates[:limit])
        selected: list[RetrievalCandidate] = []
        remaining = list(candidates)
        covered: set[str] = set()
        while remaining and len(selected) < limit:
            best_index = 0
            best_augmented_score = float("-inf")
            for index, candidate in enumerate(remaining):
                unseen = len(set(candidate.motif.tags).intersection(priority_tags) - covered)
                augmented_score = candidate.score + diversity_bonus * unseen
                if augmented_score > best_augmented_score:
                    best_augmented_score = augmented_score
                    best_index = index
            chosen = remaining.pop(best_index)
            selected.append(chosen)
            covered.update(set(chosen.motif.tags).intersection(priority_tags))
        return tuple(selected)

    def _score_motif(self, dataset_features: DatasetFeatures, motif: MotifTemplate) -> RetrievalCandidate:
        reasons: list[str] = []
        summary = dataset_features.summary
        score = 0.0
        has_adaptation = summary["mean_adaptation_ratio"] > 1.2
        has_delay = summary.get("mean_first_spike_latency_ms", 0.0) > 150.0 and summary["mean_spike_count"] > 0
        has_rebound = summary["mean_rebound_spike_count"] >= 1.0
        has_rebound_structure = has_rebound or summary["mean_sag_ratio"] < 0.92
        profile_score = self._profile_similarity_score(summary, motif)
        if profile_score > 0:
            score += profile_score
            reasons.append(f"feature-profile match={profile_score:.2f}")
        if summary["mean_spike_count"] > 0:
            if "spiking" in motif.tags:
                score += 1.5
                reasons.append("target contains spikes")
            else:
                score -= 1.0
        if has_adaptation:
            if "adaptation" in motif.tags:
                score += 1.75
                reasons.append("target adapts across spikes")
            else:
                score -= 0.8
        elif "adaptation" in motif.tags:
            score -= 0.55
            reasons.append("adaptation evidence missing")
        if has_delay:
            if "delay" in motif.tags:
                score += 1.8
                reasons.append("target shows delayed spike onset")
            else:
                score -= 0.7
        elif "delay" in motif.tags:
            score -= 0.8
            reasons.append("delay evidence missing")
        if has_rebound:
            if "rebound" in motif.tags:
                score += 2.0
                reasons.append("target shows rebound spiking")
            else:
                score -= 0.9
        elif "rebound" in motif.tags and not has_rebound_structure:
            score -= 0.7
            reasons.append("rebound evidence missing")
        if summary["mean_sag_ratio"] < 0.92:
            if "rebound" in motif.tags:
                score += 0.5
                reasons.append("hyperpolarizing sweeps show sag/rebound structure")
        if "bursting" in motif.tags and summary["mean_spike_count"] < 2.5:
            score -= 0.35
            reasons.append("bursting evidence missing")
        complexity = max(0, len(motif.channel_names) - 3)
        score -= 0.15 * complexity
        reasons.append(f"complexity penalty={0.15 * complexity:.2f}")
        return RetrievalCandidate(motif=motif, score=score, reasons=tuple(reasons))

    def _profile_similarity_score(self, summary: dict[str, float], motif: MotifTemplate) -> float:
        profile = motif.feature_profile
        if not profile:
            return 0.0
        total = 0.0
        weights = {
            "spike_count": 0.8,
            "first_spike_latency_ms": 0.8,
            "adaptation_ratio": 0.6,
            "rebound_spike_count": 0.9,
        }
        metric_map = {
            "spike_count": "mean_spike_count",
            "first_spike_latency_ms": "mean_first_spike_latency_ms",
            "adaptation_ratio": "mean_adaptation_ratio",
            "rebound_spike_count": "mean_rebound_spike_count",
        }
        used = 0
        for key, motif_value in profile.items():
            summary_key = metric_map.get(key)
            if summary_key is None or summary_key not in summary:
                continue
            target_value = float(summary[summary_key])
            scale = max(1.0, abs(float(motif_value)))
            closeness = math.exp(-abs(target_value - float(motif_value)) / scale)
            total += weights.get(key, 0.5) * closeness
            used += 1
        if used == 0:
            return 0.0
        return total
