from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from .adapters import BluePyOptBaselineAdapter, SBIAdapter, dependency_status
from .assessment import (
    FamilyAssessment,
    ImprovementOpportunity,
    ProtocolAssessment,
    assess_family_support,
    assess_protocol_set,
    prioritize_improvements,
)
from .diagnostics import collect_runtime_environment
from .features import DatasetFeatures, extract_dataset_features
from .fitting import FitConfig, FittedMotifFamily, MotifFamilyFitter
from .ir import CandidateFamilyMember, DatasetBundle, json_ready
from .library import build_curated_library
from .retrieval import MotifRetriever, RetrievalCandidate


@dataclass(frozen=True)
class EscalationConfig:
    top_n: int = 0
    score_tolerance: float = 0.0
    fit: FitConfig = field(default_factory=FitConfig)


@dataclass(frozen=True)
class PipelineConfig:
    shortlist_size: int = 6
    retrieval_diversity_bonus: float = 0.0
    top_k: int = 3
    fit: FitConfig = FitConfig()
    escalation: EscalationConfig | None = None


@dataclass(frozen=True)
class FamilyInferenceReport:
    dataset_id: str
    dataset_features: DatasetFeatures
    protocol_assessment: ProtocolAssessment
    retrieval_candidates: tuple[RetrievalCandidate, ...]
    ranked_families: tuple[CandidateFamilyMember, ...]
    family_assessments: Mapping[int, FamilyAssessment]
    improvement_opportunities: tuple[ImprovementOpportunity, ...]
    baseline_plan: Mapping[str, Any]
    scientific_caveats: tuple[str, ...]
    metadata: Mapping[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "dataset_features": json_ready(self.dataset_features),
            "protocol_assessment": json_ready(self.protocol_assessment),
            "retrieval_candidates": json_ready(self.retrieval_candidates),
            "ranked_families": json_ready(self.ranked_families),
            "family_assessments": json_ready(self.family_assessments),
            "improvement_opportunities": json_ready(self.improvement_opportunities),
            "baseline_plan": json_ready(self.baseline_plan),
            "scientific_caveats": json_ready(self.scientific_caveats),
            "metadata": json_ready(self.metadata),
        }


class FamilyInferencePipeline:
    def __init__(
        self,
        backend,
        config: PipelineConfig | None = None,
        progress_callback=None,
    ) -> None:
        self._backend = backend
        self._config = config or PipelineConfig()
        self._library = build_curated_library()
        self._retriever = MotifRetriever(self._library)
        self._progress_callback = progress_callback
        self._fitter = MotifFamilyFitter(backend, self._config.fit, progress_callback=self._emit_progress)
        self._bluepyopt = BluePyOptBaselineAdapter()
        self._sbi = SBIAdapter()

    def run(self, dataset: DatasetBundle) -> FamilyInferenceReport:
        selection_dataset = dataset.training_view()
        selection_features = extract_dataset_features(selection_dataset)
        selection_protocol_assessment = assess_protocol_set(selection_dataset)
        dataset_features = extract_dataset_features(dataset)
        protocol_assessment = assess_protocol_set(dataset)
        retrieval_candidates = self._retriever.shortlist(
            selection_features,
            limit=self._config.shortlist_size,
            diversity_bonus=self._config.retrieval_diversity_bonus,
        )
        candidate_fits: list[tuple[RetrievalCandidate, tuple[FittedMotifFamily, ...]]] = []
        for candidate in retrieval_candidates:
            self._emit_progress(
                "candidate_fit_started",
                dataset_id=dataset.cell_id,
                motif_id=candidate.motif.motif_id,
                retrieval_score=float(candidate.score),
            )
            families = self._fitter.fit_with_pruning(dataset, candidate.motif, candidate.score)
            candidate_fits.append((candidate, families))
            self._emit_progress(
                "candidate_fit_completed",
                dataset_id=dataset.cell_id,
                motif_id=candidate.motif.motif_id,
                family_variants=[family.motif.motif_id for family in families],
                best_ranking_score=float(min(family.ranking_score for family in families)),
            )
        candidate_fits = self._escalate_top_candidates(dataset, candidate_fits)
        fitted = [family for _, families in candidate_fits for family in families]
        fitted.sort(key=lambda family: family.ranking_score)
        fitted, collapsed_variants = self._collapse_equivalent_families(fitted)
        ranked = tuple(self._to_candidate_member(index + 1, family) for index, family in enumerate(fitted[: self._config.top_k]))
        family_assessments = {
            family.rank: assess_family_support(dataset_features, protocol_assessment, family) for family in ranked
        }
        dependency_snapshot = tuple(status.__dict__ for status in dependency_status())
        improvement_opportunities = prioritize_improvements(
            protocol_assessment=protocol_assessment,
            selection_protocol_assessment=selection_protocol_assessment,
            ranked_families=ranked,
            family_assessments=family_assessments,
            optional_dependencies=dependency_snapshot,
        )
        baseline_plan = self._build_baseline_plan(dataset, fitted, retrieval_candidates)
        scientific_caveats = self._scientific_caveats(dataset, protocol_assessment, ranked)
        metadata = {
            "backend": self._backend.name,
            "train_sweeps": len(dataset.training_sweeps() or dataset.sweeps),
            "holdout_sweeps": len(dataset.holdout_sweeps()),
            "train_protocol_ids": tuple(sweep.protocol.protocol_id for sweep in dataset.training_sweeps() or dataset.sweeps),
            "holdout_protocol_ids": tuple(sweep.protocol.protocol_id for sweep in dataset.holdout_sweeps()),
            "selection_scope": "training_only",
            "selection_protocol_ids": tuple(sweep.protocol.protocol_id for sweep in selection_dataset.sweeps),
            "selection_dataset_features": json_ready(selection_features),
            "selection_protocol_assessment": json_ready(selection_protocol_assessment),
            "fit_config": json_ready(self._config.fit),
            "retrieval_diversity_bonus": self._config.retrieval_diversity_bonus,
            "escalation_config": json_ready(self._config.escalation),
            "runtime_environment": collect_runtime_environment(),
            "optional_dependencies": list(dependency_snapshot),
            "collapsed_equivalent_variants": collapsed_variants,
            "stages": (
                "ingest",
                "qc_and_features",
                "protocol_assessment",
                "retrieval",
                "fit",
                "prune_and_refit",
                "heldout_evaluation",
                "uncertainty_and_reporting",
            ),
        }
        return FamilyInferenceReport(
            dataset_id=dataset.cell_id,
            dataset_features=dataset_features,
            protocol_assessment=protocol_assessment,
            retrieval_candidates=retrieval_candidates,
            ranked_families=ranked,
            family_assessments=family_assessments,
            improvement_opportunities=improvement_opportunities,
            baseline_plan=baseline_plan,
            scientific_caveats=scientific_caveats,
            metadata=metadata,
        )

    def _escalate_top_candidates(
        self,
        dataset: DatasetBundle,
        candidate_fits: list[tuple[RetrievalCandidate, tuple[FittedMotifFamily, ...]]],
    ) -> list[tuple[RetrievalCandidate, tuple[FittedMotifFamily, ...]]]:
        escalation = self._config.escalation
        if escalation is None or escalation.top_n <= 0 or not candidate_fits:
            return candidate_fits
        ranked_candidates = sorted(
            enumerate(candidate_fits),
            key=lambda item: min(family.ranking_score for family in item[1][1]),
        )
        self._emit_progress(
            "adaptive_refit_started",
            dataset_id=dataset.cell_id,
            top_n=min(escalation.top_n, len(candidate_fits)),
            score_tolerance=float(escalation.score_tolerance),
            escalation_population_size=escalation.fit.population_size,
            escalation_refine_starts=escalation.fit.refine_starts,
            escalation_coordinate_rounds=escalation.fit.coordinate_rounds,
        )
        escalation_fitter = MotifFamilyFitter(self._backend, escalation.fit, progress_callback=self._emit_progress)
        updated = list(candidate_fits)
        selected = ranked_candidates[: escalation.top_n]
        if selected and escalation.score_tolerance > 0.0:
            cutoff_score = min(family.ranking_score for family in selected[-1][1][1])
            for extra in ranked_candidates[escalation.top_n :]:
                extra_score = min(family.ranking_score for family in extra[1][1])
                if extra_score - cutoff_score <= escalation.score_tolerance:
                    selected.append(extra)
        for rank_index, (candidate_index, (candidate, families)) in enumerate(selected, start=1):
            previous_best = min(family.ranking_score for family in families)
            self._emit_progress(
                "adaptive_refit_candidate_started",
                dataset_id=dataset.cell_id,
                motif_id=candidate.motif.motif_id,
                candidate_rank=rank_index,
                previous_best_ranking_score=float(previous_best),
            )
            escalated_families = escalation_fitter.fit_with_pruning(dataset, candidate.motif, candidate.score)
            escalated_best = min(family.ranking_score for family in escalated_families)
            accepted = escalated_best <= previous_best
            if accepted:
                updated[candidate_index] = (candidate, escalated_families)
            self._emit_progress(
                "adaptive_refit_candidate_completed",
                dataset_id=dataset.cell_id,
                motif_id=candidate.motif.motif_id,
                candidate_rank=rank_index,
                previous_best_ranking_score=float(previous_best),
                escalated_best_ranking_score=float(escalated_best),
                accepted=accepted,
            )
        return updated

    def _collapse_equivalent_families(
        self,
        fitted: list[FittedMotifFamily],
    ) -> tuple[list[FittedMotifFamily], tuple[dict[str, Any], ...]]:
        retained_best: dict[tuple[str, ...], FittedMotifFamily] = {}
        collapsed: list[dict[str, Any]] = []
        for family in fitted:
            parameter_signature = tuple(sorted(family.best_parameters))
            signature = (*family.retained_channels, *parameter_signature)
            existing = retained_best.get(signature)
            if existing is None:
                retained_best[signature] = family
                continue
            winner, loser = (family, existing) if family.ranking_score < existing.ranking_score else (existing, family)
            retained_best[signature] = winner
            collapsed.append(
                {
                    "signature": signature,
                    "kept": winner.motif.motif_id,
                    "dropped": loser.motif.motif_id,
                    "kept_score": winner.ranking_score,
                    "dropped_score": loser.ranking_score,
                }
            )
        unique = sorted(retained_best.values(), key=lambda family: family.ranking_score)
        return unique, tuple(collapsed)

    def _to_candidate_member(self, rank: int, family: FittedMotifFamily) -> CandidateFamilyMember:
        generalization_gap = max(0.0, family.holdout_breakdown.total - family.train_breakdown.total)
        metrics = {
            "ranking_score": family.ranking_score,
            "internal_validation_gap": float(family.diagnostics.get("internal_validation_gap", 0.0)),
            "search_seed": float(family.diagnostics.get("search_seed", 0.0)),
            "complexity_penalty": float(family.diagnostics.get("complexity_penalty", 0.0)),
            "complexity_support_score": float(family.diagnostics.get("complexity_support_score", 0.0)),
            "complexity_penalty_multiplier": float(family.diagnostics.get("complexity_penalty_multiplier", 1.0)),
            "train_waveform": family.train_breakdown.waveform,
            "train_feature": family.train_breakdown.feature,
            "train_spike_timing": family.train_breakdown.spike_timing,
            "holdout_waveform": family.holdout_breakdown.waveform,
            "holdout_feature": family.holdout_breakdown.feature,
            "holdout_spike_timing": family.holdout_breakdown.spike_timing,
        }
        for tag in ("delay", "rebound", "adaptation", "bursting"):
            metrics[f"evidence_support_{tag}"] = float(family.diagnostics.get(f"evidence_support_{tag}", 0.0))
        return CandidateFamilyMember(
            rank=rank,
            motif_id=family.motif.motif_id,
            backend_name=family.backend_name,
            retrieval_score=family.retrieval_score,
            train_total_loss=family.train_breakdown.total,
            holdout_total_loss=family.holdout_breakdown.total,
            generalization_gap=generalization_gap,
            metrics=metrics,
            best_parameters=family.best_parameters,
            posterior_intervals=family.posterior_intervals,
            weakly_constrained_parameters=family.weakly_constrained_parameters,
            posterior_samples=family.posterior_samples,
            fitted_model=family.fitted_model,
            retained_channels=family.retained_channels,
            pruned_channels=family.pruned_channels,
            channel_support=family.channel_support,
            notes=(family.motif.description,),
        )

    def _build_baseline_plan(
        self,
        dataset: DatasetBundle,
        fitted_families: list[FittedMotifFamily],
        retrieval_candidates: tuple[RetrievalCandidate, ...],
    ) -> dict[str, Any]:
        bluepyopt_recipe = None
        sbi_recipe = None
        motif = fitted_families[0].motif if fitted_families else (retrieval_candidates[0].motif if retrieval_candidates else None)
        if motif is not None:
            bluepyopt_recipe = self._bluepyopt.build_baseline_recipe(dataset, motif)
            sbi_recipe = self._sbi.build_prior_spec(motif)
        return {
            "bluepyopt": {"available": self._bluepyopt.available(), "recipe": bluepyopt_recipe},
            "sbi": {"available": self._sbi.available(), "prior_spec": sbi_recipe},
        }

    def _scientific_caveats(
        self,
        dataset: DatasetBundle,
        protocol_assessment: ProtocolAssessment,
        ranked_families: tuple[CandidateFamilyMember, ...],
    ) -> tuple[str, ...]:
        caveats = [
            "This workflow returns a ranked family of HH-style explanations, not a proof of the true biological channel inventory.",
            "Current-clamp voltage recordings only partly identify conductance structure unless the protocol set is sufficiently rich and priors are strong.",
        ]
        if not dataset.holdout_sweeps():
            caveats.append("No held-out sweeps were supplied, so generalization estimates are weaker than intended.")
        if protocol_assessment.adequacy_score < 0.75:
            caveats.append("Protocol richness is limited, so channel-selection confidence should remain conservative.")
        if ranked_families and ranked_families[0].weakly_constrained_parameters:
            caveats.append("The top family still contains weakly constrained parameters; interpret them as a family-level uncertainty region, not a precise truth.")
        return tuple(caveats)

    def _emit_progress(self, message: str, **payload: Any) -> None:
        if self._progress_callback is None:
            return
        self._progress_callback(message, **payload)
