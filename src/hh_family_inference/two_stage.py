from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping

from .fitting import FitConfig, FittedMotifFamily, MotifFamilyFitter
from .library import build_curated_library
from .pipeline import FamilyInferenceReport
from .templates import StrongBaseTemplate, build_stronger_template_library


@dataclass(frozen=True)
class TwoStageTemplateConfig:
    stage1_top_n: int = 2
    template_limit: int = 4
    top_k: int = 3
    fit: FitConfig = field(default_factory=lambda: FitConfig(population_size=6, refine_starts=2, coordinate_rounds=1, use_passive_seed=True))


@dataclass(frozen=True)
class TwoStageTemplateCandidate:
    template_id: str
    label: str
    base_motif_id: str
    score: float
    anchor_motif_id: str
    reasons: tuple[str, ...]
    morphology_kind: str
    execution_mode: str


@dataclass(frozen=True)
class TwoStageRankedTemplate:
    rank: int
    template_id: str
    label: str
    base_motif_id: str
    surrogate_motif_id: str
    ranking_score: float
    retrieval_score: float
    train_total_loss: float
    holdout_total_loss: float
    generalization_gap: float
    holdout_delta_vs_stage1: float
    retained_channels: tuple[str, ...]
    pruned_channels: tuple[str, ...]
    weakly_constrained_parameters: tuple[str, ...]
    best_parameters: Mapping[str, float]
    diagnostics: Mapping[str, float]
    morphology_kind: str
    execution_mode: str
    preferred_backends: tuple[str, ...]
    section_groups: Mapping[str, Mapping[str, float]]
    region_scale_priors: Mapping[str, Mapping[str, float]]
    template_tags: tuple[str, ...]


@dataclass(frozen=True)
class TwoStageTemplateReport:
    dataset_id: str
    stage1_top_family: str
    stage1_holdout_loss: float
    template_candidates: tuple[TwoStageTemplateCandidate, ...]
    ranked_templates: tuple[TwoStageRankedTemplate, ...]
    notes: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "stage1_top_family": self.stage1_top_family,
            "stage1_holdout_loss": self.stage1_holdout_loss,
            "template_candidates": [candidate.__dict__ for candidate in self.template_candidates],
            "ranked_templates": [
                {
                    **template.__dict__,
                    "retained_channels": list(template.retained_channels),
                    "pruned_channels": list(template.pruned_channels),
                    "weakly_constrained_parameters": list(template.weakly_constrained_parameters),
                    "preferred_backends": list(template.preferred_backends),
                    "template_tags": list(template.template_tags),
                }
                for template in self.ranked_templates
            ],
            "notes": list(self.notes),
        }


def run_two_stage_template_followup(
    dataset,
    stage1_report: FamilyInferenceReport,
    backend,
    config: TwoStageTemplateConfig | None = None,
    *,
    progress_callback: Callable[[str, Any], None] | None = None,
) -> TwoStageTemplateReport:
    resolved_config = config or TwoStageTemplateConfig()
    template_library = build_stronger_template_library()
    motif_library = {motif.motif_id: motif for motif in build_curated_library()}
    stage1_top = stage1_report.ranked_families[0] if stage1_report.ranked_families else None
    if stage1_top is None:
        return TwoStageTemplateReport(
            dataset_id=dataset.cell_id,
            stage1_top_family="",
            stage1_holdout_loss=0.0,
            template_candidates=(),
            ranked_templates=(),
            notes=("Stage 1 produced no families, so the stronger template follow-up was skipped.",),
        )

    candidates = _shortlist_templates(stage1_report, template_library, resolved_config.template_limit, resolved_config.stage1_top_n)
    fitter = MotifFamilyFitter(backend, resolved_config.fit, progress_callback=progress_callback)
    ranked: list[TwoStageRankedTemplate] = []
    for candidate in candidates:
        template = next(item for item in template_library if item.template_id == candidate.template_id)
        if progress_callback is not None:
            progress_callback(
                "two_stage_template_fit_started",
                dataset_id=dataset.cell_id,
                template_id=template.template_id,
                surrogate_base_motif=template.base_motif_id,
                retrieval_score=float(candidate.score),
            )
        surrogate_motif = template.project_to_surrogate(motif_library)
        fitted_families = fitter.fit_with_pruning(dataset, surrogate_motif, candidate.score)
        best_family = min(fitted_families, key=lambda family: family.ranking_score)
        ranked.append(
            _to_ranked_template(
                template=template,
                family=best_family,
                stage1_holdout_loss=stage1_top.holdout_total_loss,
            )
        )
        if progress_callback is not None:
            progress_callback(
                "two_stage_template_fit_completed",
                dataset_id=dataset.cell_id,
                template_id=template.template_id,
                surrogate_motif_id=best_family.motif.motif_id,
                ranking_score=float(best_family.ranking_score),
                holdout_loss=float(best_family.holdout_breakdown.total),
            )
    ranked.sort(key=lambda item: item.ranking_score)
    top_ranked = tuple(replace(item, rank=index + 1) for index, item in enumerate(ranked[: resolved_config.top_k]))
    notes = [
        "Stage 1 remains the reduced-model retrieval screen; stage 2 applies stronger template-backed priors before any future NEURON-scale execution.",
        "Stage 2 retrieval uses the training-only selection features already computed in stage 1, so the external holdout remains untouched during template selection.",
    ]
    if backend.name != "neuron":
        notes.append(
            "These stage-2 results are surrogate projections of stronger templates onto the currently available backend. Full region-wise execution still requires NEURON or another richer backend."
        )
    return TwoStageTemplateReport(
        dataset_id=dataset.cell_id,
        stage1_top_family=stage1_top.motif_id,
        stage1_holdout_loss=stage1_top.holdout_total_loss,
        template_candidates=candidates,
        ranked_templates=top_ranked,
        notes=tuple(notes),
    )


def render_two_stage_markdown(report: TwoStageTemplateReport) -> str:
    lines = [f"# Two-Stage Template Follow-up: {report.dataset_id}", ""]
    lines.append("## Summary")
    lines.append(f"- Stage-1 top family: `{report.stage1_top_family}`")
    lines.append(f"- Stage-1 hold-out loss: `{report.stage1_holdout_loss:.4f}`")
    lines.append("")
    lines.append("## Template Candidates")
    for candidate in report.template_candidates:
        lines.append(
            f"- `{candidate.template_id}` | anchor `{candidate.anchor_motif_id}` | score `{candidate.score:.3f}` | {', '.join(candidate.reasons)}"
        )
    lines.append("")
    lines.append("## Ranked Templates")
    for template in report.ranked_templates:
        lines.append(
            f"- Rank {template.rank}: `{template.template_id}` via `{template.surrogate_motif_id}` | train `{template.train_total_loss:.4f}` | hold-out `{template.holdout_total_loss:.4f}` | delta vs stage 1 `{template.holdout_delta_vs_stage1:.4f}`"
        )
        lines.append(
            f"  - Ranking `{template.ranking_score:.4f}` | retrieval `{template.retrieval_score:.3f}` | mode `{template.execution_mode}` | preferred backends `{list(template.preferred_backends)}`"
        )
    lines.append("")
    lines.append("## Notes")
    for note in report.notes:
        lines.append(f"- {note}")
    return "\n".join(lines) + "\n"


def _shortlist_templates(
    stage1_report: FamilyInferenceReport,
    template_library: tuple[StrongBaseTemplate, ...],
    limit: int,
    stage1_top_n: int,
) -> tuple[TwoStageTemplateCandidate, ...]:
    selection_features = dict(stage1_report.metadata.get("selection_dataset_features", {}).get("summary", {}))
    selection_protocol = dict(stage1_report.metadata.get("selection_protocol_assessment", {}))
    top_families = stage1_report.ranked_families[:stage1_top_n]
    candidates: list[TwoStageTemplateCandidate] = []
    for template in template_library:
        score = 0.0
        reasons: list[str] = []
        anchor = top_families[0].motif_id if top_families else template.base_motif_id
        for family in top_families:
            family_score = 0.0
            if family.motif_id == template.base_motif_id:
                family_score += 3.0
                reasons.append(f"stage-1 motif match={family.motif_id}")
                anchor = family.motif_id
            elif set(template.template_tags).intersection(_motif_tokens(family.motif_id)):
                family_score += 1.2
                reasons.append(f"tag overlap with stage-1 family `{family.motif_id}`")
                anchor = family.motif_id
            family_score += max(0.0, 1.0 - 0.25 * (family.rank - 1))
            family_score += 0.05 * family.retrieval_score
            score = max(score, family_score)
        score += _selection_feature_bonus(selection_features, template, reasons)
        if selection_protocol.get("adequacy_score", 0.0) >= 0.75 and template.morphology_kind.startswith("multicompartment"):
            score += 0.25
            reasons.append("training protocol richness is high enough to justify a stronger template")
        score += 0.1 * len(template.region_scale_priors)
        reasons.append(f"template regions={len(template.region_scale_priors)}")
        candidates.append(
            TwoStageTemplateCandidate(
                template_id=template.template_id,
                label=template.label,
                base_motif_id=template.base_motif_id,
                score=float(score),
                anchor_motif_id=anchor,
                reasons=tuple(dict.fromkeys(reasons)),
                morphology_kind=template.morphology_kind,
                execution_mode=template.execution_mode,
            )
        )
    candidates.sort(key=lambda item: item.score, reverse=True)
    return tuple(candidates[:limit])


def _selection_feature_bonus(
    summary: Mapping[str, Any],
    template: StrongBaseTemplate,
    reasons: list[str],
) -> float:
    bonus = 0.0
    mean_latency = float(summary.get("mean_first_spike_latency_ms", 0.0))
    mean_rebound = float(summary.get("mean_rebound_spike_count", 0.0))
    mean_adaptation = float(summary.get("mean_adaptation_ratio", 1.0))
    mean_sag = float(summary.get("mean_sag_ratio", 1.0))
    mean_spikes = float(summary.get("mean_spike_count", 0.0))
    if "delay" in template.template_tags and mean_latency >= 150.0:
        bonus += 0.85
        reasons.append("training traces show delayed firing")
    if "rebound" in template.template_tags and (mean_rebound >= 1.0 or mean_sag < 0.92):
        bonus += 0.9
        reasons.append("training traces show rebound/sag structure")
    if "adaptation" in template.template_tags and mean_adaptation >= 1.2:
        bonus += 0.75
        reasons.append("training traces show adaptation")
    if "bursting" in template.template_tags and mean_spikes >= 3.0:
        bonus += 0.4
        reasons.append("training traces include multi-spike drive")
    if "pyramidal" in template.template_tags and mean_sag < 0.96:
        bonus += 0.2
    return bonus


def _motif_tokens(motif_id: str) -> set[str]:
    return set(motif_id.replace("__", "_").split("_"))


def _to_ranked_template(
    *,
    template: StrongBaseTemplate,
    family: FittedMotifFamily,
    stage1_holdout_loss: float,
) -> TwoStageRankedTemplate:
    return TwoStageRankedTemplate(
        rank=0,
        template_id=template.template_id,
        label=template.label,
        base_motif_id=template.base_motif_id,
        surrogate_motif_id=family.motif.motif_id,
        ranking_score=float(family.ranking_score),
        retrieval_score=float(family.retrieval_score),
        train_total_loss=float(family.train_breakdown.total),
        holdout_total_loss=float(family.holdout_breakdown.total),
        generalization_gap=max(0.0, float(family.holdout_breakdown.total - family.train_breakdown.total)),
        holdout_delta_vs_stage1=float(family.holdout_breakdown.total - stage1_holdout_loss),
        retained_channels=tuple(family.retained_channels),
        pruned_channels=tuple(family.pruned_channels),
        weakly_constrained_parameters=tuple(family.weakly_constrained_parameters),
        best_parameters=dict(family.best_parameters),
        diagnostics=dict(family.diagnostics),
        morphology_kind=template.morphology_kind,
        execution_mode=template.execution_mode,
        preferred_backends=tuple(template.preferred_backends),
        section_groups=dict(template.section_groups),
        region_scale_priors=dict(template.region_scale_priors),
        template_tags=tuple(template.template_tags),
    )
