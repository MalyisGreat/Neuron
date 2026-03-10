from __future__ import annotations

from .pipeline import FamilyInferenceReport


def render_markdown_report(report: FamilyInferenceReport) -> str:
    lines: list[str] = []
    lines.append(f"# HH Family Inference Report: {report.dataset_id}")
    lines.append("")
    lines.append("## Executive Summary")
    top_family = report.ranked_families[0] if report.ranked_families else None
    if top_family is None:
        lines.append("- No candidate families were produced.")
    else:
        assessment = report.family_assessments.get(top_family.rank)
        lines.append(f"- Top family: `{top_family.motif_id}`")
        lines.append(f"- Train loss: `{top_family.train_total_loss:.4f}`")
        lines.append(f"- Hold-out loss: `{top_family.holdout_total_loss:.4f}`")
        lines.append(f"- Generalization gap: `{top_family.generalization_gap:.4f}`")
        if assessment is not None:
            lines.append(f"- Confidence: `{assessment.confidence_label}` (`{assessment.support_score:.2f}`)")
    lines.append("")
    lines.append("## Dataset Split")
    train_protocol_ids = tuple(report.metadata.get("train_protocol_ids", ()))
    holdout_protocol_ids = tuple(report.metadata.get("holdout_protocol_ids", ()))
    selection_protocol_ids = tuple(report.metadata.get("selection_protocol_ids", ()))
    lines.append(f"- Training protocols: `{list(train_protocol_ids)}`")
    lines.append(f"- Hold-out protocols: `{list(holdout_protocol_ids)}`")
    lines.append(f"- Selection protocols used for retrieval/fitting: `{list(selection_protocol_ids)}`")
    lines.append("")
    lines.append("## Protocol Assessment")
    protocol = report.protocol_assessment
    lines.append(f"- Adequacy score: `{protocol.adequacy_score:.2f}`")
    lines.append(f"- Protocol counts: `{dict(protocol.protocol_type_counts)}`")
    lines.append(f"- Hold-out sweeps present: `{protocol.has_holdout}`")
    lines.append(f"- Dynamic range: `{protocol.dynamic_range_current:.3f}`")
    selection_protocol = report.metadata.get("selection_protocol_assessment", {})
    if selection_protocol:
        lines.append(
            f"- Training-only adequacy used for selection: `{selection_protocol.get('adequacy_score', 0.0):.2f}`"
        )
    if protocol.warnings:
        lines.append("- Warnings:")
        for warning in protocol.warnings:
            lines.append(f"  - {warning}")
    if protocol.recommendations:
        lines.append("- Recommendations:")
        for recommendation in protocol.recommendations:
            lines.append(f"  - {recommendation}")
    lines.append("")
    lines.append("## Retrieval")
    for candidate in report.retrieval_candidates:
        lines.append(f"- `{candidate.motif.motif_id}` score `{candidate.score:.3f}`: {', '.join(candidate.reasons)}")
    lines.append("")
    lines.append("## Ranked Families")
    for family in report.ranked_families:
        assessment = report.family_assessments.get(family.rank)
        lines.append(
            f"- Rank {family.rank}: `{family.motif_id}` | train `{family.train_total_loss:.4f}` | hold-out `{family.holdout_total_loss:.4f}`"
        )
        lines.append(
            f"  - Ranking score `{family.metrics.get('ranking_score', 0.0):.4f}` | complexity penalty `{family.metrics.get('complexity_penalty', 0.0):.4f}` | evidence support `{family.metrics.get('complexity_support_score', 0.0):.2f}`"
        )
        if family.pruned_channels:
            lines.append(f"  - Pruned channels: {', '.join(family.pruned_channels)}")
        if family.retained_channels:
            lines.append(f"  - Retained channels: {', '.join(family.retained_channels)}")
        if family.weakly_constrained_parameters:
            lines.append(
                "  - Weakly constrained: " + ", ".join(family.weakly_constrained_parameters)
            )
        if assessment is not None and assessment.strengths:
            lines.append("  - Strengths: " + "; ".join(assessment.strengths))
        if assessment is not None and assessment.warnings:
            lines.append("  - Warnings: " + "; ".join(assessment.warnings))
    lines.append("")
    lines.append("## Baselines And External Hooks")
    bluepyopt = report.baseline_plan["bluepyopt"]
    lines.append(f"- BluePyOpt direct baseline: `{bluepyopt['available']}` available")
    recipe = bluepyopt.get("recipe", {})
    if recipe:
        lines.append(f"- BluePyOpt ephys helper path: `{recipe.get('ephys_available', False)}` available")
    result = bluepyopt.get("result")
    if isinstance(result, dict):
        if result.get("status") == "skipped":
            lines.append(f"- Measured BluePyOpt baseline skipped: `{result.get('reason', 'unknown reason')}`")
        else:
            lines.append(
                f"- Measured BluePyOpt baseline: train `{result.get('train_total_loss', 0.0):.4f}` | hold-out `{result.get('holdout_total_loss', 0.0):.4f}`"
            )
            lines.append(
                f"- Baseline delta vs pipeline hold-out: `{result.get('delta_holdout_vs_pipeline', 0.0):.4f}`"
            )
            if bluepyopt.get("result_path"):
                lines.append(f"- Baseline result path: `{bluepyopt['result_path']}`")
    lines.append(f"- SBI prior spec: `{report.baseline_plan['sbi']['available']}` available")
    lines.append(f"- Optional dependency summary captured for `{len(report.metadata.get('optional_dependencies', []))}` tools")
    runtime = report.metadata.get("runtime_environment", {})
    if runtime:
        lines.append(f"- Runtime platform: `{runtime.get('platform', 'unknown')}`")
        lines.append(f"- Torch: `{runtime.get('torch_version', 'unknown')}` | CUDA available: `{runtime.get('cuda_available', False)}`")
    collapsed = report.metadata.get("collapsed_equivalent_variants", ())
    if collapsed:
        lines.append(f"- Collapsed equivalent variants: `{len(collapsed)}`")
    lines.append("")
    artifacts = report.metadata.get("artifacts", {})
    if artifacts:
        lines.append("## Saved Figures")
        lines.append(f"- Artifact directory: `{artifacts.get('artifacts_dir', '')}`")
        for requirement in artifacts.get("graph_requirements", ()):
            status = "saved" if requirement.get("generated") else requirement.get("status", "pending")
            file_path = requirement.get("file", "")
            suffix = f" -> `{file_path}`" if file_path else ""
            lines.append(f"- `{requirement.get('id', 'graph')}`: {status}{suffix}")
        lines.append("")
    two_stage = report.metadata.get("two_stage_templates", {})
    if two_stage:
        summary = two_stage.get("summary", {})
        ranked = summary.get("ranked_templates", [])
        lines.append("## Two-Stage Template Follow-up")
        lines.append(f"- JSON: `{two_stage.get('json_path', '')}`")
        lines.append(f"- Markdown: `{two_stage.get('markdown_path', '')}`")
        if ranked:
            top_template = ranked[0]
            lines.append(
                f"- Top template: `{top_template.get('template_id', '')}` via `{top_template.get('surrogate_motif_id', '')}` | hold-out `{top_template.get('holdout_total_loss', 0.0):.4f}`"
            )
            lines.append(
                f"- Delta vs stage 1 hold-out: `{top_template.get('holdout_delta_vs_stage1', 0.0):.4f}` | mode `{top_template.get('execution_mode', '')}`"
            )
        lines.append("")
    if report.improvement_opportunities:
        lines.append("## Priority Improvements")
        for opportunity in report.improvement_opportunities:
            lines.append(
                f"- `{opportunity.title}` | importance `{opportunity.importance:.2f}` | {opportunity.why}"
            )
            lines.append(f"  - Expected benefit: {opportunity.expected_benefit}")
            for action in opportunity.recommended_actions[:3]:
                lines.append(f"  - Next: {action}")
        lines.append("")
    lines.append("## Scientific Caveats")
    for caveat in report.scientific_caveats:
        lines.append(f"- {caveat}")
    return "\n".join(lines) + "\n"
