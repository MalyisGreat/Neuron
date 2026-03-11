from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from .features import DatasetFeatures
from .ir import CandidateFamilyMember, DatasetBundle


@dataclass(frozen=True)
class ProtocolAssessment:
    adequacy_score: float
    protocol_type_counts: Mapping[str, int]
    has_holdout: bool
    has_hyperpolarizing: bool
    has_depolarizing: bool
    has_ramp: bool
    has_noise: bool
    dynamic_range_current: float
    warnings: tuple[str, ...]
    recommendations: tuple[str, ...]


@dataclass(frozen=True)
class FamilyAssessment:
    confidence_label: str
    support_score: float
    warnings: tuple[str, ...]
    strengths: tuple[str, ...]
    recommended_next_protocols: tuple[str, ...]


@dataclass(frozen=True)
class ImprovementOpportunity:
    category: str
    title: str
    importance: float
    why: str
    expected_benefit: str
    recommended_actions: tuple[str, ...]


def assess_protocol_set(dataset: DatasetBundle) -> ProtocolAssessment:
    counts = {"hyperpolarizing": 0, "depolarizing": 0, "ramp": 0, "noise": 0, "other": 0}
    max_current = -np.inf
    min_current = np.inf
    has_holdout = False
    for sweep in dataset.sweeps:
        protocol = sweep.protocol
        has_holdout = has_holdout or protocol.holdout
        max_current = max(max_current, float(np.max(protocol.current)))
        min_current = min(min_current, float(np.min(protocol.current)))
        tags = set(protocol.tags)
        if "hyperpolarizing" in tags or float(np.min(protocol.current)) < 0:
            counts["hyperpolarizing"] += 1
        if "depolarizing" in tags or float(np.max(protocol.current)) > 0:
            counts["depolarizing"] += 1
        if ("hyperpolarizing" not in tags and float(np.min(protocol.current)) >= 0) and (
            "depolarizing" not in tags and float(np.max(protocol.current)) <= 0
        ):
            counts["other"] += 1
        if "ramp" in tags:
            counts["ramp"] += 1
        if "noise" in tags:
            counts["noise"] += 1
    warnings: list[str] = []
    recommendations: list[str] = []
    score = 0.0
    if counts["hyperpolarizing"] > 0:
        score += 0.25
    else:
        warnings.append("No hyperpolarizing protocol detected; passive and rebound behavior will be weakly constrained.")
        recommendations.append("Add at least one hyperpolarizing step sweep.")
    if counts["depolarizing"] > 0:
        score += 0.25
    else:
        warnings.append("No depolarizing protocol detected; spike-generating conductances cannot be constrained.")
        recommendations.append("Add at least one depolarizing step sweep.")
    if counts["ramp"] > 0:
        score += 0.15
    else:
        recommendations.append("Add a ramp protocol to probe threshold and adaptation smoothly.")
    if counts["noise"] > 0:
        score += 0.15
    else:
        recommendations.append("Add a noisy or dynamically rich current injection for stronger identifiability.")
    if has_holdout:
        score += 0.2
    else:
        warnings.append("No held-out sweeps were provided; generalization claims are weaker.")
        recommendations.append("Reserve at least one sweep family as held-out evaluation.")
    dynamic_range = 0.0 if not np.isfinite(max_current - min_current) else float(max_current - min_current)
    if dynamic_range < 2.0:
        warnings.append("Stimulus dynamic range is narrow; multiple conductance families may remain weakly separated.")
        recommendations.append("Increase the range of current amplitudes to span more of the cell's operating regime.")
    else:
        score += 0.1
    return ProtocolAssessment(
        adequacy_score=min(1.0, score),
        protocol_type_counts=counts,
        has_holdout=has_holdout,
        has_hyperpolarizing=counts["hyperpolarizing"] > 0,
        has_depolarizing=counts["depolarizing"] > 0,
        has_ramp=counts["ramp"] > 0,
        has_noise=counts["noise"] > 0,
        dynamic_range_current=dynamic_range,
        warnings=tuple(warnings),
        recommendations=tuple(dict.fromkeys(recommendations)),
    )


def assess_family_support(
    dataset_features: DatasetFeatures,
    protocol_assessment: ProtocolAssessment,
    family: CandidateFamilyMember,
) -> FamilyAssessment:
    warnings: list[str] = []
    strengths: list[str] = []
    score = 0.0
    if family.generalization_gap < 1.0:
        score += 0.3
        strengths.append("Held-out loss closely tracks training loss.")
    else:
        warnings.append("Generalization gap is non-trivial; this family may be overfitting the training sweeps.")
    if not family.weakly_constrained_parameters:
        score += 0.25
        strengths.append("Ensemble uncertainty intervals are tight for the retained parameter set.")
    else:
        warnings.append(
            "Some parameters remain weakly constrained: " + ", ".join(family.weakly_constrained_parameters[:5])
        )
    if protocol_assessment.adequacy_score >= 0.75:
        score += 0.25
        strengths.append("Protocol set is reasonably informative for current-clamp conductance fitting.")
    else:
        warnings.append("Protocol set is only partly informative, so channel-selection confidence should remain modest.")
    if dataset_features.summary["mean_spike_count"] > 0 and family.metrics["holdout_spike_timing"] < 5.0:
        score += 0.2
        strengths.append("Spike timing on held-out sweeps is reasonably controlled.")
    label = "low"
    if score >= 0.75:
        label = "high"
    elif score >= 0.45:
        label = "moderate"
    next_protocols = list(protocol_assessment.recommendations)
    if family.weakly_constrained_parameters:
        next_protocols.append("Add richer stimuli or stronger priors before interpreting weakly constrained parameters biologically.")
    return FamilyAssessment(
        confidence_label=label,
        support_score=score,
        warnings=tuple(warnings),
        strengths=tuple(strengths),
        recommended_next_protocols=tuple(dict.fromkeys(next_protocols)),
    )


def prioritize_improvements(
    *,
    protocol_assessment: ProtocolAssessment,
    selection_protocol_assessment: ProtocolAssessment,
    ranked_families: tuple[CandidateFamilyMember, ...],
    family_assessments: Mapping[int, FamilyAssessment],
    optional_dependencies: tuple[Mapping[str, object], ...] = (),
) -> tuple[ImprovementOpportunity, ...]:
    opportunities: list[ImprovementOpportunity] = []
    top_family = ranked_families[0] if ranked_families else None

    if selection_protocol_assessment.adequacy_score < 0.75:
        missing_protocols: list[str] = []
        if not selection_protocol_assessment.has_ramp:
            missing_protocols.append("ramp")
        if not selection_protocol_assessment.has_noise:
            missing_protocols.append("dynamic/noisy")
        if not selection_protocol_assessment.has_hyperpolarizing:
            missing_protocols.append("hyperpolarizing")
        if not selection_protocol_assessment.has_depolarizing:
            missing_protocols.append("depolarizing")
        importance = min(
            0.98,
            0.45 + (0.75 - selection_protocol_assessment.adequacy_score) + 0.05 * len(missing_protocols),
        )
        protocol_actions = list(selection_protocol_assessment.recommendations)
        protocol_actions.append("Prefer adding training sweeps that fill missing stimulus families before increasing optimizer budget.")
        opportunities.append(
            ImprovementOpportunity(
                category="protocol_design",
                title="Training protocol richness is the main bottleneck",
                importance=float(importance),
                why=(
                    f"Training-only protocol adequacy is {selection_protocol_assessment.adequacy_score:.2f}, "
                    f"with missing coverage in {', '.join(missing_protocols) if missing_protocols else 'important stimulus families'}."
                ),
                expected_benefit="Better identifiability, stronger family separation, and tighter uncertainty intervals.",
                recommended_actions=tuple(dict.fromkeys(protocol_actions)),
            )
        )

    if top_family is not None:
        assessment = family_assessments.get(top_family.rank)
        if len(ranked_families) > 1:
            second_family = ranked_families[1]
            margin = max(0.0, second_family.holdout_total_loss - top_family.holdout_total_loss)
            relative_margin = margin / max(1.0, top_family.holdout_total_loss)
            ambiguity = 1.0 - min(1.0, relative_margin / 0.25)
            if ambiguity > 0.4:
                opportunities.append(
                    ImprovementOpportunity(
                        category="model_library",
                        title="The top family is not separated by a large margin",
                        importance=float(0.35 + 0.55 * ambiguity),
                        why=(
                            f"The top two families are only {margin:.3f} holdout-loss units apart "
                            f"({relative_margin * 100.0:.1f}% of the top-family holdout loss)."
                        ),
                        expected_benefit="A richer motif library or more informative protocols should make ranking more decisive.",
                        recommended_actions=(
                            "Add another held-out protocol family, ideally a ramp or dynamically rich current.",
                            "Expand the curated reduced-model library with motifs targeted at brief-pulse and mixed rebound responses.",
                            "Compare the current top family against a BluePyOpt baseline on the same train/test split.",
                        ),
                    )
                )
        if top_family.weakly_constrained_parameters:
            opportunities.append(
                ImprovementOpportunity(
                    category="identifiability",
                    title="Some top-family parameters remain weakly constrained",
                    importance=float(min(0.9, 0.4 + 0.12 * len(top_family.weakly_constrained_parameters))),
                    why="The current top family still reports weakly constrained parameters: " + ", ".join(top_family.weakly_constrained_parameters[:5]),
                    expected_benefit="Additional priors or more informative protocols should shrink the uncertainty family.",
                    recommended_actions=(
                        "Add richer stimuli or stronger priors before interpreting weakly constrained parameters biologically.",
                        "Promote SBI diagnostics once the probabilistic inference path is active for this dataset.",
                    ),
                )
            )
        if top_family.holdout_total_loss > 5.0:
            opportunities.append(
                ImprovementOpportunity(
                    category="fit_quality",
                    title="Absolute real-data fit quality still has room to improve",
                    importance=float(min(0.95, 0.35 + top_family.holdout_total_loss / 20.0)),
                    why=(
                        f"The top-family external holdout loss is {top_family.holdout_total_loss:.4f}, "
                        "which is much larger than the synthetic benchmark regime and indicates residual model mismatch."
                    ),
                    expected_benefit="Improving the front-end data/model match should reduce waveform mismatch on real public cells.",
                    recommended_actions=(
                        "Validate the reduced backend against a NEURON reference once the NEURON dependency is available.",
                        "Test richer real-data presets with more than one curated public cell before changing global defaults.",
                        "Keep current-scale tuning train-only and compare against the BluePyOpt baseline on the same split.",
                    ),
                )
            )
        if assessment is not None and assessment.confidence_label != "high":
            opportunities.append(
                ImprovementOpportunity(
                    category="confidence",
                    title="Confidence is not yet high on the real-data result",
                    importance=float(0.45 + max(0.0, 0.7 - assessment.support_score)),
                    why=(
                        f"The current top-family confidence is {assessment.confidence_label} "
                        f"with support score {assessment.support_score:.2f}."
                    ),
                    expected_benefit="Addressing the top-ranked bottlenecks should turn the result from plausible to better-supported.",
                    recommended_actions=assessment.recommended_next_protocols,
                )
            )

    missing_dependencies = {str(item.get("name")) for item in optional_dependencies if not bool(item.get("available", False))}
    if {"neuron", "allensdk"} & missing_dependencies:
        opportunities.append(
            ImprovementOpportunity(
                category="ecosystem",
                title="Real-world validation breadth is still limited by missing ecosystem backends",
                importance=0.32,
                why="The local environment still cannot run the full NEURON or Allen integration paths end to end.",
                expected_benefit="Those paths would strengthen external validation more than additional synthetic tuning.",
                recommended_actions=(
                    "Install and validate the NEURON backend on at least one curated imported model.",
                    "Install AllenSDK and add a second public real-data benchmark cell.",
                ),
            )
        )

    opportunities.sort(key=lambda item: item.importance, reverse=True)
    return tuple(opportunities)
