from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .ir import ParameterSpec
from .library import MotifTemplate, SourceReference, build_curated_library


@dataclass(frozen=True)
class TemplateParameterOverride:
    lower: float | None = None
    upper: float | None = None
    default: float | None = None
    prior_mean: float | None = None
    prior_std: float | None = None
    description_suffix: str = ""


@dataclass(frozen=True)
class StrongBaseTemplate:
    template_id: str
    label: str
    base_motif_id: str
    description: str
    morphology_kind: str
    section_groups: Mapping[str, Mapping[str, float]]
    region_scale_priors: Mapping[str, Mapping[str, float]]
    template_tags: tuple[str, ...]
    parameter_overrides: Mapping[str, TemplateParameterOverride]
    source_references: tuple[SourceReference, ...]
    preferred_backends: tuple[str, ...] = ("neuron", "torch_hh")
    execution_mode: str = "surrogate_projection"

    def project_to_surrogate(self, motif_library: Mapping[str, MotifTemplate] | None = None) -> MotifTemplate:
        library = motif_library or {motif.motif_id: motif for motif in build_curated_library()}
        base_motif = library[self.base_motif_id]
        projected_parameters = tuple(self._project_parameter(spec) for spec in base_motif.parameters)
        projected_tags = tuple(dict.fromkeys((*base_motif.tags, *self.template_tags, "template_projection")))
        projected_sources = tuple(
            dict.fromkeys(
                [(reference.label, reference.url) for reference in (*base_motif.source_references, *self.source_references)]
            )
        )
        projected_references = tuple(SourceReference(label=label, url=url) for label, url in projected_sources)
        return MotifTemplate(
            motif_id=f"{self.template_id}__surrogate",
            description=f"{self.description} Surrogate projection for currently available backends.",
            channel_names=base_motif.channel_names,
            parameters=projected_parameters,
            feature_profile=dict(base_motif.feature_profile),
            tags=projected_tags,
            source_references=projected_references,
            backend_preferences=("torch_hh", *tuple(item for item in self.preferred_backends if item != "torch_hh")),
        )

    def _project_parameter(self, spec: ParameterSpec) -> ParameterSpec:
        override = self.parameter_overrides.get(spec.name)
        if override is None:
            return spec
        description = spec.description
        if override.description_suffix:
            description = f"{description} {override.description_suffix}".strip()
        return ParameterSpec(
            name=spec.name,
            lower=float(override.lower if override.lower is not None else spec.lower),
            upper=float(override.upper if override.upper is not None else spec.upper),
            default=float(override.default if override.default is not None else spec.default),
            transform=spec.transform,
            description=description,
            prior_mean=override.prior_mean if override.prior_mean is not None else spec.prior_mean,
            prior_std=override.prior_std if override.prior_std is not None else spec.prior_std,
        )

    def to_manifest(self) -> dict[str, Any]:
        return {
            "template_id": self.template_id,
            "label": self.label,
            "base_motif_id": self.base_motif_id,
            "description": self.description,
            "morphology_kind": self.morphology_kind,
            "section_groups": dict(self.section_groups),
            "region_scale_priors": dict(self.region_scale_priors),
            "template_tags": list(self.template_tags),
            "execution_mode": self.execution_mode,
            "preferred_backends": list(self.preferred_backends),
            "source_references": [{"label": reference.label, "url": reference.url} for reference in self.source_references],
        }


def build_stronger_template_library() -> tuple[StrongBaseTemplate, ...]:
    return (
        StrongBaseTemplate(
            template_id="allen_spiny_adapting_pyramidal",
            label="Allen spiny adapting pyramidal",
            base_motif_id="adapting_spiker",
            description="Multicompartment pyramidal template with stronger slow adaptation and region-aware pyramidal priors.",
            morphology_kind="multicompartment_pyramidal",
            section_groups={
                "soma": {"length_um": 24.0, "diameter_um": 21.0},
                "axon": {"length_um": 45.0, "diameter_um": 1.2},
                "basal": {"length_um": 220.0, "diameter_um": 2.4},
                "apical": {"length_um": 420.0, "diameter_um": 2.0},
            },
            region_scale_priors={
                "soma": {"na_fast": 1.0, "kdr": 1.0, "m": 1.0},
                "axon": {"na_fast": 1.8, "kdr": 1.2},
                "basal": {"m": 1.1, "leak": 1.0},
                "apical": {"m": 1.35, "leak": 1.05},
            },
            template_tags=("pyramidal", "adaptation", "allen"),
            parameter_overrides={
                "gbar_m_soma": TemplateParameterOverride(lower=0.003, upper=2.5, default=0.14, description_suffix="Template prior shifted toward adapting pyramidal cells."),
                "cm_uF_cm2": TemplateParameterOverride(lower=0.8, upper=2.2, default=1.25),
                "gbar_leak_soma": TemplateParameterOverride(lower=0.03, upper=1.2, default=0.22),
            },
            source_references=(
                SourceReference("Allen Cell Types", "https://allensdk.readthedocs.io/en/latest/_static/examples/nb/cell_types.html"),
            ),
        ),
        StrongBaseTemplate(
            template_id="allen_tufted_rebound_burster",
            label="Allen tufted rebound burster",
            base_motif_id="rebound_burster",
            description="Rebound-adapting pyramidal template with stronger low-threshold calcium and burst-supporting priors.",
            morphology_kind="multicompartment_pyramidal",
            section_groups={
                "soma": {"length_um": 25.0, "diameter_um": 23.0},
                "axon": {"length_um": 55.0, "diameter_um": 1.1},
                "basal": {"length_um": 260.0, "diameter_um": 2.2},
                "apical": {"length_um": 520.0, "diameter_um": 2.1},
            },
            region_scale_priors={
                "soma": {"na_fast": 1.0, "kdr": 1.0, "m": 1.0, "ca_t": 1.0},
                "axon": {"na_fast": 1.9, "kdr": 1.2},
                "basal": {"m": 1.1, "ca_t": 0.9},
                "apical": {"m": 1.25, "ca_t": 1.45},
            },
            template_tags=("pyramidal", "rebound", "adaptation", "bursting", "allen"),
            parameter_overrides={
                "gbar_ca_t_soma": TemplateParameterOverride(lower=0.01, upper=8.0, default=1.4),
                "gbar_m_soma": TemplateParameterOverride(lower=0.004, upper=2.5, default=0.16),
                "cm_uF_cm2": TemplateParameterOverride(lower=0.9, upper=2.4, default=1.35),
            },
            source_references=(
                SourceReference("Allen Cell Types", "https://allensdk.readthedocs.io/en/latest/_static/examples/nb/cell_types.html"),
            ),
        ),
        StrongBaseTemplate(
            template_id="modeldb_delayed_interneuron",
            label="ModelDB delayed interneuron",
            base_motif_id="delayed_spiker",
            description="Delay-dominant interneuron template with compact morphology and stronger fast-spiking priors.",
            morphology_kind="multicompartment_interneuron",
            section_groups={
                "soma": {"length_um": 18.0, "diameter_um": 15.0},
                "axon": {"length_um": 70.0, "diameter_um": 0.9},
                "basal": {"length_um": 140.0, "diameter_um": 1.5},
            },
            region_scale_priors={
                "soma": {"na_fast": 1.0, "kdr": 1.0, "ka": 1.0},
                "axon": {"na_fast": 2.0, "kdr": 1.35},
                "basal": {"ka": 1.15, "leak": 1.0},
            },
            template_tags=("interneuron", "delay", "modeldb"),
            parameter_overrides={
                "gbar_na_fast_soma": TemplateParameterOverride(lower=45.0, upper=320.0, default=150.0),
                "gbar_kdr_soma": TemplateParameterOverride(lower=12.0, upper=180.0, default=58.0),
                "gbar_ka_soma": TemplateParameterOverride(lower=0.01, upper=35.0, default=2.0),
                "cm_uF_cm2": TemplateParameterOverride(lower=0.5, upper=1.4, default=0.85),
            },
            source_references=(
                SourceReference("ModelDB", "https://modeldb.science/"),
            ),
        ),
        StrongBaseTemplate(
            template_id="modeldb_rebound_pyramidal",
            label="ModelDB rebound pyramidal",
            base_motif_id="delayed_rebound_spiker",
            description="Template for delayed mixed-step and rebound pyramidal responses, intended as a stronger real-cell prior than the reduced family alone.",
            morphology_kind="multicompartment_pyramidal",
            section_groups={
                "soma": {"length_um": 24.0, "diameter_um": 20.0},
                "axon": {"length_um": 55.0, "diameter_um": 1.0},
                "basal": {"length_um": 250.0, "diameter_um": 2.1},
                "apical": {"length_um": 460.0, "diameter_um": 1.8},
            },
            region_scale_priors={
                "soma": {"na_fast": 1.0, "kdr": 1.0, "ka": 1.0, "ca_t": 1.0},
                "axon": {"na_fast": 1.7, "kdr": 1.2},
                "basal": {"ka": 1.1},
                "apical": {"ca_t": 1.35, "ka": 0.95},
            },
            template_tags=("pyramidal", "delay", "rebound", "modeldb"),
            parameter_overrides={
                "gbar_ka_soma": TemplateParameterOverride(lower=0.01, upper=35.0, default=2.2),
                "gbar_ca_t_soma": TemplateParameterOverride(lower=0.01, upper=8.0, default=1.2),
                "cm_uF_cm2": TemplateParameterOverride(lower=0.8, upper=2.2, default=1.15),
            },
            source_references=(
                SourceReference("ModelDB", "https://modeldb.science/"),
            ),
        ),
        StrongBaseTemplate(
            template_id="modeldb_delayed_rebound_burster",
            label="ModelDB delayed rebound burster",
            base_motif_id="delayed_rebound_burster",
            description="Burst-capable template that combines delay, rebound, and slow adaptation under a stronger multicompartment prior.",
            morphology_kind="multicompartment_pyramidal",
            section_groups={
                "soma": {"length_um": 26.0, "diameter_um": 22.0},
                "axon": {"length_um": 60.0, "diameter_um": 1.0},
                "basal": {"length_um": 280.0, "diameter_um": 2.1},
                "apical": {"length_um": 540.0, "diameter_um": 1.9},
            },
            region_scale_priors={
                "soma": {"na_fast": 1.0, "kdr": 1.0, "ka": 1.0, "m": 1.0, "ca_t": 1.0},
                "axon": {"na_fast": 1.75, "kdr": 1.25},
                "basal": {"m": 1.1, "ka": 1.05},
                "apical": {"ca_t": 1.45, "m": 1.25},
            },
            template_tags=("pyramidal", "delay", "rebound", "adaptation", "bursting", "modeldb"),
            parameter_overrides={
                "gbar_ka_soma": TemplateParameterOverride(lower=0.01, upper=35.0, default=2.1),
                "gbar_m_soma": TemplateParameterOverride(lower=0.004, upper=2.5, default=0.15),
                "gbar_ca_t_soma": TemplateParameterOverride(lower=0.01, upper=8.0, default=1.35),
                "cm_uF_cm2": TemplateParameterOverride(lower=0.85, upper=2.4, default=1.3),
            },
            source_references=(
                SourceReference("ModelDB", "https://modeldb.science/"),
            ),
        ),
    )
