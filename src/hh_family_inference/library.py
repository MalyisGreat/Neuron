from __future__ import annotations

from dataclasses import dataclass

from .ir import CellModelIR, MechanismSpec, MorphologySpec, ParameterSpec, StimulusProtocol


@dataclass(frozen=True)
class SourceReference:
    label: str
    url: str


@dataclass(frozen=True)
class MotifTemplate:
    motif_id: str
    description: str
    channel_names: tuple[str, ...]
    parameters: tuple[ParameterSpec, ...]
    feature_profile: dict[str, float]
    tags: tuple[str, ...]
    source_references: tuple[SourceReference, ...]
    backend_preferences: tuple[str, ...] = ("torch_hh", "neuron", "jaxley")

    def conductance_param_name(self, channel_name: str) -> str:
        return f"gbar_{channel_name}_soma"

    def parameter_names_for_channel(self, channel_name: str) -> tuple[str, ...]:
        names = [self.conductance_param_name(channel_name)]
        tau_name = f"tau_scale_{channel_name}"
        vshift_name = f"vshift_{channel_name}_mV"
        available = {spec.name for spec in self.parameters}
        if tau_name in available:
            names.append(tau_name)
        if vshift_name in available:
            names.append(vshift_name)
        return tuple(names)

    def pruned_copy(self, channels_to_remove: tuple[str, ...]) -> "MotifTemplate":
        protected = {"leak"}
        remove = {channel for channel in channels_to_remove if channel not in protected}
        remaining_channels = tuple(channel for channel in self.channel_names if channel not in remove)
        if remaining_channels == self.channel_names:
            return self
        keep_parameter_names = {"gbar_leak_soma", "e_leak_mV", "cm_uF_cm2"}
        for channel_name in remaining_channels:
            keep_parameter_names.update(self.parameter_names_for_channel(channel_name))
        pruned_parameters = tuple(spec for spec in self.parameters if spec.name in keep_parameter_names)
        return MotifTemplate(
            motif_id=f"{self.motif_id}__pruned__{'_'.join(sorted(remove))}",
            description=self.description + " Pruned channel subset refit.",
            channel_names=remaining_channels,
            parameters=pruned_parameters,
            feature_profile=dict(self.feature_profile),
            tags=self.tags + ("pruned",),
            source_references=self.source_references,
            backend_preferences=self.backend_preferences,
        )

    def build_ir(self, protocols: tuple[StimulusProtocol, ...]) -> CellModelIR:
        mechanisms = [
            MechanismSpec(
                name=channel,
                region="soma",
                family="ion_channel",
                reversal_potential_mV=_default_reversal(channel),
                parameter_names=(f"gbar_{channel}_soma",),
                kinetic_modifiers=(f"vshift_{channel}_mV", f"tau_scale_{channel}") if channel != "leak" else (),
            )
            for channel in self.channel_names
        ]
        return CellModelIR(
            model_id=self.motif_id,
            morphology=MorphologySpec(
                kind="single_compartment",
                section_groups={"soma": {"length_um": 25.0, "diameter_um": 25.0}},
            ),
            section_groups=("soma",),
            mechanisms=tuple(mechanisms),
            parameters=self.parameters,
            protocols=protocols,
            notes=(self.description,),
            backend_preference=self.backend_preferences,
        )


def _default_reversal(channel_name: str) -> float:
    if channel_name == "na_fast":
        return 50.0
    if channel_name in {"kdr", "ka"}:
        return -77.0
    if channel_name == "m":
        return -90.0
    if channel_name == "ca_t":
        return 120.0
    return -54.387


def _parameter_specs(include_m: bool = False, include_ca_t: bool = False, include_ka: bool = False) -> tuple[ParameterSpec, ...]:
    specs = [
        ParameterSpec("gbar_na_fast_soma", 20.0, 240.0, 120.0, transform="log", description="Maximal fast sodium conductance"),
        ParameterSpec("gbar_kdr_soma", 5.0, 120.0, 36.0, transform="log", description="Delayed rectifier potassium conductance"),
        ParameterSpec("gbar_leak_soma", 0.05, 1.5, 0.3, transform="log", description="Leak conductance"),
        ParameterSpec("e_leak_mV", -80.0, -45.0, -54.387, description="Leak reversal potential"),
        ParameterSpec("cm_uF_cm2", 0.5, 2.0, 1.0, description="Membrane capacitance"),
    ]
    if include_m:
        specs.extend(
            [
                ParameterSpec("gbar_m_soma", 0.001, 2.0, 0.08, transform="log", description="Slow adaptation conductance"),
                ParameterSpec("tau_scale_m", 0.5, 2.5, 1.0, description="Adaptation time-scale multiplier"),
            ]
        )
    if include_ka:
        specs.extend(
            [
                ParameterSpec("gbar_ka_soma", 0.001, 25.0, 1.2, transform="log", description="Delay-biased transient potassium conductance"),
                ParameterSpec("tau_scale_ka", 0.5, 8.0, 1.0, description="Delay potassium time-scale multiplier"),
                ParameterSpec("vshift_ka_mV", -15.0, 15.0, 0.0, description="Delay potassium voltage shift"),
            ]
        )
    if include_ca_t:
        specs.extend(
            [
                ParameterSpec("gbar_ca_t_soma", 0.001, 6.0, 0.9, transform="log", description="Low-threshold calcium conductance"),
                ParameterSpec("tau_scale_ca_t", 0.5, 2.5, 1.0, description="CaT time-scale multiplier"),
                ParameterSpec("vshift_ca_t_mV", -10.0, 10.0, 0.0, description="CaT voltage shift"),
            ]
        )
    return tuple(specs)


def build_curated_library() -> tuple[MotifTemplate, ...]:
    return (
        MotifTemplate(
            motif_id="classic_spiker",
            description="Minimal Na/K/leak tonic spiker with fixed kinetics.",
            channel_names=("na_fast", "kdr", "leak"),
            parameters=_parameter_specs(include_m=False, include_ca_t=False, include_ka=False),
            feature_profile={"spike_count": 4.0, "adaptation_ratio": 1.0, "rebound_spike_count": 0.0, "first_spike_latency_ms": 25.0},
            tags=("spiking", "minimal"),
            source_references=(
                SourceReference("NEURON", "https://nrn.readthedocs.io/"),
                SourceReference("ModelDB", "https://modeldb.science/"),
            ),
        ),
        MotifTemplate(
            motif_id="adapting_spiker",
            description="Na/K/leak plus an M-current style slow adaptation mechanism.",
            channel_names=("na_fast", "kdr", "m", "leak"),
            parameters=_parameter_specs(include_m=True, include_ca_t=False, include_ka=False),
            feature_profile={"spike_count": 3.0, "adaptation_ratio": 1.4, "rebound_spike_count": 0.0, "first_spike_latency_ms": 55.0},
            tags=("spiking", "adaptation"),
            source_references=(
                SourceReference("Allen Cell Types", "https://allensdk.readthedocs.io/"),
                SourceReference("BluePyOpt", "https://bluepyopt.readthedocs.io/"),
            ),
        ),
        MotifTemplate(
            motif_id="rebound_spiker",
            description="Na/K/leak with low-threshold calcium for mixed rebound and brief-pulse spiking without strong slow adaptation.",
            channel_names=("na_fast", "kdr", "ca_t", "leak"),
            parameters=_parameter_specs(include_m=False, include_ca_t=True, include_ka=False),
            feature_profile={"spike_count": 2.0, "adaptation_ratio": 1.1, "rebound_spike_count": 1.0, "first_spike_latency_ms": 40.0},
            tags=("spiking", "rebound", "phasic"),
            source_references=(
                SourceReference("Allen Cell Types", "https://allensdk.readthedocs.io/"),
                SourceReference("ModelDB", "https://modeldb.science/"),
            ),
        ),
        MotifTemplate(
            motif_id="rebound_burster",
            description="Na/K/leak with low-threshold calcium and slow adaptation for rebound bursting motifs.",
            channel_names=("na_fast", "kdr", "m", "ca_t", "leak"),
            parameters=_parameter_specs(include_m=True, include_ca_t=True, include_ka=False),
            feature_profile={"spike_count": 2.0, "adaptation_ratio": 1.8, "rebound_spike_count": 2.0, "first_spike_latency_ms": 60.0},
            tags=("spiking", "adaptation", "rebound", "bursting"),
            source_references=(
                SourceReference("Allen Cell Types", "https://allensdk.readthedocs.io/"),
                SourceReference("ModelDB", "https://modeldb.science/"),
            ),
        ),
        MotifTemplate(
            motif_id="delayed_spiker",
            description="Na/K/leak with a slow inactivating transient potassium current for delayed depolarization-evoked firing.",
            channel_names=("na_fast", "kdr", "ka", "leak"),
            parameters=_parameter_specs(include_m=False, include_ca_t=False, include_ka=True),
            feature_profile={"spike_count": 3.0, "adaptation_ratio": 1.1, "rebound_spike_count": 0.0, "first_spike_latency_ms": 800.0},
            tags=("spiking", "delay"),
            source_references=(
                SourceReference("Allen Cell Types", "https://allensdk.readthedocs.io/"),
                SourceReference("ModelDB", "https://modeldb.science/"),
            ),
        ),
        MotifTemplate(
            motif_id="delayed_rebound_spiker",
            description="Na/K/leak with delay potassium and low-threshold calcium for delayed mixed-step and rebound responses.",
            channel_names=("na_fast", "kdr", "ka", "ca_t", "leak"),
            parameters=_parameter_specs(include_m=False, include_ca_t=True, include_ka=True),
            feature_profile={"spike_count": 2.0, "adaptation_ratio": 1.1, "rebound_spike_count": 1.0, "first_spike_latency_ms": 600.0},
            tags=("spiking", "delay", "rebound"),
            source_references=(
                SourceReference("Allen Cell Types", "https://allensdk.readthedocs.io/"),
                SourceReference("ModelDB", "https://modeldb.science/"),
            ),
        ),
        MotifTemplate(
            motif_id="delayed_rebound_burster",
            description="Na/K/leak with delay potassium, low-threshold calcium, and slow adaptation for delayed rebound-adapting cells.",
            channel_names=("na_fast", "kdr", "ka", "m", "ca_t", "leak"),
            parameters=_parameter_specs(include_m=True, include_ca_t=True, include_ka=True),
            feature_profile={"spike_count": 4.0, "adaptation_ratio": 1.8, "rebound_spike_count": 2.0, "first_spike_latency_ms": 900.0},
            tags=("spiking", "delay", "rebound", "adaptation", "bursting"),
            source_references=(
                SourceReference("Allen Cell Types", "https://allensdk.readthedocs.io/"),
                SourceReference("ModelDB", "https://modeldb.science/"),
            ),
        ),
    )
