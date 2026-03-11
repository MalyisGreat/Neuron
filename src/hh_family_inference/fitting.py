from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping

import numpy as np
import torch
import torch.nn.functional as F

from .features import SweepFeatures, extract_sweep_features
from .ir import CellModelIR, DatasetBundle, ParameterSpec, SweepRecording
from .library import MotifTemplate
from .losses import LossBreakdown, LossWeights, aggregate_breakdowns, compare_sweep
from .passive import estimate_passive_parameters


@dataclass(frozen=True)
class FitConfig:
    population_size: int = 4
    search_generations: int = 2
    elite_fraction: float = 0.5
    refine_starts: int = 1
    coordinate_rounds: int = 0
    coordinate_step_scale: float = 0.25
    gradient_steps: int = 0
    learning_rate: float = 0.08
    bootstrap_fraction: float = 0.8
    ensemble_size: int = 4
    heldout_weight: float = 0.0
    internal_validation_weight: float = 0.75
    loss_weights: LossWeights = field(default_factory=LossWeights)
    enable_pruning: bool = True
    pruning_activity_threshold: float = 0.2
    pruning_score_tolerance: float = 2.5
    use_passive_seed: bool = False
    complexity_penalty_base: float = 0.05
    evidence_complexity_discount: float = 0.0
    seed: int = 0
    search_seed_offsets: tuple[int, ...] = ()


@dataclass(frozen=True)
class FittedMotifFamily:
    motif: MotifTemplate
    retrieval_score: float
    backend_name: str
    fitted_model: CellModelIR
    best_parameters: Mapping[str, float]
    train_breakdown: LossBreakdown
    holdout_breakdown: LossBreakdown
    posterior_intervals: Mapping[str, tuple[float, float]]
    weakly_constrained_parameters: tuple[str, ...]
    posterior_samples: tuple[Mapping[str, float], ...]
    ranking_score: float
    retained_channels: tuple[str, ...]
    pruned_channels: tuple[str, ...]
    channel_support: Mapping[str, float]
    diagnostics: Mapping[str, float]


@dataclass(frozen=True)
class _SeedCandidate:
    parameters: Mapping[str, float]
    raw_vector: np.ndarray
    seed_score: float
    bootstrap_sweep_ids: tuple[str, ...]


@dataclass(frozen=True)
class _RefinedCandidate:
    parameters: Mapping[str, float]
    subset_breakdown: LossBreakdown
    internal_validation_breakdown: LossBreakdown
    train_breakdown: LossBreakdown
    holdout_breakdown: LossBreakdown
    ranking_score: float
    internal_validation_gap: float
    bootstrap_sweep_ids: tuple[str, ...]
    diagnostics: Mapping[str, float]


class ParameterCodec:
    def __init__(self, specs: tuple[ParameterSpec, ...]) -> None:
        self._specs = specs

    @property
    def specs(self) -> tuple[ParameterSpec, ...]:
        return self._specs

    def sample_parameters(self, rng: np.random.Generator) -> dict[str, float]:
        sampled: dict[str, float] = {}
        for spec in self._specs:
            if spec.transform == "log":
                base = math.log10(spec.default)
                jitter = rng.normal(0.0, 0.35)
                proposed = 10 ** (base + jitter)
            else:
                span = spec.upper - spec.lower
                proposed = spec.default + rng.normal(0.0, 0.2 * span)
            sampled[spec.name] = float(np.clip(proposed, spec.lower, spec.upper))
        return sampled

    def encode(self, parameters: Mapping[str, float]) -> np.ndarray:
        encoded = []
        for spec in self._specs:
            value = float(np.clip(parameters[spec.name], spec.lower, spec.upper))
            if spec.transform == "log":
                lower = math.log10(spec.lower)
                upper = math.log10(spec.upper)
                normalized = (math.log10(value) - lower) / (upper - lower)
            else:
                normalized = (value - spec.lower) / (spec.upper - spec.lower)
            normalized = min(1.0 - 1e-5, max(1e-5, normalized))
            encoded.append(math.log(normalized / (1.0 - normalized)))
        return np.asarray(encoded, dtype=np.float64)

    def decode_numpy(self, raw: np.ndarray) -> dict[str, float]:
        sigmoid = 1.0 / (1.0 + np.exp(-raw))
        decoded: dict[str, float] = {}
        for index, spec in enumerate(self._specs):
            if spec.transform == "log":
                lower = math.log10(spec.lower)
                upper = math.log10(spec.upper)
                decoded[spec.name] = float(10 ** (lower + (upper - lower) * sigmoid[index]))
            else:
                decoded[spec.name] = float(spec.lower + (spec.upper - spec.lower) * sigmoid[index])
        return decoded

    def decode_tensor(self, raw: torch.Tensor) -> dict[str, torch.Tensor]:
        decoded: dict[str, torch.Tensor] = {}
        for index, spec in enumerate(self._specs):
            value = torch.sigmoid(raw[index])
            if spec.transform == "log":
                lower = math.log10(spec.lower)
                upper = math.log10(spec.upper)
                decoded[spec.name] = torch.pow(raw.new_tensor(10.0), lower + (upper - lower) * value)
            else:
                decoded[spec.name] = raw.new_tensor(spec.lower) + (spec.upper - spec.lower) * value
        return decoded


class MotifFamilyFitter:
    def __init__(
        self,
        backend,
        config: FitConfig | None = None,
        progress_callback: Callable[[str, Any], None] | None = None,
    ) -> None:
        self._backend = backend
        self._config = config or FitConfig()
        self._simulation_cache: dict[tuple[str, tuple[tuple[str, float], ...], str], np.ndarray] = {}
        self._progress_callback = progress_callback

    def fit_family(self, dataset: DatasetBundle, motif: MotifTemplate, retrieval_score: float) -> FittedMotifFamily:
        model_ir = motif.build_ir(tuple(sweep.protocol for sweep in dataset.sweeps))
        codec = ParameterCodec(model_ir.parameters)
        training_sweeps = dataset.training_sweeps() or dataset.sweeps
        holdout_sweeps = dataset.holdout_sweeps()
        rng = np.random.default_rng(self._config.seed)
        target_features = {
            sweep.key: extract_sweep_features(sweep)
            for sweep in dataset.sweeps
        }
        self._emit_progress(
            "family_fit_started",
            dataset_id=dataset.cell_id,
            motif_id=motif.motif_id,
            search_seed=self._config.seed,
            training_sweeps=len(training_sweeps),
            holdout_sweeps=len(holdout_sweeps),
            population_size=self._config.population_size,
            refine_starts=self._config.refine_starts,
            coordinate_rounds=self._config.coordinate_rounds,
        )

        default_seed = {spec.name: spec.default for spec in codec.specs}
        candidate_parameters = [default_seed]
        if self._config.use_passive_seed:
            passive_estimate = estimate_passive_parameters(training_sweeps, codec.specs)
            if passive_estimate is not None:
                if _passive_seed_is_reliable(passive_estimate.parameters, codec.specs):
                    passive_seed = {**default_seed, **passive_estimate.parameters}
                    candidate_parameters.append(passive_seed)
                    self._emit_progress(
                        "passive_seed_estimated",
                        dataset_id=dataset.cell_id,
                        motif_id=motif.motif_id,
                        search_seed=self._config.seed,
                        source_protocol_ids=list(passive_estimate.source_protocol_ids),
                        passive_parameters=passive_estimate.parameters,
                    )
                else:
                    self._emit_progress(
                        "passive_seed_rejected",
                        dataset_id=dataset.cell_id,
                        motif_id=motif.motif_id,
                        search_seed=self._config.seed,
                        source_protocol_ids=list(passive_estimate.source_protocol_ids),
                        passive_parameters=passive_estimate.parameters,
                    )
        for _ in range(max(0, self._config.population_size - len(candidate_parameters))):
            candidate_parameters.append(codec.sample_parameters(rng))
        seed_candidates = self._search_seed_population(codec, candidate_parameters, model_ir, training_sweeps, rng, target_features)
        seed_candidates.sort(key=lambda item: item.seed_score)
        self._emit_progress(
            "family_seed_search_completed",
            dataset_id=dataset.cell_id,
            motif_id=motif.motif_id,
            search_seed=self._config.seed,
            candidates_scored=len(seed_candidates),
            best_seed_score=float(seed_candidates[0].seed_score),
        )
        refined = []
        for index, candidate in enumerate(seed_candidates[: self._config.refine_starts], start=1):
            self._emit_progress(
                "family_refine_started",
                dataset_id=dataset.cell_id,
                motif_id=motif.motif_id,
                search_seed=self._config.seed,
                refine_index=index,
                bootstrap_sweep_ids=list(candidate.bootstrap_sweep_ids),
                seed_score=float(candidate.seed_score),
            )
            refined_candidate = self._refine_candidate(
                codec,
                candidate,
                motif,
                model_ir,
                training_sweeps,
                holdout_sweeps,
                target_features,
            )
            refined.append(refined_candidate)
            self._emit_progress(
                "family_refine_completed",
                dataset_id=dataset.cell_id,
                motif_id=motif.motif_id,
                search_seed=self._config.seed,
                refine_index=index,
                ranking_score=float(refined_candidate.ranking_score),
                train_loss=float(refined_candidate.train_breakdown.total),
                holdout_loss=float(refined_candidate.holdout_breakdown.total),
                complexity_penalty=float(refined_candidate.diagnostics.get("complexity_penalty", 0.0)),
                complexity_support_score=float(refined_candidate.diagnostics.get("complexity_support_score", 0.0)),
            )
        refined.sort(key=lambda item: item.ranking_score)
        ensemble = tuple(refined[: self._config.ensemble_size])
        posterior_samples = tuple(item.parameters for item in ensemble)
        posterior_intervals, weakly_constrained = summarize_uncertainty(posterior_samples, codec.specs)
        best = ensemble[0]
        channel_support, pruned_channels = self._channel_support(motif, posterior_intervals, best.parameters)
        diagnostics = {
            "ranking_score": float(best.ranking_score),
            "retrieval_score": float(retrieval_score),
            "selection_subset_total": float(best.subset_breakdown.total),
            "train_waveform": float(best.train_breakdown.waveform),
            "holdout_waveform": float(best.holdout_breakdown.waveform),
            "internal_validation_gap": float(best.internal_validation_gap),
            "search_seed": float(self._config.seed),
        }
        diagnostics.update(best.diagnostics)
        self._emit_progress(
            "family_fit_completed",
            dataset_id=dataset.cell_id,
            motif_id=motif.motif_id,
            search_seed=self._config.seed,
            ranking_score=float(best.ranking_score),
            train_loss=float(best.train_breakdown.total),
            holdout_loss=float(best.holdout_breakdown.total),
            weakly_constrained_parameters=list(weakly_constrained),
        )
        return FittedMotifFamily(
            motif=motif,
            retrieval_score=retrieval_score,
            backend_name=self._backend.name,
            fitted_model=model_ir,
            best_parameters=best.parameters,
            train_breakdown=best.train_breakdown,
            holdout_breakdown=best.holdout_breakdown,
            posterior_intervals=posterior_intervals,
            weakly_constrained_parameters=weakly_constrained,
            posterior_samples=posterior_samples,
            ranking_score=float(best.ranking_score),
            retained_channels=tuple(motif.channel_names),
            pruned_channels=pruned_channels,
            channel_support=channel_support,
            diagnostics=diagnostics,
        )

    def fit_with_pruning(self, dataset: DatasetBundle, motif: MotifTemplate, retrieval_score: float) -> tuple[FittedMotifFamily, ...]:
        search_offsets = tuple(dict.fromkeys((0, *self._config.search_seed_offsets)))
        if len(search_offsets) == 1:
            return self._fit_with_pruning_single_seed(dataset, motif, retrieval_score)
        self._emit_progress(
            "multi_seed_search_started",
            dataset_id=dataset.cell_id,
            motif_id=motif.motif_id,
            base_seed=self._config.seed,
            search_seeds=[self._config.seed + offset for offset in search_offsets],
        )
        families: list[FittedMotifFamily] = []
        for offset in search_offsets:
            search_seed = self._config.seed + int(offset)
            search_config = replace(self._config, seed=search_seed, search_seed_offsets=())
            search_fitter = MotifFamilyFitter(self._backend, search_config, progress_callback=self._progress_callback)
            search_fitter._simulation_cache = self._simulation_cache
            self._emit_progress(
                "multi_seed_search_seed_started",
                dataset_id=dataset.cell_id,
                motif_id=motif.motif_id,
                search_seed=search_seed,
            )
            seed_families = search_fitter._fit_with_pruning_single_seed(dataset, motif, retrieval_score)
            families.extend(seed_families)
            best_ranking = min(family.ranking_score for family in seed_families)
            self._emit_progress(
                "multi_seed_search_seed_completed",
                dataset_id=dataset.cell_id,
                motif_id=motif.motif_id,
                search_seed=search_seed,
                family_count=len(seed_families),
                best_ranking_score=float(best_ranking),
            )
        self._emit_progress(
            "multi_seed_search_completed",
            dataset_id=dataset.cell_id,
            motif_id=motif.motif_id,
            family_count=len(families),
            best_ranking_score=float(min(family.ranking_score for family in families)),
        )
        return tuple(families)

    def _fit_with_pruning_single_seed(self, dataset: DatasetBundle, motif: MotifTemplate, retrieval_score: float) -> tuple[FittedMotifFamily, ...]:
        primary = self.fit_family(dataset, motif, retrieval_score)
        families = [primary]
        if not self._config.enable_pruning or not primary.pruned_channels:
            return tuple(families)
        pruned_motif = motif.pruned_copy(primary.pruned_channels)
        if pruned_motif.motif_id == motif.motif_id:
            return tuple(families)
        pruned_family = self.fit_family(dataset, pruned_motif, retrieval_score - 0.05 * len(primary.pruned_channels))
        pruned_family = replace(
            pruned_family,
            ranking_score=pruned_family.ranking_score + 0.2 * len(primary.pruned_channels),
        )
        if pruned_family.ranking_score < primary.ranking_score - self._config.pruning_score_tolerance:
            families.append(pruned_family)
        return tuple(families)

    def _emit_progress(self, message: str, **payload: Any) -> None:
        if self._progress_callback is None:
            return
        self._progress_callback(message, **payload)

    def _bootstrap_subset(self, sweeps: tuple[SweepRecording, ...], rng: np.random.Generator) -> tuple[SweepRecording, ...]:
        if len(sweeps) <= 1:
            return sweeps
        count = max(1, int(round(len(sweeps) * self._config.bootstrap_fraction)))
        count = min(count, len(sweeps) - 1)
        indices = rng.choice(len(sweeps), size=count, replace=False)
        return tuple(sweeps[int(index)] for index in indices)

    def _search_seed_population(
        self,
        codec: ParameterCodec,
        initial_parameters: list[Mapping[str, float]],
        model_ir: CellModelIR,
        training_sweeps: tuple[SweepRecording, ...],
        rng: np.random.Generator,
        target_features: Mapping[str, SweepFeatures],
    ) -> list[_SeedCandidate]:
        candidates = [
            self._score_seed(parameters, codec.encode(parameters), model_ir, training_sweeps, rng, target_features)
            for parameters in initial_parameters
        ]
        if self._config.search_generations <= 1 or self._config.population_size <= 1:
            return candidates
        for generation in range(1, self._config.search_generations):
            candidates.sort(key=lambda item: item.seed_score)
            elite_count = max(2, int(round(max(2, self._config.population_size) * self._config.elite_fraction)))
            elite_count = min(elite_count, len(candidates))
            elite_vectors = np.stack([candidate.raw_vector for candidate in candidates[:elite_count]], axis=0)
            mean = np.mean(elite_vectors, axis=0)
            std = np.maximum(np.std(elite_vectors, axis=0), 0.35)
            new_candidates = []
            for _ in range(self._config.population_size):
                raw_vector = rng.normal(mean, std)
                parameters = codec.decode_numpy(raw_vector)
                new_candidates.append(self._score_seed(parameters, raw_vector, model_ir, training_sweeps, rng, target_features))
            candidates.extend(new_candidates)
            self._emit_progress(
                "family_seed_generation_completed",
                generation=generation,
                candidate_count=len(candidates),
                elite_count=elite_count,
                best_seed_score=float(min(candidate.seed_score for candidate in candidates)),
            )
        return candidates

    def _score_seed(
        self,
        parameters: Mapping[str, float],
        raw_vector: np.ndarray,
        model_ir: CellModelIR,
        training_sweeps: tuple[SweepRecording, ...],
        rng: np.random.Generator,
        target_features: Mapping[str, SweepFeatures],
    ) -> _SeedCandidate:
        subset = self._bootstrap_subset(training_sweeps, rng)
        breakdown, _ = self._evaluate_parameters(parameters, model_ir, subset, (), target_features)
        return _SeedCandidate(
            parameters=dict(parameters),
            raw_vector=np.asarray(raw_vector, dtype=np.float64),
            seed_score=float(breakdown.total),
            bootstrap_sweep_ids=tuple(sweep.key for sweep in subset),
        )

    def _refine_candidate(
        self,
        codec: ParameterCodec,
        seed_candidate: _SeedCandidate,
        motif: MotifTemplate,
        model_ir: CellModelIR,
        training_sweeps: tuple[SweepRecording, ...],
        holdout_sweeps: tuple[SweepRecording, ...],
        target_features: Mapping[str, SweepFeatures],
    ) -> _RefinedCandidate:
        train_lookup = {sweep.key: sweep for sweep in training_sweeps}
        subset = tuple(train_lookup[sweep_id] for sweep_id in seed_candidate.bootstrap_sweep_ids if sweep_id in train_lookup)
        subset = subset or training_sweeps
        subset_ids = {sweep.key for sweep in subset}
        internal_validation_sweeps = tuple(sweep for sweep in training_sweeps if sweep.key not in subset_ids)
        refined_parameters = self._coordinate_refine(seed_candidate.parameters, codec.specs, model_ir, subset, target_features)
        best_subset_breakdown, _ = self._evaluate_parameters(
            refined_parameters,
            model_ir,
            subset,
            (),
            target_features,
        )
        if self._config.gradient_steps > 0:
            raw = torch.tensor(codec.encode(refined_parameters), dtype=torch.float32, requires_grad=True)
            optimizer = torch.optim.Adam([raw], lr=self._config.learning_rate)
            for _ in range(self._config.gradient_steps):
                optimizer.zero_grad()
                decoded = codec.decode_tensor(raw)
                loss = self._differentiable_loss(decoded, model_ir, subset)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([raw], max_norm=5.0)
                optimizer.step()
            gradient_parameters = codec.decode_numpy(raw.detach().cpu().numpy())
            gradient_subset_breakdown, _ = self._evaluate_parameters(
                gradient_parameters,
                model_ir,
                subset,
                (),
                target_features,
            )
            if gradient_subset_breakdown.total <= best_subset_breakdown.total:
                refined_parameters = gradient_parameters
                best_subset_breakdown = gradient_subset_breakdown
        subset_breakdown, _ = self._evaluate_parameters(
            refined_parameters,
            model_ir,
            subset,
            (),
            target_features,
        )
        internal_validation_breakdown, _ = self._evaluate_parameters(
            refined_parameters,
            model_ir,
            internal_validation_sweeps,
            (),
            target_features,
        )
        train_breakdown, holdout_breakdown = self._evaluate_parameters(
            refined_parameters,
            model_ir,
            training_sweeps,
            holdout_sweeps,
            target_features,
        )
        internal_validation_gap = max(0.0, internal_validation_breakdown.total - subset_breakdown.total)
        complexity_penalty, complexity_support_score, complexity_penalty_multiplier, support_by_tag = (
            self._complexity_penalty(motif, model_ir, training_sweeps, target_features)
        )
        ranking_score = (
            train_breakdown.total
            + self._config.internal_validation_weight * internal_validation_breakdown.total
            + self._config.heldout_weight * holdout_breakdown.total
            + complexity_penalty
        )
        diagnostics = {
            "complexity_penalty": float(complexity_penalty),
            "complexity_support_score": float(complexity_support_score),
            "complexity_penalty_multiplier": float(complexity_penalty_multiplier),
            "internal_validation_total": float(internal_validation_breakdown.total),
        }
        for tag, support in support_by_tag.items():
            diagnostics[f"evidence_support_{tag}"] = float(support)
        return _RefinedCandidate(
            parameters=refined_parameters,
            subset_breakdown=subset_breakdown,
            internal_validation_breakdown=internal_validation_breakdown,
            train_breakdown=train_breakdown,
            holdout_breakdown=holdout_breakdown,
            ranking_score=float(ranking_score),
            internal_validation_gap=float(internal_validation_gap),
            bootstrap_sweep_ids=seed_candidate.bootstrap_sweep_ids,
            diagnostics=diagnostics,
        )

    def _complexity_penalty(
        self,
        motif: MotifTemplate,
        model_ir: CellModelIR,
        training_sweeps: tuple[SweepRecording, ...],
        target_features: Mapping[str, SweepFeatures],
    ) -> tuple[float, float, float, dict[str, float]]:
        complexity = max(0, len(model_ir.mechanisms) - 3)
        if complexity <= 0 or self._config.complexity_penalty_base <= 0.0:
            return 0.0, 0.0, 1.0, {}
        support_by_tag = _motif_evidence_support(training_sweeps, target_features)
        relevant_tags = [tag for tag in ("delay", "rebound", "adaptation", "bursting") if tag in motif.tags]
        evidence_support = float(np.mean([support_by_tag.get(tag, 0.0) for tag in relevant_tags])) if relevant_tags else 0.0
        multiplier = 1.0
        if self._config.evidence_complexity_discount > 0.0 and relevant_tags:
            multiplier = max(0.25, 1.0 - self._config.evidence_complexity_discount * evidence_support)
        penalty = self._config.complexity_penalty_base * complexity * multiplier
        return float(penalty), evidence_support, float(multiplier), support_by_tag

    def _coordinate_refine(
        self,
        initial_parameters: Mapping[str, float],
        specs: tuple[ParameterSpec, ...],
        model_ir: CellModelIR,
        sweeps: tuple[SweepRecording, ...],
        target_features: Mapping[str, SweepFeatures],
    ) -> dict[str, float]:
        best_parameters = dict(initial_parameters)
        best_breakdown, _ = self._evaluate_parameters(best_parameters, model_ir, sweeps, (), target_features)
        best_score = best_breakdown.total
        step_scale = self._config.coordinate_step_scale
        for _ in range(self._config.coordinate_rounds):
            improved = False
            for spec in specs:
                trial_values = self._proposal_values(best_parameters[spec.name], spec, step_scale)
                for trial_value in trial_values:
                    candidate = dict(best_parameters)
                    candidate[spec.name] = trial_value
                    breakdown, _ = self._evaluate_parameters(candidate, model_ir, sweeps, (), target_features)
                    if breakdown.total < best_score:
                        best_parameters = candidate
                        best_score = breakdown.total
                        improved = True
            step_scale *= 0.5
            if not improved:
                break
        return best_parameters

    def _proposal_values(self, current_value: float, spec: ParameterSpec, step_scale: float) -> tuple[float, float]:
        if spec.transform == "log":
            lower = math.log10(spec.lower)
            upper = math.log10(spec.upper)
            current = math.log10(current_value)
            step = step_scale * (upper - lower)
            return (
                float(np.clip(10 ** (current - step), spec.lower, spec.upper)),
                float(np.clip(10 ** (current + step), spec.lower, spec.upper)),
            )
        span = spec.upper - spec.lower
        return (
            float(np.clip(current_value - step_scale * span, spec.lower, spec.upper)),
            float(np.clip(current_value + step_scale * span, spec.lower, spec.upper)),
        )

    def _channel_support(
        self,
        motif: MotifTemplate,
        posterior_intervals: Mapping[str, tuple[float, float]],
        best_parameters: Mapping[str, float],
    ) -> tuple[dict[str, float], tuple[str, ...]]:
        channel_support: dict[str, float] = {}
        pruned_channels: list[str] = []
        for channel_name in motif.channel_names:
            if channel_name == "leak":
                channel_support[channel_name] = 1.0
                continue
            param_name = motif.conductance_param_name(channel_name)
            spec = next((spec for spec in motif.parameters if spec.name == param_name), None)
            if spec is None:
                continue
            low, high = posterior_intervals.get(param_name, (best_parameters[param_name], best_parameters[param_name]))
            normalized = (best_parameters[param_name] - spec.lower) / max(1e-9, spec.upper - spec.lower)
            interval_high = (high - spec.lower) / max(1e-9, spec.upper - spec.lower)
            support = float(max(0.0, min(1.0, 0.6 * normalized + 0.4 * interval_high)))
            channel_support[channel_name] = support
            if channel_name not in {"na_fast", "kdr"} and interval_high < self._config.pruning_activity_threshold:
                pruned_channels.append(channel_name)
        return channel_support, tuple(pruned_channels)

    def _differentiable_loss(
        self,
        decoded_parameters: Mapping[str, torch.Tensor],
        model_ir: CellModelIR,
        sweeps: tuple[SweepRecording, ...],
    ) -> torch.Tensor:
        total = torch.tensor(0.0, dtype=torch.float32)
        weights = self._config.loss_weights
        for sweep in sweeps:
            prediction, _ = self._backend.simulate_torch(model_ir, decoded_parameters, sweep.protocol, record_states=False)
            target = torch.as_tensor(sweep.voltage_mV, dtype=prediction.dtype)
            waveform = F.smooth_l1_loss(prediction, target, beta=5.0)
            prediction_dvdt = torch.diff(prediction) / max(1e-6, float(sweep.protocol.dt_ms))
            target_dvdt = torch.diff(target) / max(1e-6, float(sweep.protocol.dt_ms))
            derivative = F.smooth_l1_loss(
                prediction_dvdt,
                target_dvdt,
                beta=20.0,
            )
            mask = np.ones(target.shape[0], dtype=bool)
            active_window = sweep.protocol.active_window()
            if active_window is not None:
                start, stop = active_window
                mask[:] = False
                mask[start:stop] = True
            target_events = detect_spike_events(sweep.voltage_mV, sweep.protocol.dt_ms)
            exclusion = int(round(2.5 / max(1e-6, sweep.protocol.dt_ms)))
            for event in target_events:
                left = max(0, event.threshold_index - exclusion)
                right = min(target.shape[0], (event.fast_trough_index or event.peak_index) + exclusion)
                mask[left:right] = False
            mask_tensor = torch.as_tensor(mask, dtype=torch.bool, device=prediction.device)
            subthreshold = torch.tensor(0.0, dtype=prediction.dtype, device=prediction.device)
            if torch.any(mask_tensor):
                subthreshold = F.smooth_l1_loss(prediction[mask_tensor], target[mask_tensor], beta=3.0)
            total = total + (
                weights.waveform * waveform
                + weights.derivative * derivative
                + weights.subthreshold * subthreshold
            )
        sparsity = torch.tensor(0.0, dtype=total.dtype)
        for name, value in decoded_parameters.items():
            if name.startswith("gbar_"):
                sparsity = sparsity + torch.clamp(value / 50.0, max=1.0)
        return total / max(1, len(sweeps)) + weights.sparsity * 0.05 * sparsity

    def _evaluate_parameters(
        self,
        parameters: Mapping[str, float],
        model_ir: CellModelIR,
        training_sweeps: tuple[SweepRecording, ...],
        holdout_sweeps: tuple[SweepRecording, ...],
        target_features: Mapping[str, SweepFeatures],
    ) -> tuple[LossBreakdown, LossBreakdown]:
        parameter_key = tuple(sorted((name, round(float(value), 10)) for name, value in parameters.items()))
        train_breakdowns = []
        for sweep in training_sweeps:
            prediction_voltage = self._cached_voltage(model_ir, parameter_key, parameters, sweep.protocol)
            train_breakdowns.append(
                compare_sweep(
                    sweep,
                    prediction_voltage,
                    parameters,
                    target_features=target_features.get(sweep.key),
                    weights=self._config.loss_weights,
                )
            )
        holdout_breakdowns = []
        for sweep in holdout_sweeps:
            prediction_voltage = self._cached_voltage(model_ir, parameter_key, parameters, sweep.protocol)
            breakdown = compare_sweep(
                sweep,
                prediction_voltage,
                parameters,
                target_features=target_features.get(sweep.key),
                weights=self._config.loss_weights,
            )
            holdout_breakdowns.append(replace(breakdown, heldout=breakdown.total))
        train_agg = aggregate_breakdowns(train_breakdowns, heldout_weight=0.0)
        holdout_agg = aggregate_breakdowns(holdout_breakdowns, heldout_weight=0.0)
        return train_agg, holdout_agg

    def _cached_voltage(
        self,
        model_ir: CellModelIR,
        parameter_key: tuple[tuple[str, float], ...],
        parameters: Mapping[str, float],
        protocol,
    ) -> np.ndarray:
        current_digest = hashlib.blake2b(np.asarray(protocol.current, dtype=np.float64).tobytes(), digest_size=16).hexdigest()
        protocol_signature = (
            protocol.protocol_id,
            int(protocol.current.shape[0]),
            round(float(protocol.dt_ms), 8),
            current_digest,
        )
        cache_key = (model_ir.model_id, parameter_key, protocol_signature)
        if cache_key not in self._simulation_cache:
            self._simulation_cache[cache_key] = self._backend.simulate(model_ir, parameters, protocol).voltage_mV
        return self._simulation_cache[cache_key]


def summarize_uncertainty(
    posterior_samples: tuple[Mapping[str, float], ...],
    specs: tuple[ParameterSpec, ...],
) -> tuple[dict[str, tuple[float, float]], tuple[str, ...]]:
    intervals: dict[str, tuple[float, float]] = {}
    weakly_constrained: list[str] = []
    if not posterior_samples:
        return intervals, ()
    for spec in specs:
        values = np.asarray([sample[spec.name] for sample in posterior_samples], dtype=np.float64)
        low = float(np.quantile(values, 0.1))
        high = float(np.quantile(values, 0.9))
        intervals[spec.name] = (low, high)
        if spec.transform == "log":
            full_span = math.log10(spec.upper) - math.log10(spec.lower)
            sample_span = math.log10(max(high, 1e-12)) - math.log10(max(low, 1e-12))
        else:
            full_span = spec.upper - spec.lower
            sample_span = high - low
        if full_span > 0 and sample_span / full_span > 0.55:
            weakly_constrained.append(spec.name)
    return intervals, tuple(weakly_constrained)


def _passive_seed_is_reliable(parameters: Mapping[str, float], specs: tuple[ParameterSpec, ...]) -> bool:
    tracked = {"gbar_leak_soma", "e_leak_mV", "cm_uF_cm2"}
    spec_by_name = {spec.name: spec for spec in specs if spec.name in tracked}
    if tracked - spec_by_name.keys():
        return False
    near_bound = 0
    for name, spec in spec_by_name.items():
        value = float(parameters.get(name, spec.default))
        if spec.transform == "log":
            lower = math.log10(spec.lower)
            upper = math.log10(spec.upper)
            position = (math.log10(max(value, spec.lower)) - lower) / max(1e-9, upper - lower)
        else:
            position = (value - spec.lower) / max(1e-9, spec.upper - spec.lower)
        if position <= 0.05 or position >= 0.95:
            near_bound += 1
    return near_bound <= 1


def _motif_evidence_support(
    sweeps: tuple[SweepRecording, ...],
    target_features: Mapping[str, SweepFeatures],
) -> dict[str, float]:
    feature_rows = [target_features.get(sweep.key) for sweep in sweeps]
    rows = [features for features in feature_rows if features is not None]
    if not rows:
        return {"delay": 0.0, "rebound": 0.0, "adaptation": 0.0, "bursting": 0.0}

    delay_support = max(
        (
            max(0.0, min(1.0, ((features.first_spike_latency_ms or 0.0) - 120.0) / 480.0))
            for features in rows
            if features.spike_count > 0
        ),
        default=0.0,
    )
    rebound_support = max(
        (
            max(
                max(0.0, min(1.0, features.rebound_spike_count / 1.0)),
                max(0.0, min(0.75, ((0.92 - (features.sag_ratio or 1.0)) / 0.2))),
            )
            for features in rows
        ),
        default=0.0,
    )
    adaptation_values = [
        max(0.0, min(1.0, ((features.adaptation_ratio or 1.0) - 1.05) / 0.85))
        for features in rows
        if features.spike_count >= 3
    ]
    adaptation_support = float(np.mean(adaptation_values)) if adaptation_values else 0.0
    bursting_support = max(
        (
            max(0.0, min(1.0, (features.spike_count - 3.0) / 6.0))
            for features in rows
            if features.spike_count > 0
        ),
        default=0.0,
    )
    return {
        "delay": float(delay_support),
        "rebound": float(rebound_support),
        "adaptation": float(adaptation_support),
        "bursting": float(bursting_support),
    }
