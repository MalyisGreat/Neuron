from __future__ import annotations

from dataclasses import dataclass
import importlib
import math
from typing import Any, Mapping

import numpy as np

from ..features import SweepFeatures, extract_sweep_features
from ..ir import CellModelIR, DatasetBundle, ParameterSpec, SweepRecording
from ..library import MotifTemplate
from ..losses import LossWeights, aggregate_breakdowns, compare_sweep


class OptionalDependencyUnavailable(RuntimeError):
    pass


def optional_import(module_name: str) -> Any | None:
    try:
        return importlib.import_module(module_name)
    except Exception:
        return None


def require_dependency(module_name: str) -> Any:
    module = optional_import(module_name)
    if module is None:
        raise OptionalDependencyUnavailable(
            f"Optional dependency '{module_name}' is not installed in this environment."
        )
    return module


@dataclass(frozen=True)
class DependencyStatus:
    name: str
    available: bool
    note: str = ""


def dependency_status() -> tuple[DependencyStatus, ...]:
    modules = {
        "pynwb": ("pynwb", "NWB ingestion"),
        "allensdk": ("allensdk.core.cell_types_cache", "Allen Cell Types fetch"),
        "neuron": ("neuron", "NEURON backend"),
        "jaxley": ("jaxley", "Differentiable Jaxley backend"),
        "efel": ("efel", "e-feature extraction"),
        "ipfx": ("ipfx", "Allen spike features and QC"),
        "bluepyopt": ("bluepyopt.optimisations", "Baseline evolutionary fitting"),
        "bluepyopt.ephys": ("bluepyopt.ephys", "BluePyOpt ephys helper stack"),
        "sbi": ("sbi", "Simulation-based inference"),
    }
    statuses = []
    for status_name, (module_name, note) in modules.items():
        statuses.append(DependencyStatus(name=status_name, available=optional_import(module_name) is not None, note=note))
    return tuple(statuses)


@dataclass(frozen=True)
class BluePyOptBaselineResult:
    dataset_id: str
    model_id: str
    optimizer: str
    generations: int
    offspring_size: int
    seed: int
    train_total_loss: float
    holdout_total_loss: float
    objective_values: tuple[float, ...]
    best_parameters: Mapping[str, float]
    history: tuple[Mapping[str, Any], ...]
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "model_id": self.model_id,
            "optimizer": self.optimizer,
            "generations": self.generations,
            "offspring_size": self.offspring_size,
            "seed": self.seed,
            "train_total_loss": self.train_total_loss,
            "holdout_total_loss": self.holdout_total_loss,
            "objective_values": list(self.objective_values),
            "best_parameters": dict(self.best_parameters),
            "history": [dict(item) for item in self.history],
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class _SearchParameter:
    search_name: str
    actual_name: str
    lower: float
    upper: float
    default: float
    transform: str

    @classmethod
    def from_spec(cls, spec: ParameterSpec) -> "_SearchParameter":
        if spec.transform == "log":
            return cls(
                search_name=f"log10_{spec.name}",
                actual_name=spec.name,
                lower=math.log10(spec.lower),
                upper=math.log10(spec.upper),
                default=math.log10(spec.default),
                transform=spec.transform,
            )
        return cls(
            search_name=spec.name,
            actual_name=spec.name,
            lower=spec.lower,
            upper=spec.upper,
            default=spec.default,
            transform=spec.transform,
        )

    def decode(self, value: float) -> float:
        if self.transform == "log":
            return float(10 ** value)
        return float(value)


class BluePyOptBaselineAdapter:
    def available(self) -> bool:
        required = (
            "bluepyopt",
            "bluepyopt.evaluators",
            "bluepyopt.objectives",
            "bluepyopt.optimisations",
            "bluepyopt.parameters",
        )
        return all(optional_import(module_name) is not None for module_name in required)

    def ephys_available(self) -> bool:
        return optional_import("bluepyopt.ephys") is not None

    def build_baseline_recipe(self, dataset: DatasetBundle, motif: MotifTemplate) -> dict[str, Any]:
        return {
            "dataset_id": dataset.cell_id,
            "motif_id": motif.motif_id,
            "parameter_names": [spec.name for spec in motif.parameters],
            "protocol_ids": [sweep.protocol.protocol_id for sweep in dataset.sweeps],
            "engine": "bluepyopt.optimisations.DEAPOptimisation",
            "direct_optimisation_available": self.available(),
            "ephys_available": self.ephys_available(),
            "note": "Use BluePyOpt's direct DEAP optimiser path in this project; the legacy bluepyopt.ephys stack is environment-dependent.",
        }

    def run_baseline(
        self,
        dataset: DatasetBundle,
        model_ir: CellModelIR,
        *,
        loss_weights: LossWeights | None = None,
        generations: int = 6,
        offspring_size: int = 12,
        seed: int = 0,
    ) -> BluePyOptBaselineResult:
        if not self.available():
            raise OptionalDependencyUnavailable(
                "BluePyOpt direct optimisation modules are not installed in this environment."
            )

        bp_evaluators = require_dependency("bluepyopt.evaluators")
        bp_objectives = require_dependency("bluepyopt.objectives")
        bp_optimisations = require_dependency("bluepyopt.optimisations")
        bp_parameters = require_dependency("bluepyopt.parameters")

        search_specs = tuple(_SearchParameter.from_spec(spec) for spec in model_ir.parameters)
        resolved_weights = loss_weights or LossWeights()

        class DirectEvaluator(bp_evaluators.Evaluator):
            def __init__(self) -> None:
                objectives = [bp_objectives.Objective("selection_loss")]
                params = [
                    bp_parameters.Parameter(search_spec.search_name, bounds=(search_spec.lower, search_spec.upper))
                    for search_spec in search_specs
                ]
                super().__init__(objectives=objectives, params=params)
                self.param_names = [search_spec.search_name for search_spec in search_specs]
                self._simulation_cache: dict[
                    tuple[str, tuple[tuple[str, float], ...], tuple[Any, ...]],
                    np.ndarray,
                ] = {}
                self._training_sweeps = dataset.training_sweeps() or dataset.sweeps
                self._holdout_sweeps = dataset.holdout_sweeps()
                self._target_features = {
                    sweep.protocol.protocol_id: extract_sweep_features(sweep) for sweep in dataset.sweeps
                }

            def evaluate_with_dicts(self, param_dict):
                values = [float(param_dict[search_spec.search_name]) for search_spec in search_specs]
                return self.evaluate_with_lists(values)

            def evaluate_with_lists(self, params):
                decoded = self.decode(params)
                train_breakdown, _ = self.evaluate_candidate(decoded)
                return [float(train_breakdown.total)]

            def init_simulator_and_evaluate_with_lists(self, params):
                return self.evaluate_with_lists(params)

            def decode(self, params: list[float] | tuple[float, ...]) -> dict[str, float]:
                decoded: dict[str, float] = {}
                for index, search_spec in enumerate(search_specs):
                    raw_value = float(np.clip(params[index], search_spec.lower, search_spec.upper))
                    decoded[search_spec.actual_name] = search_spec.decode(raw_value)
                return decoded

            def evaluate_candidate(self, parameters: Mapping[str, float]):
                parameter_key = tuple(sorted((name, round(float(value), 10)) for name, value in parameters.items()))
                train_breakdowns = [
                    compare_sweep(
                        sweep,
                        self._cached_voltage(parameter_key, parameters, sweep),
                        parameters,
                        target_features=self._target_features.get(sweep.protocol.protocol_id),
                        weights=resolved_weights,
                    )
                    for sweep in self._training_sweeps
                ]
                holdout_breakdowns = [
                    compare_sweep(
                        sweep,
                        self._cached_voltage(parameter_key, parameters, sweep),
                        parameters,
                        target_features=self._target_features.get(sweep.protocol.protocol_id),
                        weights=resolved_weights,
                    )
                    for sweep in self._holdout_sweeps
                ]
                return aggregate_breakdowns(train_breakdowns, heldout_weight=0.0), aggregate_breakdowns(
                    holdout_breakdowns, heldout_weight=0.0
                )

            def _cached_voltage(
                self,
                parameter_key: tuple[tuple[str, float], ...],
                parameters: Mapping[str, float],
                sweep: SweepRecording,
            ) -> np.ndarray:
                protocol = sweep.protocol
                protocol_signature = (
                    protocol.protocol_id,
                    int(protocol.current.shape[0]),
                    round(float(protocol.dt_ms), 8),
                    round(float(np.min(protocol.current)), 8),
                    round(float(np.max(protocol.current)), 8),
                    round(float(np.mean(protocol.current)), 8),
                )
                cache_key = (model_ir.model_id, parameter_key, protocol_signature)
                if cache_key not in self._simulation_cache:
                    self._simulation_cache[cache_key] = self_backend.simulate(model_ir, parameters, protocol).voltage_mV
                return self._simulation_cache[cache_key]

        self_backend = getattr(self, "_backend", None)
        if self_backend is None:
            raise OptionalDependencyUnavailable(
                "BluePyOpt baseline execution requires a simulation backend; use run_baseline_with_backend()."
            )

        evaluator = DirectEvaluator()
        optimisation = bp_optimisations.DEAPOptimisation(
            evaluator=evaluator,
            seed=seed,
            offspring_size=offspring_size,
        )
        population, hof, logbook, _history = optimisation.run(max_ngen=generations, offspring_size=offspring_size)
        best_individual = list(hof[0]) if len(hof) > 0 else list(min(population, key=lambda item: item.fitness.sum))
        best_parameters = evaluator.decode(best_individual)
        train_breakdown, holdout_breakdown = evaluator.evaluate_candidate(best_parameters)
        history = tuple(_normalize_logbook_entry(entry) for entry in list(logbook))
        return BluePyOptBaselineResult(
            dataset_id=dataset.cell_id,
            model_id=model_ir.model_id,
            optimizer="bluepyopt.optimisations.DEAPOptimisation",
            generations=generations,
            offspring_size=offspring_size,
            seed=seed,
            train_total_loss=float(train_breakdown.total),
            holdout_total_loss=float(holdout_breakdown.total),
            objective_values=tuple(float(value) for value in getattr(hof[0].fitness, "values", (train_breakdown.total,)))
            if len(hof) > 0
            else (float(train_breakdown.total),),
            best_parameters=best_parameters,
            history=history,
            notes=(
                "This baseline uses BluePyOpt's direct DEAP optimiser path with the project's own loss and backend.",
                "It does not rely on bluepyopt.ephys, which is a separate compatibility surface.",
            ),
        )

    def run_baseline_with_backend(
        self,
        dataset: DatasetBundle,
        model_ir: CellModelIR,
        *,
        backend,
        loss_weights: LossWeights | None = None,
        generations: int = 6,
        offspring_size: int = 12,
        seed: int = 0,
    ) -> BluePyOptBaselineResult:
        self._backend = backend
        try:
            return self.run_baseline(
                dataset,
                model_ir,
                loss_weights=loss_weights,
                generations=generations,
                offspring_size=offspring_size,
                seed=seed,
            )
        finally:
            self._backend = None


def _normalize_logbook_entry(entry: Mapping[str, Any]) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    for key, value in dict(entry).items():
        if isinstance(value, np.generic):
            normalized[str(key)] = value.item()
        else:
            normalized[str(key)] = value
    return normalized


class SBIAdapter:
    def available(self) -> bool:
        return optional_import("sbi") is not None

    def build_prior_spec(self, motif: MotifTemplate) -> dict[str, Any]:
        priors = []
        for spec in motif.parameters:
            priors.append(
                {
                    "name": spec.name,
                    "lower": spec.lower,
                    "upper": spec.upper,
                    "transform": spec.transform,
                }
            )
        return {
            "motif_id": motif.motif_id,
            "priors": priors,
            "posterior_target": "family-level posterior over bounded conductance parameters",
        }


class ExternalFeatureAdapter:
    def status(self) -> dict[str, bool]:
        return {
            "efel": optional_import("efel") is not None,
            "ipfx": optional_import("ipfx") is not None,
        }
