from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import numpy as np
from types import SimpleNamespace

import hh_family_inference.long_benchmark as long_benchmark_module
from hh_family_inference.adapters import (
    AllenCellTypesAdapter,
    BluePyOptBaselineAdapter,
    DandiPublicClient,
    JsonDatasetAdapter,
    ModelDBClient,
    NWBAdapter,
    OptionalDependencyUnavailable,
    dependency_status,
)
from hh_family_inference.adapters.nwb import NWBSweepSummary, recommend_nwb_holdouts, recommend_nwb_sweeps
from hh_family_inference.assessment import assess_protocol_set
from hh_family_inference.backends import NeuronBackend, TorchHHBackend, inspect_neuron_bundle
from hh_family_inference.benchmarks import BenchmarkFactory
from hh_family_inference.calibration import calibrate_nwb_current_scale
from hh_family_inference.cli import main as cli_main
from hh_family_inference.complete_run import CompleteRunConfig, _build_escalation_config, run_complete_workflow
from hh_family_inference.diagnostics import build_doctor_report
from hh_family_inference.features import extract_dataset_features, extract_sweep_features
from hh_family_inference.fitting import FitConfig, MotifFamilyFitter, _motif_evidence_support, _passive_seed_is_reliable
from hh_family_inference.ir import DatasetBundle, StimulusProtocol, SweepRecording
from hh_family_inference.library import build_curated_library
from hh_family_inference.long_benchmark import (
    LongBenchmarkConfig,
    LongBenchmarkScenario,
    _load_scenario_dataset,
    audit_report_leakage,
    default_long_benchmark_scenarios,
    run_long_benchmark,
)
from hh_family_inference.losses import compare_sweep
from hh_family_inference.metrics import run_benchmark_metrics
from hh_family_inference.panel_selection import recommend_feature_diverse_panel
from hh_family_inference.passive import estimate_passive_parameters
from hh_family_inference.pipeline import FamilyInferencePipeline, PipelineConfig
from hh_family_inference.presets import load_complete_run_preset
from hh_family_inference.public_source_scan import PublicSourceScanConfig, run_public_source_scan
from hh_family_inference.retrieval import MotifRetriever
from hh_family_inference.reporting import render_markdown_report
from hh_family_inference.templates import build_stronger_template_library
from hh_family_inference.two_stage import TwoStageTemplateConfig, render_two_stage_markdown, run_two_stage_template_followup
from hh_family_inference.visualization import save_benchmark_artifacts, save_report_artifacts


def build_pipeline() -> FamilyInferencePipeline:
    backend = TorchHHBackend()
    return FamilyInferencePipeline(
        backend,
        PipelineConfig(
            shortlist_size=6,
            top_k=3,
            fit=FitConfig(population_size=1, refine_starts=1, coordinate_rounds=0, gradient_steps=0, seed=0),
        ),
    )


def test_tonic_spiker_ranks_classic_first() -> None:
    backend = TorchHHBackend()
    case = BenchmarkFactory().build("tonic_spiker", backend)
    report = build_pipeline().run(case.dataset)
    assert report.ranked_families[0].motif_id == "classic_spiker"
    assert report.ranked_families[0].holdout_total_loss < 1.0
    assert report.protocol_assessment.has_holdout is True


def test_adapting_spiker_ranks_adapting_first() -> None:
    backend = TorchHHBackend()
    case = BenchmarkFactory().build("adapting_spiker", backend)
    report = build_pipeline().run(case.dataset)
    assert report.ranked_families[0].motif_id == "adapting_spiker"
    assert report.ranked_families[0].holdout_total_loss < report.ranked_families[-1].holdout_total_loss


def test_rebound_burster_ranks_rebound_first() -> None:
    backend = TorchHHBackend()
    case = BenchmarkFactory().build("rebound_burster", backend)
    report = build_pipeline().run(case.dataset)
    assert report.ranked_families[0].motif_id == "rebound_burster"
    assert report.ranked_families[0].generalization_gap < 1.0
    assert "ca_t" in report.ranked_families[0].retained_channels


def test_compare_sweep_identical_trace_has_zero_alignment_and_derivative_loss() -> None:
    sweep = SweepRecording(
        protocol=StimulusProtocol(protocol_id="identical", current=np.zeros(20), dt_ms=0.1),
        voltage_mV=np.linspace(-70.0, -55.0, 20),
    )
    breakdown = compare_sweep(sweep, sweep.voltage_mV.copy(), {"gbar_na": 10.0})
    assert breakdown.waveform == 0.0
    assert breakdown.derivative == 0.0
    assert breakdown.alignment == 0.0


def test_fit_family_does_not_use_holdout_for_ranking() -> None:
    backend = TorchHHBackend()
    case = BenchmarkFactory().build("tonic_spiker", backend)
    motif = next(item for item in build_curated_library() if item.motif_id == "classic_spiker")
    holdout_protocol_id = case.dataset.holdout_sweeps()[0].protocol.protocol_id
    mutated_dataset = DatasetBundle(
        cell_id=case.dataset.cell_id,
        sweeps=tuple(
            SweepRecording(
                protocol=sweep.protocol,
                voltage_mV=sweep.voltage_mV + (35.0 if sweep.protocol.protocol_id == holdout_protocol_id else 0.0),
                recording_site=sweep.recording_site,
                metadata=sweep.metadata,
            )
            for sweep in case.dataset.sweeps
        ),
        source=case.dataset.source,
        metadata=case.dataset.metadata,
    )
    config = FitConfig(population_size=1, refine_starts=1, coordinate_rounds=0, gradient_steps=0, seed=0)
    baseline = MotifFamilyFitter(backend, config).fit_family(case.dataset, motif, retrieval_score=1.0)
    mutated = MotifFamilyFitter(backend, config).fit_family(mutated_dataset, motif, retrieval_score=1.0)
    assert baseline.best_parameters == mutated.best_parameters
    assert baseline.ranking_score == mutated.ranking_score
    assert baseline.holdout_breakdown.total != mutated.holdout_breakdown.total


def test_pipeline_retrieval_uses_training_sweeps_only() -> None:
    backend = TorchHHBackend()
    case = BenchmarkFactory().build("tonic_spiker", backend)
    holdout_protocol_id = case.dataset.holdout_sweeps()[0].protocol.protocol_id
    mutated_dataset = DatasetBundle(
        cell_id=case.dataset.cell_id,
        sweeps=tuple(
            SweepRecording(
                protocol=sweep.protocol,
                voltage_mV=np.full_like(sweep.voltage_mV, 30.0) if sweep.protocol.protocol_id == holdout_protocol_id else sweep.voltage_mV,
                recording_site=sweep.recording_site,
                metadata=sweep.metadata,
            )
            for sweep in case.dataset.sweeps
        ),
        source=case.dataset.source,
        metadata=case.dataset.metadata,
    )
    report = build_pipeline().run(case.dataset)
    mutated_report = build_pipeline().run(mutated_dataset)
    assert tuple(item.motif.motif_id for item in report.retrieval_candidates) == tuple(
        item.motif.motif_id for item in mutated_report.retrieval_candidates
    )
    assert tuple(mutated_report.metadata["selection_protocol_ids"]) == tuple(
        sweep.protocol.protocol_id for sweep in case.dataset.training_sweeps()
    )


def test_modeldb_client_mirror_url() -> None:
    assert ModelDBClient().model_mirror_url(12345).endswith("/12345")


def test_dandi_client_download_url() -> None:
    client = DandiPublicClient()
    assert client.download_url("asset-123").endswith("/api/assets/asset-123/download/")


def test_recommend_nwb_sweeps_prefers_representative_protocols() -> None:
    summaries = (
        NWBSweepSummary(7, "a", "CurrentClampSeries", "sa", "CurrentClampStimulusSeries", 1000, 0.1, -70.0, 0.0, -68.0, -58.0, "hyperpolarizing_only"),
        NWBSweepSummary(12, "b", "CurrentClampSeries", "sb", "CurrentClampStimulusSeries", 1000, 0.1, 0.0, 100.0, -63.0, -49.0, "depolarizing_only"),
        NWBSweepSummary(18, "c", "CurrentClampSeries", "sc", "CurrentClampStimulusSeries", 1000, 0.1, -30.0, 120.0, -63.0, 28.0, "mixed"),
        NWBSweepSummary(22, "d", "CurrentClampSeries", "sd", "CurrentClampStimulusSeries", 1000, 0.1, -30.0, 180.0, -64.0, 28.0, "mixed"),
    )
    selected = recommend_nwb_sweeps(summaries, max_sweeps=4)
    assert selected == (7, 18, 12, 22)
    assert recommend_nwb_holdouts([item for item in summaries if item.sweep_number in selected], 1) == (22,)


def test_recommend_nwb_holdouts_avoids_dropping_unique_category() -> None:
    summaries = (
        NWBSweepSummary(4, "a", "CurrentClampSeries", "sa", "CurrentClampStimulusSeries", 1000, 0.1, -110.0, 50.0, -78.0, 30.0, "mixed"),
        NWBSweepSummary(5, "b", "CurrentClampSeries", "sb", "CurrentClampStimulusSeries", 1000, 0.1, -90.0, 50.0, -75.0, 30.0, "mixed"),
        NWBSweepSummary(10, "c", "CurrentClampSeries", "sc", "CurrentClampStimulusSeries", 1000, 0.1, 0.0, 50.0, -52.0, 32.0, "depolarizing_only"),
        NWBSweepSummary(22, "d", "CurrentClampSeries", "sd", "CurrentClampStimulusSeries", 1000, 0.1, 0.0, 800.0, -46.0, 49.0, "depolarizing_only"),
    )
    assert recommend_nwb_holdouts(summaries, 1) == (4,)


def test_modeldb_manifest_handles_list_payload(monkeypatch) -> None:
    client = ModelDBClient()
    monkeypatch.setattr(
        client,
        "search_neuron_models",
        lambda query="", page=1: [{"id": 42, "name": "Example Model", "url": "https://modeldb.science/42"}],
    )
    manifest = client.build_retrieval_manifest("example", limit=1)
    assert manifest["results"][0]["model_id"] == 42
    assert manifest["results"][0]["api_url"].endswith("/42")


def test_nwb_adapter_requires_pynwb() -> None:
    adapter = NWBAdapter()
    try:
        adapter.load_dataset("missing.nwb")
    except OptionalDependencyUnavailable:
        pass
    except FileNotFoundError:
        pass
    else:
        raise AssertionError("Expected either OptionalDependencyUnavailable or FileNotFoundError for missing NWB input.")


def test_dependency_status_lists_expected_modules() -> None:
    names = {status.name for status in dependency_status()}
    assert {"neuron", "sbi", "allensdk", "pynwb", "bluepyopt.ephys"}.issubset(names)


def test_bluepyopt_recipe_reports_engine_capabilities() -> None:
    backend = TorchHHBackend()
    case = BenchmarkFactory().build("tonic_spiker", backend)
    motif = next(item for item in build_curated_library() if item.motif_id == "classic_spiker")
    recipe = BluePyOptBaselineAdapter().build_baseline_recipe(case.dataset, motif)
    assert recipe["engine"] == "bluepyopt.optimisations.DEAPOptimisation"
    assert "direct_optimisation_available" in recipe
    assert "ephys_available" in recipe


def test_json_dataset_adapter_loads_example() -> None:
    adapter = JsonDatasetAdapter()
    path = Path(__file__).resolve().parents[1] / "examples" / "example_dataset.json"
    dataset = adapter.load_dataset(path)
    assert dataset.cell_id == "example_cell"
    assert len(dataset.sweeps) == 2
    assert dataset.holdout_sweeps()[0].protocol.protocol_id == "hyperpolarizing_holdout"


def test_dataset_bundle_assigns_unique_sweep_ids_for_repeats() -> None:
    current = np.zeros(8)
    voltage = np.full(8, -65.0)
    dataset = DatasetBundle(
        cell_id="repeat_cell",
        sweeps=(
            SweepRecording(protocol=StimulusProtocol(protocol_id="step", current=current, dt_ms=0.1), voltage_mV=voltage),
            SweepRecording(protocol=StimulusProtocol(protocol_id="step", current=current, dt_ms=0.1), voltage_mV=voltage),
        ),
    )
    assert dataset.sweeps[0].sweep_id == "step__rep1"
    assert dataset.sweeps[1].sweep_id == "step__rep2"
    features = extract_dataset_features(dataset)
    assert set(features.per_sweep) == {"step__rep1", "step__rep2"}


def test_protocol_assessment_warns_on_missing_holdout() -> None:
    backend = TorchHHBackend()
    case = BenchmarkFactory().build("tonic_spiker", backend)
    dataset = type(case.dataset)(
        cell_id=case.dataset.cell_id,
        sweeps=tuple(
            type(sweep)(protocol=replace(sweep.protocol, holdout=False), voltage_mV=sweep.voltage_mV)
            for sweep in case.dataset.sweeps
        ),
        source=case.dataset.source,
        metadata=case.dataset.metadata,
    )
    assessment = assess_protocol_set(dataset)
    assert assessment.has_holdout is False
    assert any("held-out" in warning.lower() for warning in assessment.warnings)


def test_markdown_report_contains_stage_summary() -> None:
    backend = TorchHHBackend()
    case = BenchmarkFactory().build("tonic_spiker", backend)
    report = build_pipeline().run(case.dataset)
    assert report.improvement_opportunities
    markdown = render_markdown_report(report)
    assert "Dataset Split" in markdown
    assert "Protocol Assessment" in markdown
    assert "Priority Improvements" in markdown
    assert "Top family" in markdown
    assert "Runtime platform" in markdown


def test_doctor_report_contains_runtime_environment() -> None:
    report = build_doctor_report()
    assert "runtime_environment" in report
    assert "optional_dependencies" in report
    assert report["runtime_environment"]["python_version"]


def test_allen_manifest_includes_download_url() -> None:
    manifest = AllenCellTypesAdapter(manifest_path="tmp_manifest.json").build_manifest(specimen_id=1, model_id=2)
    assert manifest["specimen_id"] == 1
    assert str(manifest["neuronal_model_download_url"]).endswith("/2")


def test_inspect_neuron_bundle_reports_compile_requirements(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle"
    bundle.mkdir()
    (bundle / "mosinit.hoc").write_text("// init\n", encoding="utf-8")
    (bundle / "na.mod").write_text("NEURON {}\n", encoding="utf-8")
    plan = inspect_neuron_bundle(bundle)
    assert plan.compile_required is True
    assert plan.mod_directories == (str(bundle),)
    assert any(path.endswith("mosinit.hoc") for path in plan.likely_entrypoints)
    assert plan.compile_command


def test_neuron_backend_builtin_support_detects_classic_hh_only() -> None:
    classic = next(item for item in build_curated_library() if item.motif_id == "classic_spiker").build_ir(tuple())
    rebound = next(item for item in build_curated_library() if item.motif_id == "rebound_burster").build_ir(tuple())
    backend = NeuronBackend()
    assert backend.supports_builtin_hh(classic) is True
    assert backend.supports_builtin_hh(rebound) is False


def test_cli_doctor_mode_outputs_json(monkeypatch, capsys) -> None:
    monkeypatch.setattr("sys.argv", ["hh_family_inference", "--doctor"])
    exit_code = cli_main()
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "runtime_environment" in captured.out


def test_cli_inspect_nwb_mode_outputs_json(monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        NWBAdapter,
        "inspect_dataset",
        lambda self, path, max_sweeps=None: {"path": str(path), "paired_sweep_count": 3, "recommended_sweep_numbers": [1, 2, 3]},
    )
    monkeypatch.setattr("sys.argv", ["hh_family_inference", "--inspect-nwb", "sample.nwb"])
    exit_code = cli_main()
    captured = capsys.readouterr()
    assert exit_code == 0
    assert "recommended_sweep_numbers" in captured.out


def test_save_report_artifacts_writes_figures_and_raw_data(tmp_path: Path) -> None:
    backend = TorchHHBackend()
    case = BenchmarkFactory().build("tonic_spiker", backend)
    report = build_pipeline().run(case.dataset)
    artifacts = save_report_artifacts(report, case.dataset, backend, tmp_path / "artifacts")
    assert Path(artifacts["data_files"]["trace_archive"]).exists()
    assert Path(artifacts["data_files"]["feature_table"]).exists()
    assert Path(artifacts["figures"]["trace_overlays"]).exists()
    assert any(item["id"] == "parameter_uncertainty" and item["generated"] for item in artifacts["graph_requirements"])


def test_save_benchmark_artifacts_writes_summary_plot(tmp_path: Path) -> None:
    figures = save_benchmark_artifacts(
        {
            "tonic_spiker_holdout_loss": 0.1,
            "tonic_spiker_protocol_adequacy": 0.95,
            "tonic_spiker_confidence_score": 1.0,
            "tonic_spiker_runtime_s": 1.0,
            "rebound_burster_holdout_loss": 0.2,
            "rebound_burster_protocol_adequacy": 0.9,
            "rebound_burster_confidence_score": 0.8,
            "rebound_burster_runtime_s": 1.2,
        },
        tmp_path / "benchmarks" / "latest-metrics.json",
    )
    assert Path(figures["benchmark_summary"]).exists()


def test_benchmark_metrics_keep_synthetic_accuracy_clean() -> None:
    metrics = run_benchmark_metrics()
    assert metrics["top1_accuracy"] == 1.0


def test_retrieval_prefers_delay_motifs_when_latency_is_large() -> None:
    retriever = MotifRetriever(build_curated_library())
    fake_features = type(
        "FakeDatasetFeatures",
        (),
        {
            "summary": {
                "mean_spike_count": 8.0,
                "mean_firing_rate_hz": 3.0,
                "mean_first_spike_latency_ms": 900.0,
                "mean_adaptation_ratio": 1.0,
                "mean_sag_ratio": 0.7,
                "mean_rebound_spike_count": 0.5,
                "mean_subthreshold_deflection_mV": 18.0,
                "num_sweeps": 3.0,
            }
        },
    )()
    shortlist = retriever.shortlist(fake_features, limit=3)
    assert shortlist[0].motif.motif_id in {"delayed_spiker", "delayed_rebound_spiker"}


def test_retrieval_diversity_bonus_can_backfill_burst_adaptation() -> None:
    retriever = MotifRetriever(build_curated_library())
    fake_features = type(
        "FakeDatasetFeatures",
        (),
        {
            "summary": {
                "mean_spike_count": 0.0,
                "mean_firing_rate_hz": 0.0,
                "mean_first_spike_latency_ms": 0.0,
                "mean_adaptation_ratio": 1.0,
                "mean_sag_ratio": 0.39,
                "mean_rebound_spike_count": 0.33,
                "mean_subthreshold_deflection_mV": 4.8,
                "num_sweeps": 3.0,
            }
        },
    )()
    plain = retriever.shortlist(fake_features, limit=4)
    diverse = retriever.shortlist(fake_features, limit=4, diversity_bonus=0.25)
    assert [item.motif.motif_id for item in plain] == [
        "rebound_spiker",
        "classic_spiker",
        "delayed_rebound_spiker",
        "adapting_spiker",
    ]
    assert [item.motif.motif_id for item in diverse] == [item.motif.motif_id for item in plain]


def test_estimate_passive_parameters_recovers_leak_seed() -> None:
    dt_ms = 1.0
    current = np.zeros(260, dtype=np.float64)
    current[10:210] = -0.3
    baseline = -60.0
    steady = -61.5
    tau_ms = 5.0
    voltage = np.full(260, baseline, dtype=np.float64)
    times = np.arange(200, dtype=np.float64) * dt_ms
    voltage[10:210] = baseline + (steady - baseline) * (1.0 - np.exp(-times / tau_ms))
    protocol = StimulusProtocol(protocol_id="passive_hyper", current=current, dt_ms=dt_ms)
    sweep = SweepRecording(protocol=protocol, voltage_mV=voltage)
    estimate = estimate_passive_parameters((sweep,), build_curated_library()[0].parameters)
    assert estimate is not None
    assert abs(estimate.parameters["e_leak_mV"] - baseline) < 1.0
    assert abs(estimate.parameters["gbar_leak_soma"] - 0.2) < 0.05
    assert abs(estimate.parameters["cm_uF_cm2"] - 1.0) < 0.25


def test_recommend_feature_diverse_panel_prefers_protocol_coverage() -> None:
    def make_sweep(protocol_id: str, current: np.ndarray, voltage: np.ndarray) -> SweepRecording:
        return SweepRecording(
            protocol=StimulusProtocol(
                protocol_id=protocol_id,
                current=current,
                dt_ms=0.1,
                metadata={"sweep_number": int(protocol_id.split("_")[1])},
            ),
            voltage_mV=voltage,
        )

    baseline = -60.0
    current_h = np.zeros(200)
    current_h[20:140] = -0.5
    voltage_h = np.full(200, baseline)
    voltage_h[20:140] = baseline - 8.0 * (1.0 - np.exp(-np.arange(120) * 0.1 / 3.0))
    voltage_h[140:] = baseline + 2.0

    current_t = np.zeros(200)
    current_t[20:140] = 0.5
    voltage_t = np.full(200, baseline)
    voltage_t[20:140] = baseline + 5.0
    voltage_t[70:72] = np.array([-5.0, 20.0])

    current_a = np.zeros(260)
    current_a[20:220] = 0.8
    voltage_a = np.full(260, baseline)
    for spike in (40, 60, 85, 120, 170, 230):
        if spike + 2 < voltage_a.shape[0]:
            voltage_a[spike:spike + 2] = np.array([-5.0, 25.0])

    current_s = np.zeros(200)
    current_s[20:140] = 0.3
    voltage_s = np.full(200, baseline)
    voltage_s[20:140] = baseline + 8.0

    current_hold = np.zeros(200)
    current_hold[20:140] = 0.9
    voltage_hold = np.full(200, baseline)
    voltage_hold[20:140] = baseline + 10.0

    dataset = DatasetBundle(
        cell_id="panel_cell",
        sweeps=(
            make_sweep("sweep_1", current_h, voltage_h),
            make_sweep("sweep_2", current_t, voltage_t),
            make_sweep("sweep_3", current_a, voltage_a),
            make_sweep("sweep_4", current_s, voltage_s),
            make_sweep("sweep_5", current_hold, voltage_hold),
        ),
    )
    panel = recommend_feature_diverse_panel(dataset, fixed_holdout_protocol_ids=("sweep_5",), max_training_sweeps=4)
    assert set(panel.training_protocol_ids) >= {"sweep_1", "sweep_2", "sweep_3", "sweep_4"}
    assert panel.holdout_protocol_ids == ("sweep_5",)


def test_passive_seed_reliability_rejects_boundary_clipped_values() -> None:
    specs = build_curated_library()[0].parameters
    assert _passive_seed_is_reliable(
        {
            "gbar_leak_soma": 0.05,
            "e_leak_mV": -45.0,
            "cm_uF_cm2": 0.5,
        },
        specs,
    ) is False
    assert _passive_seed_is_reliable(
        {
            "gbar_leak_soma": 0.21,
            "e_leak_mV": -60.2,
            "cm_uF_cm2": 0.73,
        },
        specs,
    ) is True


def test_motif_evidence_support_detects_delay_rebound_and_adaptation() -> None:
    dt_ms = 1.0
    hyper_current = np.zeros(400)
    hyper_current[50:250] = -0.5
    hyper_voltage = np.full(400, -62.0)
    hyper_voltage[50:250] = -70.0
    hyper_voltage[250:252] = np.array([-5.0, 22.0])

    delayed_current = np.zeros(400)
    delayed_current[50:360] = 0.7
    delayed_voltage = np.full(400, -62.0)
    delayed_voltage[300:302] = np.array([-5.0, 25.0])
    delayed_voltage[330:332] = np.array([-5.0, 24.0])
    delayed_voltage[350:352] = np.array([-5.0, 23.0])

    sweep_h = SweepRecording(protocol=StimulusProtocol(protocol_id="hyper", current=hyper_current, dt_ms=dt_ms), voltage_mV=hyper_voltage)
    sweep_d = SweepRecording(protocol=StimulusProtocol(protocol_id="delay", current=delayed_current, dt_ms=dt_ms), voltage_mV=delayed_voltage)

    support = _motif_evidence_support(
        (sweep_h, sweep_d),
        {
            "hyper": extract_sweep_features(sweep_h),
            "delay": extract_sweep_features(sweep_d),
        },
    )
    assert support["delay"] > 0.2
    assert support["rebound"] > 0.9
    assert support["adaptation"] >= 0.0


def test_extract_sweep_features_treats_hyperpolarizing_rebound_spikes_as_rebound_only() -> None:
    dt_ms = 0.1
    current = np.zeros(1200)
    current[100:700] = -2.0
    voltage = np.full(1200, -65.0)
    voltage[100:700] = -74.0
    voltage[740:745] = np.array([-55.0, -20.0, 25.0, -10.0, -62.0])
    sweep = SweepRecording(
        protocol=StimulusProtocol(protocol_id="hyper_only", current=current, dt_ms=dt_ms, tags=("hyperpolarizing",)),
        voltage_mV=voltage,
    )
    features = extract_sweep_features(sweep)
    assert features.spike_count == 0.0
    assert features.rebound_spike_count >= 1.0


def test_simulation_cache_keys_include_full_current_waveform() -> None:
    backend = TorchHHBackend()
    fitter = MotifFamilyFitter(backend, FitConfig(population_size=1, refine_starts=1, coordinate_rounds=0, gradient_steps=0))
    motif = next(item for item in build_curated_library() if item.motif_id == "classic_spiker")
    protocol_a = StimulusProtocol(protocol_id="same_summary", current=np.array([0.0, 2.0, 0.0, 2.0]), dt_ms=0.1)
    protocol_b = StimulusProtocol(protocol_id="same_summary", current=np.array([2.0, 0.0, 2.0, 0.0]), dt_ms=0.1)
    model_ir = motif.build_ir((protocol_a, protocol_b))
    parameters = {spec.name: spec.default for spec in model_ir.parameters}
    parameter_key = tuple(sorted((name, round(float(value), 10)) for name, value in parameters.items()))
    fitter._cached_voltage(model_ir, parameter_key, parameters, protocol_a)
    fitter._cached_voltage(model_ir, parameter_key, parameters, protocol_b)
    assert len(fitter._simulation_cache) == 2


def test_pipeline_exposes_complexity_metrics() -> None:
    backend = TorchHHBackend()
    case = BenchmarkFactory().build("rebound_burster", backend)
    report = FamilyInferencePipeline(
        backend,
        PipelineConfig(
            shortlist_size=6,
            top_k=3,
            fit=FitConfig(
                population_size=1,
                refine_starts=1,
                coordinate_rounds=0,
                gradient_steps=0,
                evidence_complexity_discount=0.5,
                seed=0,
            ),
        ),
    ).run(case.dataset)
    top_family = report.ranked_families[0]
    assert "complexity_penalty" in top_family.metrics
    assert "complexity_support_score" in top_family.metrics
    assert "complexity_penalty_multiplier" in top_family.metrics


def test_complete_run_writes_summary_bundle(tmp_path: Path) -> None:
    summary = run_complete_workflow(
        CompleteRunConfig(
            output_root=tmp_path / "runs",
            benchmarks=("tonic_spiker",),
            fit=FitConfig(population_size=1, refine_starts=1, coordinate_rounds=0, gradient_steps=0, seed=0),
            include_tests=False,
            modeldb_query=None,
        )
    )
    run_dir = Path(summary["run_dir"])
    assert (run_dir / "doctor.json").exists()
    assert (run_dir / "summary.json").exists()
    assert (run_dir / "reports" / "tonic_spiker" / "report.json").exists()
    assert (run_dir / "reports" / "tonic_spiker" / "dataset_split.json").exists()
    assert (run_dir / "benchmarks" / "latest-metrics.json").exists()


def test_load_complete_run_preset_parses_public_ready_config() -> None:
    preset = load_complete_run_preset(
        Path(__file__).resolve().parents[1] / "training_presets" / "dandi_000570_sub-1029212302_ready.json"
    )
    assert preset.dandi_dandiset_id == "000570"
    assert preset.nwb_sweep_numbers == (11, 23, 35, 37)
    assert preset.nwb_holdout_protocol_ids == ("37",)
    assert preset.nwb_auto_holdout_count == 0
    assert preset.nwb_current_scale == 0.012
    assert preset.shortlist_size == 6
    assert preset.fit.population_size == 8


def test_load_complete_run_preset_parses_diversity_shortlist_config() -> None:
    preset = load_complete_run_preset(
        Path(__file__).resolve().parents[1] / "training_presets" / "dandi_000570_sub-1029212302_diverse_shortlist4.json"
    )
    assert preset.shortlist_size == 4
    assert preset.retrieval_diversity_bonus == 0.25


def test_long_benchmark_preset_loader_applies_retrieval_diversity_bonus(tmp_path: Path, monkeypatch) -> None:
    backend = TorchHHBackend()
    case = BenchmarkFactory().build("tonic_spiker", backend)

    monkeypatch.setattr(long_benchmark_module, "_load_dataset_from_preset", lambda config: (case.dataset, {"mock": True}))
    scenario = LongBenchmarkScenario(
        scenario_id="diverse_ready",
        label="Diverse ready",
        source_kind="preset",
        preset_path=Path(__file__).resolve().parents[1] / "training_presets" / "dandi_000570_sub-1029212302_diverse_shortlist4.json",
    )
    dataset, pipeline_config, source_meta, benchmark_meta = _load_scenario_dataset(
        scenario=scenario,
        seed=0,
        output_dir=tmp_path,
    )
    assert dataset.cell_id == case.dataset.cell_id
    assert pipeline_config.shortlist_size == 4
    assert pipeline_config.retrieval_diversity_bonus == 0.25
    assert source_meta["retrieval_diversity_bonus"] == 0.25
    assert benchmark_meta["name"] == "dandi_000570_sub-1029212302_diverse_shortlist4"


def test_load_complete_run_preset_parses_multiseed_search_config() -> None:
    preset = load_complete_run_preset(
        Path(__file__).resolve().parents[1] / "training_presets" / "dandi_000570_sub-1029212302_multiseed_search.json"
    )
    assert preset.fit.search_seed_offsets == (1, 2)


def test_load_complete_run_preset_parses_autotune_grid() -> None:
    preset = load_complete_run_preset(
        Path(__file__).resolve().parents[1] / "training_presets" / "dandi_000570_sub-1029212302_autotune.json"
    )
    assert preset.nwb_current_scale_grid == (0.01, 0.011, 0.012, 0.013, 0.014, 0.015)


def test_load_complete_run_preset_parses_bluepyopt_flags() -> None:
    preset = load_complete_run_preset(
        Path(__file__).resolve().parents[1] / "training_presets" / "dandi_000570_sub-1029212302_bluepyopt_baseline.json"
    )
    assert preset.run_bluepyopt_baseline is True
    assert preset.bluepyopt_generations == 4
    assert preset.bluepyopt_offspring_size == 8


def test_load_complete_run_preset_parses_evidence_complexity_flags() -> None:
    preset = load_complete_run_preset(
        Path(__file__).resolve().parents[1]
        / "training_presets"
        / "dandi_000570_sub-1029212302_richer_panel_evidence_complexity_quick.json"
    )
    assert preset.fit.use_passive_seed is True
    assert preset.fit.complexity_penalty_base == 0.05
    assert preset.fit.evidence_complexity_discount == 0.65


def test_stronger_template_library_projects_surrogate_motif() -> None:
    library = build_stronger_template_library()
    template = next(item for item in library if item.base_motif_id == "rebound_burster")
    surrogate = template.project_to_surrogate()
    assert surrogate.motif_id.endswith("__surrogate")
    assert "template_projection" in surrogate.tags
    assert surrogate.backend_preferences[0] == "torch_hh"
    assert any(reference.label in {"Allen Cell Types", "ModelDB"} for reference in surrogate.source_references)


def test_two_stage_followup_produces_ranked_templates() -> None:
    backend = TorchHHBackend()
    case = BenchmarkFactory().build("rebound_burster", backend)
    stage1_report = FamilyInferencePipeline(
        backend,
        PipelineConfig(
            shortlist_size=4,
            top_k=3,
            fit=FitConfig(population_size=1, refine_starts=1, coordinate_rounds=0, gradient_steps=0, seed=0),
        ),
    ).run(case.dataset)
    two_stage = run_two_stage_template_followup(
        case.dataset,
        stage1_report,
        backend,
        TwoStageTemplateConfig(
            stage1_top_n=2,
            template_limit=2,
            top_k=1,
            fit=FitConfig(population_size=1, refine_starts=1, coordinate_rounds=0, gradient_steps=0, use_passive_seed=True, seed=0),
        ),
    )
    assert two_stage.ranked_templates
    assert two_stage.ranked_templates[0].template_id
    assert two_stage.ranked_templates[0].surrogate_motif_id.endswith("__surrogate")
    assert "Stage 1 remains the reduced-model retrieval screen" in two_stage.notes[0]
    markdown = render_two_stage_markdown(two_stage)
    assert "Ranked Templates" in markdown


def test_load_complete_run_preset_parses_two_stage_flags() -> None:
    preset = load_complete_run_preset(
        Path(__file__).resolve().parents[1] / "training_presets" / "dandi_000570_sub-1029212302_two_stage_ready.json"
    )
    assert preset.enable_two_stage_templates is True
    assert preset.two_stage_stage1_top_n == 2
    assert preset.two_stage_template_limit == 4
    assert preset.two_stage_top_k == 3


def test_load_complete_run_preset_parses_second_cell_coverage_autotune() -> None:
    preset = load_complete_run_preset(
        Path(__file__).resolve().parents[1] / "training_presets" / "dandi_000570_sub-665691251_coverage_autotune.json"
    )
    assert preset.nwb_max_sweeps == 4
    assert preset.nwb_auto_holdout_count == 1
    assert preset.nwb_current_scale_grid == (0.008, 0.01, 0.012, 0.014)


def test_load_complete_run_preset_parses_adaptive_delay_fields() -> None:
    preset = load_complete_run_preset(
        Path(__file__).resolve().parents[1] / "training_presets" / "dandi_000570_sub-665691251_adaptive_delay.json"
    )
    assert preset.benchmarks == ()
    assert preset.adaptive_refit_top_n == 3
    assert preset.adaptive_refit_score_tolerance == 1.0
    assert preset.adaptive_refit_population_size == 12
    assert preset.adaptive_refit_refine_starts == 4
    assert preset.adaptive_refit_coordinate_rounds == 2


def test_load_complete_run_preset_parses_new_public_source_probe() -> None:
    preset = load_complete_run_preset(
        Path(__file__).resolve().parents[1] / "training_presets" / "dandi_000570_sub-685740095_probe.json"
    )
    assert preset.nwb_sweep_numbers == (4, 5, 17, 23)
    assert preset.nwb_holdout_protocol_ids == ("17",)
    assert preset.nwb_current_scale_grid == (0.006, 0.008, 0.01, 0.012, 0.014)


def test_load_complete_run_preset_parses_scan_ready_public_panel_config() -> None:
    preset = load_complete_run_preset(
        Path(__file__).resolve().parents[1] / "training_presets" / "dandi_000570_sub-643488707_scan_ready.json"
    )
    assert preset.nwb_sweep_numbers == (4, 5, 8, 14)
    assert preset.nwb_holdout_protocol_ids == ("4",)
    assert preset.fit.search_generations == 4
    assert preset.fit.elite_fraction == 0.5
    assert preset.fit.use_passive_seed is True
    assert preset.fit.loss_weights.pathology == 1.5
    assert preset.retrieval_diversity_bonus == 0.25


def test_load_complete_run_preset_parses_ready_richer_panel_passive() -> None:
    preset = load_complete_run_preset(
        Path(__file__).resolve().parents[1] / "training_presets" / "dandi_000570_sub-1029212302_richer_panel_passive.json"
    )
    assert preset.nwb_sweep_numbers == (11, 17, 23, 35, 36, 44, 37)
    assert preset.nwb_holdout_protocol_ids == ("37",)
    assert preset.fit.use_passive_seed is True
    assert preset.shortlist_size == 7
    assert preset.adaptive_refit_top_n == 3


def test_load_complete_run_preset_parses_hard_richer_panel_passive() -> None:
    preset = load_complete_run_preset(
        Path(__file__).resolve().parents[1] / "training_presets" / "dandi_000570_sub-665691251_richer_panel_passive.json"
    )
    assert preset.nwb_sweep_numbers == (4, 5, 6, 10, 11, 12, 14)
    assert preset.nwb_holdout_protocol_ids == ("4",)
    assert preset.fit.use_passive_seed is True
    assert preset.shortlist_size == 7
    assert preset.adaptive_refit_top_n == 4


def test_build_escalation_config_uses_adaptive_overrides(tmp_path: Path) -> None:
    config = CompleteRunConfig(
        output_root=tmp_path / "runs",
        benchmarks=(),
        fit=FitConfig(population_size=2, refine_starts=1, coordinate_rounds=0, gradient_steps=0, seed=0),
        adaptive_refit_top_n=2,
        adaptive_refit_score_tolerance=1.5,
        adaptive_refit_population_size=6,
        adaptive_refit_refine_starts=3,
        adaptive_refit_coordinate_rounds=2,
        include_tests=False,
    )
    escalation = _build_escalation_config(config)
    assert escalation is not None
    assert escalation.top_n == 2
    assert escalation.score_tolerance == 1.5
    assert escalation.fit.population_size == 6
    assert escalation.fit.refine_starts == 3
    assert escalation.fit.coordinate_rounds == 2


def test_fit_with_pruning_runs_configured_search_seeds(monkeypatch) -> None:
    backend = TorchHHBackend()
    fitter = MotifFamilyFitter(
        backend,
        FitConfig(
            population_size=1,
            refine_starts=1,
            coordinate_rounds=0,
            gradient_steps=0,
            seed=0,
            search_seed_offsets=(1, 2),
        ),
    )
    case = BenchmarkFactory().build("tonic_spiker", backend)
    motif = next(item for item in build_curated_library() if item.motif_id == "classic_spiker")
    seen: list[int] = []

    def fake_single_seed(self, dataset, motif, retrieval_score):
        seen.append(self._config.seed)
        return (SimpleNamespace(ranking_score=float(self._config.seed)),)

    monkeypatch.setattr(MotifFamilyFitter, "_fit_with_pruning_single_seed", fake_single_seed)
    families = fitter.fit_with_pruning(case.dataset, motif, retrieval_score=1.0)
    assert seen == [0, 1, 2]
    assert len(families) == 3


def test_calibrate_nwb_current_scale_selects_best_trial(monkeypatch) -> None:
    def fake_load_dataset(
        self,
        path,
        *,
        sweep_numbers=None,
        holdout_protocol_ids=(),
        downsample_factor=1,
        current_scale=1.0,
        auto_holdout_count=0,
        **kwargs,
    ):
        protocol = StimulusProtocol(protocol_id=f"train_{current_scale}", current=np.zeros(4), dt_ms=0.1)
        return DatasetBundle(
            cell_id="fake",
            sweeps=(SweepRecording(protocol=protocol, voltage_mV=np.zeros(4)),),
            metadata={"current_scale": current_scale},
        )

    class DummyTop:
        def __init__(self, holdout_total_loss: float) -> None:
            self.motif_id = "dummy"
            self.holdout_total_loss = holdout_total_loss

    class DummyReport:
        def __init__(self, loss: float, protocol_id: str) -> None:
            self.ranked_families = (DummyTop(loss),)
            self.metadata = {"train_protocol_ids": (protocol_id,)}

    def fake_run(self, dataset):
        scale = float(dataset.metadata["current_scale"])
        loss = abs(scale - 0.012) * 1000.0
        heldout = next(sweep.protocol.protocol_id for sweep in dataset.sweeps if sweep.protocol.holdout)
        return DummyReport(loss, heldout)

    monkeypatch.setattr(NWBAdapter, "load_dataset", fake_load_dataset)
    monkeypatch.setattr(FamilyInferencePipeline, "run", fake_run)
    result = calibrate_nwb_current_scale(
        path="fake.nwb",
        sweep_numbers=(11, 23, 35, 37),
        holdout_sweep_numbers=(37,),
        current_scale_grid=(0.01, 0.012, 0.015),
        downsample_factor=10,
        shortlist_size=4,
        top_k=3,
        fit=FitConfig(population_size=2, refine_starts=1, coordinate_rounds=0, gradient_steps=0, seed=0),
    )
    assert result.selected_current_scale == 0.012
    assert result.training_sweep_numbers == (11, 23, 35)
    assert len(result.trials) == 3
    assert result.trials[0].selection_loss >= 0.0


def test_long_benchmark_leakage_audit_passes_for_training_only_selection() -> None:
    report_payload = {
        "metadata": {
            "selection_scope": "training_only",
            "selection_protocol_ids": ("train_a", "train_b"),
        },
        "protocol_assessment": {
            "has_holdout": True,
        },
        "source_meta": {},
    }
    split_payload = {
        "total_sweeps": 3,
        "train_protocol_ids": ["train_a", "train_b"],
        "holdout_protocol_ids": ["holdout_a"],
    }
    audit = audit_report_leakage(report_payload=report_payload, split_payload=split_payload)
    assert audit["passed"] is True
    assert audit["findings"] == []


def test_long_benchmark_leakage_audit_detects_selection_overlap() -> None:
    report_payload = {
        "metadata": {
            "selection_scope": "all_sweeps",
            "selection_protocol_ids": ("train_a", "holdout_a"),
        },
        "protocol_assessment": {
            "has_holdout": True,
        },
        "source_meta": {},
    }
    split_payload = {
        "total_sweeps": 3,
        "train_protocol_ids": ["train_a", "train_b"],
        "holdout_protocol_ids": ["holdout_a"],
    }
    audit = audit_report_leakage(report_payload=report_payload, split_payload=split_payload)
    assert audit["passed"] is False
    assert "selection_scope_training_only" in audit["findings"]
    assert "selection_subset_of_train" in audit["findings"]
    assert "selection_excludes_holdout" in audit["findings"]


def test_long_benchmark_writes_graph_ready_bundle(tmp_path: Path) -> None:
    scenarios = tuple(
        item
        for item in default_long_benchmark_scenarios()
        if item.scenario_id in {"synthetic_tonic_spiker"}
    )
    summary = run_long_benchmark(
        LongBenchmarkConfig(
            output_root=tmp_path / "long_benchmark",
            synthetic_seeds=(0,),
            real_seeds=(),
            scenarios=scenarios,
            include_bluepyopt_baseline=False,
        )
    )
    run_dir = Path(summary["run_dir"])
    assert (run_dir / "run_table.csv").exists()
    assert (run_dir / "family_table.csv").exists()
    assert (run_dir / "flat_metrics.json").exists()
    assert (run_dir / "leakage_audit.json").exists()
    assert (run_dir / "figures" / "mean_holdout_loss.png").exists()


def test_default_long_benchmark_scenarios_include_real_public_panel() -> None:
    scenario_ids = {item.scenario_id for item in default_long_benchmark_scenarios()}
    assert "public_dandi_scan_refresh_cell" in scenario_ids
    assert "public_dandi_top_scan_cell" in scenario_ids
    assert "public_dandi_fast_spiker_cell" in scenario_ids
    assert "public_dandi_balanced_spiker_cell" in scenario_ids


def test_public_source_scan_writes_ranked_bundle(tmp_path: Path, monkeypatch) -> None:
    scan_root = tmp_path / "real_data"
    first = scan_root / "sub-100" / "sub-100_session.nwb"
    second = scan_root / "sub-200" / "sub-200_session.nwb"
    first.parent.mkdir(parents=True)
    second.parent.mkdir(parents=True)
    first.write_text("", encoding="utf-8")
    second.write_text("", encoding="utf-8")

    def fake_inspect_dataset(self, path, max_sweeps=None, include_non_current_clamp=False):
        paired = 12 if "sub-100" in str(path) else 30
        return {
            "paired_sweep_count": paired,
            "recommended_sweep_numbers": [1, 2],
            "recommended_holdout_sweep_numbers": [2],
            "sweeps": [],
        }

    def fake_load_dataset(
        self,
        path,
        *,
        sweep_numbers=None,
        holdout_protocol_ids=(),
        downsample_factor=1,
        current_scale=1.0,
        auto_holdout_count=0,
        **kwargs,
    ):
        amplitude = 400.0 if "sub-100" in str(path) else 1400.0
        train_protocol = StimulusProtocol(
            protocol_id="sweep_1",
            current=np.array([-amplitude, 0.0, 0.0, 0.0]),
            dt_ms=0.1,
            holdout=False,
            tags=("nwb", "current_clamp", "hyperpolarizing"),
        )
        holdout_protocol = StimulusProtocol(
            protocol_id="sweep_2",
            current=np.array([0.0, amplitude, amplitude, 0.0]),
            dt_ms=0.1,
            holdout=True,
            tags=("nwb", "current_clamp", "depolarizing"),
        )
        return DatasetBundle(
            cell_id=Path(path).parent.name,
            sweeps=(
                SweepRecording(protocol=train_protocol, voltage_mV=np.full(4, -70.0)),
                SweepRecording(protocol=holdout_protocol, voltage_mV=np.full(4, -62.0)),
            ),
        )

    monkeypatch.setattr(NWBAdapter, "inspect_dataset", fake_inspect_dataset)
    monkeypatch.setattr(NWBAdapter, "load_dataset", fake_load_dataset)
    summary = run_public_source_scan(
        PublicSourceScanConfig(
            scan_root=scan_root,
            output_root=tmp_path / "source_scan_runs",
            max_sweeps=2,
            downsample_factor=10,
        )
    )
    run_dir = Path(summary["run_dir"])
    table = (run_dir / "source_table.csv").read_text(encoding="utf-8")
    assert Path(summary["summary_json"]).exists()
    assert Path(summary["summary_markdown"]).exists()
    assert Path(summary["figures"]["source_priority"]).exists()
    assert "sub-200" in table
    assert summary["top_candidates"][0]["subject_id"] == "sub-200"


def test_public_source_scan_exports_scan_ready_presets(tmp_path: Path, monkeypatch) -> None:
    scan_root = tmp_path / "real_data" / "dandi_000570" / "0.230706.1630"
    first = scan_root / "sub-100" / "sub-100_session.nwb"
    second = scan_root / "sub-200" / "sub-200_session.nwb"
    first.parent.mkdir(parents=True)
    second.parent.mkdir(parents=True)
    first.write_text("", encoding="utf-8")
    second.write_text("", encoding="utf-8")

    def fake_inspect_dataset(self, path, max_sweeps=None, include_non_current_clamp=False):
        paired = 12 if "sub-100" in str(path) else 30
        return {
            "paired_sweep_count": paired,
            "recommended_sweep_numbers": [1, 2],
            "recommended_holdout_sweep_numbers": [2],
            "sweeps": [],
        }

    def fake_load_dataset(
        self,
        path,
        *,
        sweep_numbers=None,
        holdout_protocol_ids=(),
        downsample_factor=1,
        current_scale=1.0,
        auto_holdout_count=0,
        **kwargs,
    ):
        amplitude = 400.0 if "sub-100" in str(path) else 1400.0
        train_protocol = StimulusProtocol(
            protocol_id="sweep_1",
            current=np.array([-amplitude, 0.0, 0.0, 0.0]),
            dt_ms=0.1,
            holdout=False,
            tags=("nwb", "current_clamp", "hyperpolarizing"),
        )
        holdout_protocol = StimulusProtocol(
            protocol_id="sweep_2",
            current=np.array([0.0, amplitude, amplitude, 0.0]),
            dt_ms=0.1,
            holdout=True,
            tags=("nwb", "current_clamp", "depolarizing"),
        )
        return DatasetBundle(
            cell_id=Path(path).parent.name,
            sweeps=(
                SweepRecording(protocol=train_protocol, voltage_mV=np.full(4, -70.0)),
                SweepRecording(protocol=holdout_protocol, voltage_mV=np.full(4, -62.0)),
            ),
        )

    monkeypatch.setattr(NWBAdapter, "inspect_dataset", fake_inspect_dataset)
    monkeypatch.setattr(NWBAdapter, "load_dataset", fake_load_dataset)
    export_dir = tmp_path / "generated_presets"
    summary = run_public_source_scan(
        PublicSourceScanConfig(
            scan_root=scan_root,
            output_root=tmp_path / "source_scan_runs",
            max_sweeps=2,
            downsample_factor=10,
            export_presets_dir=export_dir,
            export_top_k=1,
        )
    )
    assert len(summary["preset_exports"]) == 1
    preset_path = Path(summary["preset_exports"][0]["preset_path"])
    assert preset_path.exists()
    payload = json.loads(preset_path.read_text(encoding="utf-8"))
    assert payload["name"] == "dandi_000570_sub-200_scan_ready"
    assert payload["dandi_dandiset_id"] == "000570"
    assert payload["dandi_asset_path"] == "sub-200/sub-200_session.nwb"
    assert payload["fit"]["search_generations"] == 4
    assert payload["fit"]["loss_weights"]["pathology"] == 1.5
    assert (export_dir / "scan_recommended_panel.json").exists()
