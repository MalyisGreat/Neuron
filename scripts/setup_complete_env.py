from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class InstallGroup:
    name: str
    packages: tuple[str, ...]
    required: bool = False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Provision a Python 3.12 complete-run environment for hh_family_inference.")
    parser.add_argument("--python-tag", default="3.12", help="Python launcher tag to use on Windows, for example 3.12.")
    parser.add_argument("--python-exe", type=Path, default=None, help="Override the Python executable used to create the environment.")
    parser.add_argument("--env-dir", type=Path, default=PROJECT_ROOT / ".venv312-complete")
    parser.add_argument("--recreate", action="store_true")
    parser.add_argument("--attempt-everything", action="store_true", help="Attempt posterior, AllenSDK, NEURON, and Jax-related extras in one pass.")
    parser.add_argument("--include-posterior", action="store_true", help="Attempt to install sbi and its posterior stack.")
    parser.add_argument("--attempt-allensdk", action="store_true", help="Attempt to install AllenSDK even if current platform support is weak.")
    parser.add_argument("--attempt-neuron", action="store_true", help="Attempt to install NEURON even if current platform support is weak.")
    parser.add_argument("--attempt-jax", action="store_true", help="Attempt to install jax, jaxlib, and jaxley.")
    parser.add_argument("--run-smoke-test", action="store_true", help="Run a small complete-workflow smoke test inside the provisioned environment.")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    include_posterior = args.include_posterior or args.attempt_everything
    attempt_allensdk = args.attempt_allensdk or args.attempt_everything
    attempt_neuron = args.attempt_neuron or args.attempt_everything
    attempt_jax = args.attempt_jax or args.attempt_everything
    report = provision_environment(
        python_tag=args.python_tag,
        python_exe=args.python_exe,
        env_dir=args.env_dir,
        recreate=args.recreate,
        include_posterior=include_posterior,
        attempt_allensdk=attempt_allensdk,
        attempt_neuron=attempt_neuron,
        attempt_jax=attempt_jax,
        run_smoke_test=args.run_smoke_test,
    )
    print(json.dumps(report, indent=2))
    return 0


def provision_environment(
    *,
    python_tag: str,
    python_exe: Path | None,
    env_dir: Path,
    recreate: bool,
    include_posterior: bool,
    attempt_allensdk: bool,
    attempt_neuron: bool,
    attempt_jax: bool,
    run_smoke_test: bool,
) -> dict[str, Any]:
    log_dir = PROJECT_ROOT / ".setup" / "complete_env"
    log_dir.mkdir(parents=True, exist_ok=True)
    if recreate and env_dir.exists():
        _remove_tree(env_dir)

    base_python = _resolve_python_executable(python_tag, python_exe)
    if not env_dir.exists():
        subprocess.run([str(base_python), "-m", "venv", str(env_dir)], check=True, cwd=PROJECT_ROOT)
    env_python = _venv_python(env_dir)

    commands = []
    commands.append(_run_logged([str(env_python), "-m", "pip", "install", "--upgrade", "pip", "setuptools", "wheel"], log_dir, "bootstrap"))
    editable_target = f"{PROJECT_ROOT}[dev]"
    commands.append(_run_logged([str(env_python), "-m", "pip", "install", "-e", editable_target], log_dir, "project"))

    groups = [
        InstallGroup("supported_optional", ("pynwb", "ipfx", "efel", "bluepyopt")),
    ]
    if include_posterior:
        groups.append(InstallGroup("posterior", ("sbi",)))
    if attempt_allensdk:
        groups.append(InstallGroup("allensdk", ("allensdk",)))
    if attempt_neuron:
        groups.append(InstallGroup("neuron", ("neuron",)))
    if attempt_jax:
        groups.append(InstallGroup("jax", ("jax", "jaxlib", "jaxley")))

    for group in groups:
        commands.append(_run_logged([str(env_python), "-m", "pip", "install", *group.packages], log_dir, group.name, required=group.required))

    smoke_test = None
    if run_smoke_test:
        smoke_dir = PROJECT_ROOT / "runs" / "setup_smoke"
        smoke_test = _run_logged(
            [
                str(env_python),
                str(PROJECT_ROOT / "run_complete_workflow.py"),
                "--skip-tests",
                "--benchmarks",
                "tonic_spiker",
                "--output-root",
                str(smoke_dir),
            ],
            log_dir,
            "smoke_test",
        )
        commands.append(smoke_test)

    report = {
        "project_root": str(PROJECT_ROOT),
        "base_python": str(base_python),
        "environment_python": str(env_python),
        "environment_dir": str(env_dir.resolve()),
        "commands": commands,
        "successful_groups": [item["name"] for item in commands if item["exit_code"] == 0],
        "failed_groups": [item["name"] for item in commands if item["exit_code"] != 0],
        "notes": _build_notes(commands),
    }
    report_path = log_dir / "setup_report.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown_path = log_dir / "setup_report.md"
    markdown_path.write_text(_render_markdown(report), encoding="utf-8")
    report["report_path"] = str(report_path.resolve())
    report["markdown_path"] = str(markdown_path.resolve())
    return report


def _resolve_python_executable(python_tag: str, python_exe: Path | None) -> Path:
    if python_exe is not None:
        return python_exe.resolve()
    if sys.platform.startswith("win"):
        result = subprocess.run(
            ["py", f"-{python_tag}", "-c", "import sys; print(sys.executable)"],
            check=True,
            text=True,
            capture_output=True,
            cwd=PROJECT_ROOT,
        )
        return Path(result.stdout.strip())
    return Path(sys.executable).resolve()


def _venv_python(env_dir: Path) -> Path:
    if sys.platform.startswith("win"):
        return env_dir / "Scripts" / "python.exe"
    return env_dir / "bin" / "python"


def _run_logged(command: list[str], log_dir: Path, name: str, *, required: bool = False) -> dict[str, Any]:
    safe_name = name.replace(" ", "_")
    result = subprocess.run(command, cwd=PROJECT_ROOT, text=True, capture_output=True)
    stdout_path = log_dir / f"{safe_name}.stdout.log"
    stderr_path = log_dir / f"{safe_name}.stderr.log"
    stdout_path.write_text(result.stdout, encoding="utf-8")
    stderr_path.write_text(result.stderr, encoding="utf-8")
    payload = {
        "name": name,
        "command": command,
        "exit_code": result.returncode,
        "required": required,
        "stdout_log": str(stdout_path.resolve()),
        "stderr_log": str(stderr_path.resolve()),
    }
    if required and result.returncode != 0:
        raise RuntimeError(f"Required setup step '{name}' failed.")
    return payload


def _build_notes(commands: list[dict[str, Any]]) -> list[str]:
    notes = []
    failed_names = {item["name"] for item in commands if item["exit_code"] != 0}
    if "allensdk" in failed_names:
        notes.append("AllenSDK could not be installed in this environment; the complete run still writes Allen manifests, but direct Allen fetch remains blocked.")
    if "neuron" in failed_names:
        notes.append("NEURON could not be installed in this environment; local NEURON bundle inspection remains available, but direct execution is blocked.")
    if "posterior" in failed_names:
        notes.append("The sbi posterior stack could not be installed in this environment; the workflow falls back to the empirical ensemble uncertainty stage.")
    if not failed_names:
        notes.append("All requested package groups installed successfully.")
    return notes


def _render_markdown(report: dict[str, Any]) -> str:
    lines = ["# Complete Environment Setup", ""]
    lines.append(f"- Base Python: `{report['base_python']}`")
    lines.append(f"- Environment Python: `{report['environment_python']}`")
    lines.append(f"- Environment directory: `{report['environment_dir']}`")
    lines.append("")
    lines.append("## Command Status")
    for item in report["commands"]:
        lines.append(f"- `{item['name']}` exit `{item['exit_code']}`")
    lines.append("")
    lines.append("## Notes")
    for note in report["notes"]:
        lines.append(f"- {note}")
    return "\n".join(lines) + "\n"


def _remove_tree(path: Path) -> None:
    shutil.rmtree(path)


if __name__ == "__main__":
    raise SystemExit(main())
