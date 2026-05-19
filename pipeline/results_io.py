"""
Utilities for saving and loading simulation results.

The goal is to keep expensive simulation runs separate from plotting. A
simulation should produce a result dictionary, then this module stores that
dictionary together with timing data, config parameters, and basic runtime
metadata in a JSON artifact.
"""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from pathlib import Path
import json
import platform

import numpy as np


DEFAULT_RESULTS_ROOT = Path(__file__).resolve().parents[1] / "results"


def save_simulation_result(
    experiment_name,
    result,
    config=None,
    results_root=DEFAULT_RESULTS_ROOT,
    run_name=None,
    extra_metadata=None,
):
    """
    Save one simulation result as a timestamped JSON artifact.

    Args:
        experiment_name: stable experiment label, e.g. "sk_transition_matrix"
        result: result dictionary returned by a simulation function
        config: optional SimulationConfig used for the run
        results_root: directory where all result artifacts are stored
        run_name: optional explicit run directory name
        extra_metadata: optional dictionary with user-defined metadata

    Returns:
        Path to the written JSON file.
    """
    results_root = Path(results_root)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_directory = results_root / experiment_name / (run_name or timestamp)
    run_directory.mkdir(parents=True, exist_ok=True)

    payload = {
        "metadata": {
            "experiment_name": experiment_name,
            "created_at_utc": timestamp,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            **(extra_metadata or {}),
        },
        "config": _to_jsonable_config(config),
        "timing": _extract_timing(result),
        "result": _to_jsonable(result),
    }

    output_path = run_directory / "result.json"
    output_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    return output_path


def load_simulation_result(path):
    """
    Load a result JSON artifact written by save_simulation_result().

    Args:
        path: path to result.json

    Returns:
        Dictionary with metadata, config, timing, and result sections.
    """
    path = Path(path)
    return json.loads(path.read_text(encoding="utf-8"))


def print_compilation_time_from_result(result_or_path, title=None):
    """
    Print the timing block stored in a simulation result artifact.

    The current project stores backend circuit duration estimates, not Python
    wall-clock transpilation time. This function reports those saved timing
    estimates from either a loaded artifact dictionary or a result.json path.
    """
    artifact = _load_artifact_if_path(result_or_path)
    timing = _timing_from_artifact_or_result(artifact)

    if not timing:
        print(f"{title or 'Timing'}: no saved timing data")
        return

    print(format_compilation_time_from_result(artifact, title=title))


def format_compilation_time_from_result(result_or_path, title=None):
    """
    Format the saved timing block from a simulation result artifact.

    Args:
        result_or_path: loaded artifact/result dictionary or path to result.json
        title: optional label printed before the timing block

    Returns:
        Multi-line string with timing estimates.
    """
    artifact = _load_artifact_if_path(result_or_path)
    timing = _timing_from_artifact_or_result(artifact)
    label = title or _artifact_title(artifact)

    if not timing:
        return f"{label}: no saved timing data"

    lines = [f"\n[{label} timing]"]
    _append_timing_lines(lines, timing, label)
    return "\n".join(lines)


def _extract_timing(result):
    if not isinstance(result, dict):
        return None

    timing_keys = (
        "timing",
        "timing_per_point",
        "timing_per_circuit",
        "timing_summary",
    )
    return {
        key: _to_jsonable(result[key])
        for key in timing_keys
        if key in result
    }


def _load_artifact_if_path(result_or_path):
    if isinstance(result_or_path, (str, Path)):
        return load_simulation_result(result_or_path)
    return result_or_path


def _timing_from_artifact_or_result(value):
    if not isinstance(value, dict):
        return None

    if "timing" in value and any(key in value for key in ("metadata", "config", "result")):
        return value["timing"]

    return _extract_timing(value)


def _artifact_title(artifact):
    if isinstance(artifact, dict):
        metadata = artifact.get("metadata")
        if isinstance(metadata, dict) and metadata.get("experiment_name"):
            return metadata["experiment_name"]
    return "Simulation"


def _append_timing_lines(lines, value, label):
    if isinstance(value, dict) and "single_shot_seconds" in value:
        lines.append(_format_single_timing(label, value))
        return

    if isinstance(value, list):
        _append_timing_list_summary(lines, value, label)
        return

    if isinstance(value, dict):
        for key, item in value.items():
            _append_timing_lines(lines, item, str(key))


def _append_timing_list_summary(lines, values, label):
    timings = [
        item
        for item in values
        if isinstance(item, dict) and "single_shot_seconds" in item
    ]
    if not timings:
        return

    count = len(timings)
    total_seconds = sum(float(item.get("total_seconds", 0.0)) for item in timings)
    average_single_us = (
        sum(float(item.get("single_shot_microseconds", 0.0)) for item in timings) / count
    )
    shots = sum(int(item.get("shots", 0)) for item in timings)

    lines.append(
        f"{label}: {count} circuits, "
        f"{average_single_us:.3f} us average per shot, "
        f"{total_seconds * 1e3:.3f} ms total for {shots} shots"
    )


def _format_single_timing(label, timing):
    method = timing.get("method", "unknown")
    if method == "unavailable":
        reason = timing.get("reason", "unknown")
        return f"{label}: unavailable ({reason})"

    single_us = float(timing.get("single_shot_microseconds", 0.0))
    total_ms = float(timing.get("total_seconds", 0.0)) * 1e3
    shots = int(timing.get("shots", 0))
    return (
        f"{label}: {single_us:.3f} us per shot, "
        f"{total_ms:.3f} ms for {shots} shots ({method})"
    )


def _to_jsonable_config(config):
    if config is None:
        return None
    if is_dataclass(config):
        return _to_jsonable(asdict(config))
    return _to_jsonable(config)


def _to_jsonable(value):
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]

    if isinstance(value, np.ndarray):
        if np.iscomplexobj(value):
            return {
                "__type__": "complex_ndarray",
                "real": value.real.tolist(),
                "imag": value.imag.tolist(),
            }
        return value.tolist()

    if isinstance(value, np.generic):
        return _to_jsonable(value.item())

    if isinstance(value, complex):
        return {
            "__type__": "complex",
            "real": value.real,
            "imag": value.imag,
        }

    if isinstance(value, Path):
        return str(value)

    if hasattr(value, "name") and value.__class__.__module__.startswith("qiskit"):
        return {
            "__type__": value.__class__.__name__,
            "name": value.name,
        }

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    return repr(value)
