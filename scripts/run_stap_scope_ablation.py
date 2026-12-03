#!/usr/bin/env python3
from __future__ import annotations

"""Run the OrSa STAP local-vs-shared information-scope ablation."""

import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
from time import perf_counter
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from dna_compress.probability_trace import (  # noqa: E402
    ProbabilityTraceReader,
    convert_probability_trace_to_position_major,
    validate_trace_compatibility,
)

DEFAULT_INPUT = REPO_ROOT / "outputs/dnacorpus_context_length_probe_orsa_seed20260812_w8k131k_v1"
DEFAULT_OUTPUT = REPO_ROOT / "outputs/dnacorpus_stap_scope_ablation_orsa_seed20260812_v1"
SEGMENTS = ("segment_a", "segment_b", "segment_c")
WINDOWS = (8192, 131072)
GLMS = ("carbon", "evo2_optimized")
COMMON_BLOCK_BASES = 8192
EXPECTED_BASES = 2_097_152
EXPECTED_SCORED_BASES = 2_096_896


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--segments", nargs="+", choices=SEGMENTS, default=list(SEGMENTS))
    parser.add_argument("--window-bases", nargs="+", type=int, choices=WINDOWS, default=list(WINDOWS))
    parser.add_argument("--fusion-eta", type=float, default=0.05)
    parser.add_argument("--initial-lm-weight", type=float, default=0.5)
    parser.add_argument("--baseline-atol", type=float, default=2e-7)
    parser.add_argument("--shard-rows", type=int, default=1_000_000)
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--analysis-only", action="store_true")
    return parser.parse_args()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def trace_complete(path: Path, *, verify: bool = True) -> bool:
    manifest_path = path / "manifest.json"
    if not manifest_path.is_file():
        return False
    reader = ProbabilityTraceReader(path)
    for name in reader.manifest.shard_files:
        if not (path / name).is_file():
            return False
    if verify:
        rows = sum(int(shard["target_prob"].shape[0]) for shard in reader.iter_shards(verify_checksum=True))
        if rows != int(reader.manifest.row_count):
            raise ValueError(f"trace row-count mismatch: {path}: {rows} != {reader.manifest.row_count}")
    return True


def load_trace(path: Path) -> tuple[Any, np.ndarray, np.ndarray, np.ndarray]:
    reader = ProbabilityTraceReader(path)
    probs: list[np.ndarray] = []
    symbols: list[np.ndarray] = []
    positions: list[np.ndarray] = []
    for shard in reader.iter_shards(verify_checksum=True):
        probs.append(np.asarray(shard["target_prob"], dtype=np.float64))
        symbols.append(np.asarray(shard["target_symbol"], dtype=np.int16))
        if "emit_position" in shard:
            positions.append(np.asarray(shard["emit_position"], dtype=np.int64))
    probability = np.concatenate(probs).clip(min=1e-300)
    target_symbol = np.concatenate(symbols)
    emit_position = (
        np.concatenate(positions)
        if positions
        else np.arange(int(reader.manifest.row_count), dtype=np.int64)
    )
    if not np.isfinite(probability).all() or np.any(probability <= 0.0) or np.any(probability > 1.0):
        raise ValueError(f"invalid probabilities in {path}")
    return reader.manifest, probability, target_symbol, emit_position


def standalone_summary(path: Path) -> dict[str, Any]:
    manifest, probability, _, positions = load_trace(path)
    mask = (positions % COMMON_BLOCK_BASES) != 0
    bits = -np.log2(probability)
    return {
        "trace": str(path),
        "checksum_sha256": manifest.checksum_sha256,
        "row_count": int(probability.size),
        "native_bpb": float(bits.mean()),
        "common_mask_bases": int(mask.sum()),
        "common_mask_bpb": float(bits[mask].mean()),
    }


def fusion_summary(left_path: Path, right_path: Path, eta: float, initial: float) -> dict[str, Any]:
    left_manifest, left, left_symbol, positions = load_trace(left_path)
    right_manifest, right, right_symbol, right_positions = load_trace(right_path)
    diffs = validate_trace_compatibility(left_manifest, right_manifest)
    if diffs:
        raise ValueError(f"incompatible traces {left_path} vs {right_path}: {diffs}")
    if not np.array_equal(left_symbol, right_symbol) or not np.array_equal(positions, right_positions):
        raise ValueError("compatible manifests hide symbol/position divergence")
    if left_manifest.emission_order != "position_major_v1":
        raise ValueError("scope ablation scorer requires position-major traces")

    window_bases = int(left_manifest.window_bases)
    count = int(left.size)
    window_count = int(math.ceil(count / window_bases))
    weights = np.full((window_count,), float(initial), dtype=np.float64)
    fused_bits = np.empty((count,), dtype=np.float64)
    weight_sum = 0.0
    weight_observations = 0
    power = 1.0 - float(eta)

    for depth in range(window_bases):
        position = np.arange(depth, count, window_bases, dtype=np.int64)
        if position.size == 0:
            continue
        window_id = position // window_bases
        lm_weight = weights[window_id]
        stat_weight = 1.0 - lm_weight
        fused = np.maximum(lm_weight * left[position] + stat_weight * right[position], 1e-300)
        fused_bits[position] = -np.log2(fused)
        weight_sum += float(lm_weight.sum())
        weight_observations += int(lm_weight.size)
        lm_new = np.power(lm_weight, power) * left[position]
        stat_new = np.power(stat_weight, power) * right[position]
        weights[window_id] = lm_new / np.maximum(lm_new + stat_new, 1e-300)

    mask = (positions % COMMON_BLOCK_BASES) != 0
    return {
        "fusion_policy": "online_hedge_linear_target_probability_trace",
        "fusion_eta": float(eta),
        "fusion_initial_lm_weight": float(initial),
        "left_trace": str(left_path),
        "right_trace": str(right_path),
        "left_checksum_sha256": left_manifest.checksum_sha256,
        "right_checksum_sha256": right_manifest.checksum_sha256,
        "common_mask_definition": f"emit_position % {COMMON_BLOCK_BASES} != 0",
        "masked_positions_update_hedge": True,
        "native_bpb": float(fused_bits.mean()),
        "common_mask_bases": int(mask.sum()),
        "common_mask_bpb": float(fused_bits[mask].mean()),
        "mean_preupdate_lm_weight": weight_sum / max(weight_observations, 1),
        "final_mean_lm_weight": float(weights.mean()),
        "final_lm_weight_quantiles": {
            "q00": float(np.quantile(weights, 0.00)),
            "q25": float(np.quantile(weights, 0.25)),
            "q50": float(np.quantile(weights, 0.50)),
            "q75": float(np.quantile(weights, 0.75)),
            "q100": float(np.quantile(weights, 1.00)),
        },
    }


def trace_path(root: Path, segment: str, window: int, model: str) -> Path:
    return root / "traces_position_major" / segment / f"w{window:06d}" / model


def generate_local_trace(args: argparse.Namespace, segment: str, window: int) -> dict[str, Any]:
    segment_path = args.input_root / "segments" / f"{segment}.seq"
    depth_path = args.output_root / "traces_depth_major" / segment / f"w{window:06d}" / "stap_local"
    position_path = trace_path(args.output_root, segment, window, "stap_local")
    timing_path = args.output_root / "timings" / segment / f"w{window:06d}_stap_local.json"
    log_path = args.output_root / "logs" / segment / f"w{window:06d}_stap_local.log"

    if position_path.exists() and not trace_complete(position_path):
        raise RuntimeError(f"refusing to overwrite incomplete position trace: {position_path}")
    if trace_complete(position_path):
        return json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.is_file() else {
            "status": "reused", "position_trace": str(position_path)
        }
    if depth_path.exists() and not trace_complete(depth_path):
        raise RuntimeError(f"refusing to overwrite incomplete depth trace: {depth_path}")

    command = [
        sys.executable,
        str(REPO_ROOT / "scripts/run_probability_trace.py"),
        "--model", "nc_prefix",
        "--source-file", str(segment_path),
        "--source-format", "raw",
        "--output-trace", str(depth_path),
        "--trace-dtype", "float32",
        "--shard-rows", str(args.shard_rows),
        "--nc-prefix-window-bases", str(window),
        "--token-merge-size", "1",
        "--nc-prefix-backend", "fast_cpp",
        "--nc-prefix-geco2-level", "10",
        "--nc-prefix-scope", "local",
    ]
    log_path.parent.mkdir(parents=True, exist_ok=True)
    timing_path.parent.mkdir(parents=True, exist_ok=True)
    timing_raw = timing_path.with_suffix(".time.txt")
    timed_command = ["/usr/bin/time", "-o", str(timing_raw), "-f", "%e\n%M", *command]
    start_utc = datetime.now(timezone.utc)
    started = perf_counter()
    if not trace_complete(depth_path):
        with log_path.open("w", encoding="utf-8") as log:
            log.write(json.dumps({"command": command}) + "\n")
            log.flush()
            completed = subprocess.run(timed_command, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT)
        if completed.returncode != 0:
            raise RuntimeError(f"local trace generation failed; inspect {log_path}")
    conversion_started = perf_counter()
    convert_probability_trace_to_position_major(
        depth_path,
        position_path,
        shard_rows=int(args.shard_rows),
        dtype="float32",
        overwrite=False,
        verify_checksum=True,
        store_emit_position=False,
    )
    if not trace_complete(position_path):
        raise RuntimeError(f"position trace conversion did not complete: {position_path}")
    time_values = timing_raw.read_text(encoding="utf-8").splitlines() if timing_raw.is_file() else []
    result = {
        "status": "complete",
        "segment": segment,
        "window_bases": int(window),
        "started_at_utc": start_utc.isoformat(),
        "ended_at_utc": datetime.now(timezone.utc).isoformat(),
        "wall_seconds": perf_counter() - started,
        "trace_generation_wall_seconds": float(time_values[0]) if time_values else None,
        "peak_rss_kb": int(time_values[1]) if len(time_values) > 1 else None,
        "position_conversion_seconds": perf_counter() - conversion_started,
        "command": command,
        "log": str(log_path),
        "depth_trace": str(depth_path),
        "position_trace": str(position_path),
    }
    write_json(timing_path, result)
    return result


def existing_row(input_root: Path, segment: str, window: int) -> dict[str, Any]:
    path = input_root / "summaries" / segment / f"w{window:06d}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def validate_baseline(
    expected: dict[str, Any],
    models: dict[str, dict[str, Any]],
    fusions: dict[str, dict[str, Any]],
    atol: float,
) -> None:
    for name, observed in models.items():
        reference = float(expected["models"][name]["common_mask_bpb"])
        if abs(float(observed["common_mask_bpb"]) - reference) > atol:
            raise RuntimeError(f"shared baseline mismatch for {name}: {observed['common_mask_bpb']} vs {reference}")
    for glm in GLMS:
        key = f"{glm}_stap"
        reference = float(expected["fusions"][key]["common_mask_bpb"])
        if abs(float(fusions[key]["common_mask_bpb"]) - reference) > atol:
            raise RuntimeError(f"shared fusion mismatch for {key}: {fusions[key]['common_mask_bpb']} vs {reference}")


def git_commit() -> str | None:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL
    )
    return result.stdout.strip() if result.returncode == 0 else None


def aggregate_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    aggregate: list[dict[str, Any]] = []
    for window in sorted({int(row["window_bases"]) for row in rows}):
        for glm in GLMS:
            subset = [row for row in rows if int(row["window_bases"]) == window and row["glm"] == glm]
            values = {key: [float(row[key]) for row in subset] for key in (
                "glm_bpb", "stap_local_bpb", "stap_shared_bpb", "local_fusion_bpb",
                "shared_fusion_bpb", "g_local", "g_shared", "g_cross", "delta_stap_scope",
                "local_relative_gain_percent", "shared_relative_gain_percent",
            )}
            result: dict[str, Any] = {"window_bases": window, "glm": glm, "segment_count": len(subset)}
            for key, samples in values.items():
                result[key] = statistics.fmean(samples)
                result[f"{key}_sd"] = statistics.stdev(samples) if len(samples) > 1 else 0.0
            result["local_positive_segments"] = sum(value > 0.0 for value in values["g_local"])
            result["shared_positive_segments"] = sum(value > 0.0 for value in values["g_shared"])
            aggregate.append(result)
    return aggregate


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_results(output_root: Path, rows: list[dict[str, Any]], aggregate: list[dict[str, Any]]) -> None:
    import matplotlib.pyplot as plt

    colors = {"local": "#6f8f82", "shared": "#365f75"}
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.15), sharey=True)
    rng = np.random.default_rng(20260812)
    for axis, glm in zip(axes, GLMS):
        for scope, offset in (("local", -0.10), ("shared", 0.10)):
            gain_key = f"g_{scope}"
            for x_index, window in enumerate(WINDOWS):
                values = [
                    float(row[gain_key]) for row in rows
                    if row["glm"] == glm and int(row["window_bases"]) == window
                ]
                jitter = rng.uniform(-0.025, 0.025, size=len(values))
                axis.scatter(
                    x_index + offset + jitter, values, s=17, color=colors[scope], alpha=0.48,
                    edgecolors="none", zorder=2,
                )
                mean_row = next(
                    row for row in aggregate if row["glm"] == glm and int(row["window_bases"]) == window
                )
                axis.scatter(
                    x_index + offset, float(mean_row[gain_key]), s=48, color=colors[scope],
                    edgecolors="white", linewidths=0.7, zorder=3,
                    label=f"STAP-{scope}" if x_index == 0 else None,
                )
            means = [
                float(next(row for row in aggregate if row["glm"] == glm and int(row["window_bases"]) == w)[gain_key])
                for w in WINDOWS
            ]
            axis.plot(np.arange(len(WINDOWS)) + offset, means, color=colors[scope], linewidth=1.3)
        axis.axhline(0.0, color="#777777", linewidth=0.7)
        axis.set_title("Carbon 3B" if glm == "carbon" else "Evo2 7B", fontsize=10)
        axis.set_xticks(range(len(WINDOWS)), ["8k", "128k"])
        axis.set_xlabel("Context length (bp)")
        axis.grid(axis="y", color="#dddddd", linewidth=0.6)
    axes[0].set_ylabel("Fusion gain (bpb)")
    axes[1].legend(frameon=False, fontsize=8, loc="best")
    fig.tight_layout()
    figure_dir = output_root / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_dir / "stap_scope_ablation.pdf", bbox_inches="tight")
    fig.savefig(figure_dir / "stap_scope_ablation.svg", bbox_inches="tight")
    fig.savefig(figure_dir / "stap_scope_ablation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    if not args.analysis_only and not args.skip_generation:
        for segment in args.segments:
            for window in sorted(set(args.window_bases)):
                generate_local_trace(args, segment, window)

    detailed_rows: list[dict[str, Any]] = []
    evidence: list[dict[str, Any]] = []
    for segment in args.segments:
        for window in sorted(set(args.window_bases)):
            local_path = trace_path(args.output_root, segment, window, "stap_local")
            shared_path = trace_path(args.input_root, segment, window, "stap")
            if not trace_complete(local_path) or not trace_complete(shared_path):
                raise RuntimeError(f"required STAP trace missing for {segment} w{window}")
            local = standalone_summary(local_path)
            shared = standalone_summary(shared_path)
            models: dict[str, dict[str, Any]] = {"stap": shared}
            shared_fusions: dict[str, dict[str, Any]] = {}
            local_fusions: dict[str, dict[str, Any]] = {}
            for glm in GLMS:
                glm_path = trace_path(args.input_root, segment, window, glm)
                if not trace_complete(glm_path):
                    raise RuntimeError(f"required gLM trace missing: {glm_path}")
                models[glm] = standalone_summary(glm_path)
                shared_fusions[f"{glm}_stap"] = fusion_summary(
                    glm_path, shared_path, args.fusion_eta, args.initial_lm_weight
                )
                local_fusions[f"{glm}_stap_local"] = fusion_summary(
                    glm_path, local_path, args.fusion_eta, args.initial_lm_weight
                )
            reference = existing_row(args.input_root, segment, window)
            validate_baseline(reference, models, shared_fusions, args.baseline_atol)

            for summary in [local, shared, *models.values(), *shared_fusions.values(), *local_fusions.values()]:
                if int(summary["common_mask_bases"]) != EXPECTED_SCORED_BASES:
                    raise RuntimeError(f"unexpected scored bases: {summary['common_mask_bases']}")
            if int(local["row_count"]) != EXPECTED_BASES or int(shared["row_count"]) != EXPECTED_BASES:
                raise RuntimeError("unexpected STAP trace length")

            evidence.append({
                "segment": segment,
                "window_bases": int(window),
                "stap_local": local,
                "stap_shared": shared,
                "models": models,
                "local_fusions": local_fusions,
                "shared_fusions": shared_fusions,
            })
            for glm in GLMS:
                glm_bpb = float(models[glm]["common_mask_bpb"])
                local_bpb = float(local_fusions[f"{glm}_stap_local"]["common_mask_bpb"])
                shared_bpb = float(shared_fusions[f"{glm}_stap"]["common_mask_bpb"])
                detailed_rows.append({
                    "segment": segment,
                    "window_bases": int(window),
                    "glm": glm,
                    "scored_bases": EXPECTED_SCORED_BASES,
                    "glm_bpb": glm_bpb,
                    "stap_local_bpb": float(local["common_mask_bpb"]),
                    "stap_shared_bpb": float(shared["common_mask_bpb"]),
                    "local_fusion_bpb": local_bpb,
                    "shared_fusion_bpb": shared_bpb,
                    "g_local": glm_bpb - local_bpb,
                    "g_shared": glm_bpb - shared_bpb,
                    "g_cross": local_bpb - shared_bpb,
                    "delta_stap_scope": float(local["common_mask_bpb"]) - float(shared["common_mask_bpb"]),
                    "local_relative_gain_percent": 100.0 * (glm_bpb - local_bpb) / glm_bpb,
                    "shared_relative_gain_percent": 100.0 * (glm_bpb - shared_bpb) / glm_bpb,
                })

    aggregate = aggregate_rows(detailed_rows)
    write_csv(args.output_root / "results_long.csv", detailed_rows)
    write_csv(args.output_root / "results_macro.csv", aggregate)
    write_json(args.output_root / "evidence.json", evidence)
    manifest = {
        "experiment": "OrSa STAP local-vs-shared information-scope ablation",
        "status": "analysis_pending_plot",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "input_root": str(args.input_root),
        "output_root": str(args.output_root),
        "segments": list(args.segments),
        "window_bases": sorted(set(args.window_bases)),
        "segment_bases": EXPECTED_BASES,
        "common_mask_block_bases": COMMON_BLOCK_BASES,
        "expected_scored_bases_per_segment": EXPECTED_SCORED_BASES,
        "stap_level": 10,
        "token_merge_size": 1,
        "fusion_eta": float(args.fusion_eta),
        "fusion_initial_lm_weight": float(args.initial_lm_weight),
        "masked_positions_update_hedge": True,
        "completed_local_traces": len(args.segments) * len(set(args.window_bases)),
        "completed_local_fusions": len(args.segments) * len(set(args.window_bases)) * len(GLMS),
        "results_long": str(args.output_root / "results_long.csv"),
        "results_macro": str(args.output_root / "results_macro.csv"),
    }
    write_json(args.output_root / "manifest.json", manifest)
    plot_results(args.output_root, detailed_rows, aggregate)
    manifest["status"] = "complete"
    write_json(args.output_root / "manifest.json", manifest)
    print(json.dumps({"manifest": manifest, "aggregate": aggregate}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
