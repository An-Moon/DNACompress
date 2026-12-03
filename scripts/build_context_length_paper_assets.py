#!/usr/bin/env python3
"""Build auditable tables and figures for the DNACorpus context-length result."""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "dnacorpus_context_length_paper_assets_v1"
WINDOWS = [8192, 16384, 32768, 65536, 131072]
SOURCES = ["OrSa", "DaRe", "HoSa", "GaGa", "DrMe", "EnIn", "ScPo", "WaMe", "PlFa", "EsCo", "AnCa", "HaHi"]
SHORT_SOURCES = ["AeCa", "HePy", "YeMi", "AgPh", "BuEb"]
PAPER_LENGTHS = {"EnIn": 40_496_007, "PlFa": 23_326_872, "ScPo": 12_590_851, "HePy": 1_667_850}
ACCESSIONS = {
    "EnIn": "GCF_000330505.1",
    "PlFa": "GCF_000002765.5 (current: .6)",
    "ScPo": "GCF_000002945.2",
    "HePy": "GCF_000307795.1",
}
DIAGNOSES = {
    "EnIn": "same species/strain likely; official scaffold assembly is longer; original is processed/subset/older",
    "PlFa": "same isolate likely; official complete assembly is longer; selected .5 is not current .6",
    "ScPo": "same strain likely; official has 3 chromosomes plus mitochondrion and is longer",
    "HePy": "same strain very likely; near-complete genome version/indel difference",
}


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main_summary_path(source: str) -> Path:
    slug = source.lower()
    return ROOT / "outputs" / f"dnacorpus_context_length_probe_{slug}_seed20260812_w8k131k_v1" / "summary.json"


def build_main_tables() -> tuple[list[dict], list[dict]]:
    per_source = []
    buckets: dict[int, list[dict]] = defaultdict(list)
    for source in SOURCES:
        payload = json.loads(main_summary_path(source).read_text())
        rows_by_window: dict[int, list[dict]] = defaultdict(list)
        for row in payload["rows"]:
            rows_by_window[int(row["window_bases"])].append(row)
        for window in WINDOWS:
            rows = rows_by_window[window]
            if len(rows) != 3:
                raise ValueError(f"{source} w{window}: expected 3 segments, found {len(rows)}")
            values = {
                "stap": [r["models"]["stap"]["common_mask_bpb"] for r in rows],
                "carbon": [r["models"]["carbon"]["common_mask_bpb"] for r in rows],
                "carbon_stap": [r["fusions"]["carbon_stap"]["common_mask_bpb"] for r in rows],
                "evo2": [r["models"]["evo2_optimized"]["common_mask_bpb"] for r in rows],
                "evo2_stap": [r["fusions"]["evo2_optimized_stap"]["common_mask_bpb"] for r in rows],
            }
            out = {
                "source": source,
                "window_bases": window,
                "segment_count": 3,
                "segment_bases": int(payload["segment_bases"]),
                "common_mask_bases_per_segment": int(rows[0]["models"]["stap"]["common_mask_bases"]),
            }
            for name, vals in values.items():
                out[f"{name}_mean_bpb"] = float(np.mean(vals))
                out[f"{name}_sd_bpb"] = float(np.std(vals, ddof=1))
            out["carbon_fusion_gain_bpb"] = out["carbon_mean_bpb"] - out["carbon_stap_mean_bpb"]
            out["evo2_fusion_gain_bpb"] = out["evo2_mean_bpb"] - out["evo2_stap_mean_bpb"]
            per_source.append(out)
            buckets[window].append(out)

    macro = []
    for window in WINDOWS:
        rows = buckets[window]
        out = {"window_bases": window, "source_count": len(rows), "segments_per_source": 3}
        for name in ["stap", "carbon", "carbon_stap", "evo2", "evo2_stap"]:
            vals = [r[f"{name}_mean_bpb"] for r in rows]
            out[f"{name}_macro_mean_bpb"] = float(np.mean(vals))
            out[f"{name}_between_source_sd_bpb"] = float(np.std(vals, ddof=1))
        for model in ["carbon", "evo2"]:
            gains = [r[f"{model}_fusion_gain_bpb"] for r in rows]
            out[f"{model}_fusion_gain_macro_bpb"] = float(np.mean(gains))
            out[f"{model}_fusion_gain_between_source_sd_bpb"] = float(np.std(gains, ddof=1))
            out[f"{model}_fusion_positive_source_count"] = sum(g > 0 for g in gains)
        macro.append(out)
    return per_source, macro


def build_short_protocol() -> list[dict]:
    trace_root = ROOT / "outputs" / "dnacorpus_full_sequence_context_probe_supp_v1" / "traces_position_major"
    rows = []
    for source in SHORT_SOURCES:
        source_len = (ROOT / "datasets" / "DNACorpus" / source).stat().st_size
        manifests = sorted((trace_root / source).glob("w*/stap/manifest.json"))
        available = []
        counts = {}
        for path in manifests:
            manifest = json.loads(path.read_text())
            window = int(manifest["window_bases"])
            available.append(window)
            producer = manifest.get("producer_config", {})
            counts[window] = int(producer.get("window_count") or math.ceil(source_len / window))
        max_window = max(available)
        rows.append({
            "source": source,
            "sequence_bases": source_len,
            "protocol": "full_sequence_single_source",
            "spatial_replicate_count": 1,
            "available_window_bases": ";".join(str(x) for x in sorted(available)),
            "maximum_window_bases": max_window,
            "windows_at_maximum_length": counts[max_window],
            "complete_windows_at_maximum_length": source_len // max_window,
            "tail_bases_at_maximum_length": source_len % max_window,
            "supports_main_three_segment_protocol": False,
            "reason_not_pooled": "different spatial replication and maximum context support",
        })
    return rows


def build_version_audit() -> list[dict]:
    rows = []
    for source, paper_len in PAPER_LENGTHS.items():
        local_len = (ROOT / "datasets" / "DNACorpus" / source).stat().st_size
        rows.append({
            "source": source,
            "local_dnacorpus_bases": local_len,
            "paper_or_official_clean_acgt_bases": paper_len,
            "difference_bases": paper_len - local_len,
            "exact_sequence_match": False,
            "official_accession": ACCESSIONS[source],
            "repository_diagnosis": DIAGNOSES[source],
            "paper_v2_explains_version_switch": False,
        })
    return rows


def plot_main(macro: list[dict]) -> None:
    labels = ["8k", "16k", "32k", "64k", "128k"]
    x = np.arange(len(WINDOWS))
    colors = {"Evo2": "#2f93ff", "Evo2 + STAP": "#f07a32", "Carbon": "#4dbf73", "Carbon + STAP": "#df6ca5", "STAP": "#8f70e8"}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), constrained_layout=True)
    series = [
        ("Evo2", "evo2_macro_mean_bpb", "o"),
        ("Evo2 + STAP", "evo2_stap_macro_mean_bpb", "s"),
        ("Carbon", "carbon_macro_mean_bpb", "^"),
        ("Carbon + STAP", "carbon_stap_macro_mean_bpb", "D"),
        ("STAP", "stap_macro_mean_bpb", "P"),
    ]
    for label, key, marker in series:
        axes[0].plot(x, [r[key] for r in macro], label=label, color=colors[label], marker=marker, linewidth=2.2, markersize=6)
    axes[0].set_title("a  Compression across context lengths", loc="left", fontweight="bold")
    axes[0].set_ylabel("Bits per base (bpb)")
    axes[0].set_xticks(x, labels)
    axes[0].set_xlabel("Context length (bases)")
    axes[0].grid(axis="y", alpha=0.22)
    axes[0].legend(frameon=False, ncol=2, fontsize=9)

    for model, label, marker, color in [
        ("evo2", "Evo2 + STAP gain", "o", colors["Evo2"]),
        ("carbon", "Carbon + STAP gain", "^", colors["Carbon"]),
    ]:
        axes[1].plot(x, [r[f"{model}_fusion_gain_macro_bpb"] for r in macro], label=label, color=color, marker=marker, linewidth=2.2, markersize=6)
    axes[1].axhline(0, color="#555555", linewidth=1)
    axes[1].set_title("b  Residual benefit of sequence-scale statistics", loc="left", fontweight="bold")
    axes[1].set_ylabel("Standalone minus fused bpb")
    axes[1].set_xticks(x, labels)
    axes[1].set_xlabel("Context length (bases)")
    axes[1].grid(axis="y", alpha=0.22)
    axes[1].legend(frameon=False, fontsize=9)
    fig.suptitle("Longer gLM context absorbs part, but not all, of STAP's complementary signal", fontsize=13, fontweight="bold")
    for suffix in ["png", "pdf"]:
        fig.savefig(OUT / f"figure_context_length_main.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    per_source, macro = build_main_tables()
    short = build_short_protocol()
    versions = build_version_audit()
    write_csv(OUT / "table_main_per_source_context.csv", per_source)
    write_csv(OUT / "table_main_macro_context.csv", macro)
    write_csv(OUT / "table_short_source_protocol.csv", short)
    write_csv(OUT / "table_data_version_audit.csv", versions)
    plot_main(macro)
    manifest = {
        "schema_version": 1,
        "main_sources": SOURCES,
        "short_sources": SHORT_SOURCES,
        "windows": WINDOWS,
        "main_protocol": "three aligned non-overlapping 2,097,152-base segments; common 8,192-block-start mask",
        "short_protocol": "full sequence; one spatial source replicate; source-dependent maximum context",
        "aggregation": "segment arithmetic mean within source; source arithmetic mean for macro curves",
        "data_version_note": "latest paper lengths use official clean-ACGT supplements for EnIn, PlFa, ScPo, HePy; main context experiment uses local original DNACorpus files",
        "files": sorted(p.name for p in OUT.iterdir() if p.name != "manifest.json"),
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
