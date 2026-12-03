#!/usr/bin/env python3
"""Build the paper-v2 DNACorpus view from pinned NCBI assemblies.

The original DNACorpus files are never modified. Thirteen unchanged sources are
represented by relative symlinks; EnIn, PlFa, ScPo and HePy are reconstructed
as flat A/C/G/T streams and must match the hashes recorded by the earlier
corrected-supplement analysis.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path


SPECS = {
    "HePy": {"accession": "GCF_000307795.1", "records": 1, "raw_bases": 1_667_892, "acgt_bases": 1_667_850, "sha256": "e6455c3df397d117b34537f66e36d5346250d8b965ca8635056fe9e11af467ce"},
    "ScPo": {"accession": "GCF_000002945.2", "records": 4, "raw_bases": 12_591_253, "acgt_bases": 12_590_851, "sha256": "db1d12c94718991f721c1ba668a23135647c8adbe424acc9fefbf4bde6be74e1"},
    "PlFa": {"accession": "GCF_000002765.5", "records": 15, "raw_bases": 23_326_872, "acgt_bases": 23_326_872, "sha256": "291a56c864c0b040d97d2f35ee1d583f83cdd374e178dfb9c9680de2920d2f28"},
    "EnIn": {"accession": "GCF_000330505.1", "records": 1144, "raw_bases": 40_878_307, "acgt_bases": 40_496_007, "sha256": "efd3b7e450ad150a0bb8a3da56f9bf543857259f7a0ff1d94543c67366988658"},
}


def read_fasta(path: Path) -> tuple[int, str]:
    records = 0
    chunks: list[str] = []
    for line in path.read_text(encoding="ascii").splitlines():
        if line.startswith(">"):
            records += 1
        else:
            chunks.append(line.strip().upper())
    return records, "".join(chunks)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--recovery-root", type=Path, required=True)
    parser.add_argument("--original-root", type=Path, default=Path("datasets/DNACorpus"))
    parser.add_argument("--output-root", type=Path, default=Path("datasets/DNACorpus_paper_v2"))
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for source_path in sorted(args.original_root.iterdir()):
        if not source_path.is_file() or source_path.name in SPECS:
            continue
        target = args.output_root / source_path.name
        expected_link = os.path.relpath(source_path.resolve(), target.parent.resolve())
        if target.is_symlink():
            if os.readlink(target) != expected_link:
                raise ValueError(f"unexpected existing symlink: {target}")
        elif target.exists():
            raise FileExistsError(target)
        else:
            target.symlink_to(expected_link)
        payload = source_path.read_bytes().upper()
        rows.append({"source": source_path.name, "kind": "original_dnacorpus_symlink", "bases": len(payload), "sha256": hashlib.sha256(payload).hexdigest(), "path": str(target)})

    for source, spec in SPECS.items():
        fasta_files = list((args.recovery_root / source).rglob("*.fna"))
        if len(fasta_files) != 1:
            raise ValueError(f"{source}: expected one .fna, found {fasta_files}")
        record_count, raw = read_fasta(fasta_files[0])
        clean = "".join(base for base in raw if base in "ACGT")
        digest = hashlib.sha256(clean.encode("ascii")).hexdigest()
        observed = (record_count, len(raw), len(clean), digest)
        expected = (spec["records"], spec["raw_bases"], spec["acgt_bases"], spec["sha256"])
        if observed != expected:
            raise ValueError(f"{source}: reconstruction mismatch: observed={observed}, expected={expected}")
        target = args.output_root / source
        if target.exists() and target.read_bytes() != clean.encode("ascii"):
            raise ValueError(f"refusing to overwrite different existing file: {target}")
        target.write_bytes(clean.encode("ascii"))
        rows.append({"source": source, "kind": "pinned_official_clean_acgt", "accession": spec["accession"], "records": record_count, "raw_bases": len(raw), "bases": len(clean), "sha256": digest, "source_fasta": str(fasta_files[0]), "path": str(target)})

    rows.sort(key=lambda row: row["source"])
    manifest = {"schema_version": 1, "dataset": "DNACorpus_paper_v2", "source_count": len(rows), "total_bases": sum(row["bases"] for row in rows), "sources": rows}
    (args.output_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    if manifest["source_count"] != 17 or manifest["total_bases"] != 715_968_925:
        raise ValueError(f"unexpected dataset totals: {manifest['source_count']=}, {manifest['total_bases']=}")
    print(json.dumps({"source_count": manifest["source_count"], "total_bases": manifest["total_bases"], "manifest": str(args.output_root / "manifest.json")}, indent=2))


if __name__ == "__main__":
    main()
