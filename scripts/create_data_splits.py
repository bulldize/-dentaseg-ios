#!/usr/bin/env python3
"""Create reproducible train/val/test splits for the oral-scan dataset."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


SEED = "20260612"
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

WITH_BASE = "\u6709\u5e95\u5ea7\u6a21\u578b"
NO_BASE = "\u65e0\u5e95\u5ea7\u6a21\u578b"
PERMANENT_DIR = "\u6052\u7259\u671f-100\u4e2a-\u542b\u4e0a\u4e0b\u988c"
MIXED_DIR = "\u66ff\u7259\u671f-100\u4e2a-\u542b\u4e0a\u4e0b\u988c"
UPPER = "\u4e0a\u988c"
LOWER = "\u4e0b\u988c"


def stable_sort_key(seed: str, sample_key: str) -> str:
    return hashlib.sha256(f"{seed}:{sample_key}".encode("utf-8")).hexdigest()


def detect_base(parts: tuple[str, ...]) -> str:
    if any(WITH_BASE in part for part in parts):
        return "with_base"
    if any(NO_BASE in part for part in parts):
        return "no_base"
    return "unknown_base"


def detect_phase(parts: tuple[str, ...], base: str) -> str:
    if base == "with_base":
        return "mixed_or_unknown"
    if any(PERMANENT_DIR in part for part in parts):
        return "permanent"
    if any(MIXED_DIR in part for part in parts):
        return "mixed_dentition"
    return "unknown_phase"


def detect_jaw(parts: tuple[str, ...], stem: str) -> str:
    lower_stem = stem.lower()
    if (
        lower_stem.endswith("_u")
        or lower_stem.endswith("-u")
        or "-u" in lower_stem
        or "upper" in lower_stem
        or "uper" in lower_stem
    ):
        return "upper"
    if (
        lower_stem.endswith("_l")
        or lower_stem.endswith("-l")
        or "-l" in lower_stem
        or "lower" in lower_stem
    ):
        return "lower"
    if any(part.startswith(UPPER) for part in parts):
        return "upper"
    if any(part.startswith(LOWER) for part in parts):
        return "lower"
    return "unknown_jaw"


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8-sig"))


def make_manifest(repo_root: Path) -> list[dict[str, str]]:
    raw_root = repo_root / "data" / "raw"
    stl_files = sorted(raw_root.rglob("*.stl"))
    rows: list[dict[str, str]] = []

    for stl_path in stl_files:
        json_path = stl_path.with_suffix(".json")
        if not json_path.exists():
            raise FileNotFoundError(f"Missing JSON for {stl_path}")

        obj = load_json(json_path)
        seg = obj.get("seg")
        if not isinstance(seg, dict) or not seg:
            raise ValueError(f"Missing or empty seg in {json_path}")
        kp = obj.get("kp")
        has_kp = isinstance(kp, dict) and bool(kp)

        rel_stl = stl_path.relative_to(repo_root).as_posix()
        rel_json = json_path.relative_to(repo_root).as_posix()
        sample_key = stl_path.with_suffix("").relative_to(raw_root).as_posix()
        parts = stl_path.relative_to(raw_root).parts
        base = detect_base(parts)
        phase = detect_phase(parts, base)
        jaw = detect_jaw(parts, stl_path.stem)
        labels = sorted(seg.keys(), key=lambda value: int(value) if value.isdigit() else value)

        rows.append(
            {
                "sample_key": sample_key,
                "stl_path": rel_stl,
                "json_path": rel_json,
                "base": base,
                "phase": phase,
                "jaw": jaw,
                "has_kp": "true" if has_kp else "false",
                "seg_region_count": str(len(seg)),
                "seg_labels": " ".join(labels),
                "stratum": "|".join([base, phase, jaw]),
            }
        )

    return rows


def assign_splits(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[row["stratum"]].append(row)

    output: list[dict[str, str]] = []
    for stratum, group_rows in sorted(grouped.items()):
        ordered = sorted(group_rows, key=lambda row: stable_sort_key(SEED, row["sample_key"]))
        n = len(ordered)
        n_train = int(n * TRAIN_RATIO)
        n_val = int(n * VAL_RATIO)
        for index, row in enumerate(ordered):
            row = dict(row)
            if index < n_train:
                row["split"] = "train"
            elif index < n_train + n_val:
                row["split"] = "val"
            else:
                row["split"] = "test"
            output.append(row)

    return sorted(output, key=lambda row: (row["split"], row["stratum"], row["sample_key"]))


def write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict[str, str]]) -> dict:
    by_split = Counter(row["split"] for row in rows)
    by_stratum_split = Counter((row["stratum"], row["split"]) for row in rows)
    kp_by_split = Counter((row["split"], row["has_kp"]) for row in rows)
    labels = sorted(
        {label for row in rows for label in row["seg_labels"].split()},
        key=lambda value: int(value) if value.isdigit() else value,
    )

    return {
        "seed": SEED,
        "ratio": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": 1 - TRAIN_RATIO - VAL_RATIO},
        "total": len(rows),
        "counts_by_split": dict(sorted(by_split.items())),
        "counts_by_stratum_and_split": {
            f"{stratum}|{split}": count
            for (stratum, split), count in sorted(by_stratum_split.items())
        },
        "kp_by_split": {
            f"{split}|has_kp={has_kp}": count
            for (split, has_kp), count in sorted(kp_by_split.items())
        },
        "raw_seg_labels": labels,
    }


def main() -> None:
    repo_root = Path.cwd()
    split_dir = repo_root / "splits" / f"v1_seed{SEED}"
    fields = [
        "sample_key",
        "split",
        "stl_path",
        "json_path",
        "base",
        "phase",
        "jaw",
        "has_kp",
        "seg_region_count",
        "seg_labels",
        "stratum",
    ]

    manifest = assign_splits(make_manifest(repo_root))
    write_csv(split_dir / "manifest.csv", manifest, fields)
    for split in ("train", "val", "test"):
        write_csv(split_dir / f"{split}.csv", [row for row in manifest if row["split"] == split], fields)

    summary = summarize(manifest)
    (split_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
