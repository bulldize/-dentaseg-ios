#!/usr/bin/env python3
"""Convert JSON seg annotations to face-level label arrays."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import struct
from collections import Counter
from pathlib import Path

import numpy as np


SPLIT_DIR = Path("splits/v1_seed20260612")
OUTPUT_DIR = Path("data/processed/v1_face_labels")
BACKGROUND_ID = 0
IGNORE_INDEX = -100


def label_sort_key(value: str) -> tuple[int, int | str]:
    return (0, int(value)) if value.isdigit() else (1, value)


def safe_sample_name(sample_key: str) -> str:
    stem = sample_key.rsplit("/", 1)[-1]
    normalized = re.sub(r"[^0-9A-Za-z._-]+", "_", stem).strip("_")
    digest = hashlib.sha1(sample_key.encode("utf-8")).hexdigest()[:12]
    return f"{digest}_{normalized or 'sample'}"


def read_binary_stl_face_count(path: Path) -> int:
    with path.open("rb") as handle:
        header = handle.read(84)
        if len(header) < 84:
            raise ValueError(f"STL too small: {path}")
        triangle_count = struct.unpack("<I", header[80:84])[0]
        expected_size = 84 + triangle_count * 50
        actual_size = path.stat().st_size
        if actual_size != expected_size:
            raise ValueError(
                f"Expected binary STL size {expected_size}, got {actual_size}: {path}"
            )
        return triangle_count


def load_split_rows(split_dir: Path) -> list[dict[str, str]]:
    manifest = split_dir / "manifest.csv"
    with manifest.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def build_label_map(rows: list[dict[str, str]]) -> dict:
    labels = sorted(
        {label for row in rows for label in row["seg_labels"].split()},
        key=label_sort_key,
    )
    return {
        "background_or_unlabeled": BACKGROUND_ID,
        "ignore_index": IGNORE_INDEX,
        "raw_to_train_id": {label: index + 1 for index, label in enumerate(labels)},
        "train_id_to_raw": {str(index + 1): label for index, label in enumerate(labels)},
    }


def rows_for_mode(rows: list[dict[str, str]], mode: str) -> list[dict[str, str]]:
    if mode == "all":
        return rows
    selected: list[dict[str, str]] = []
    for split in ("train", "val", "test"):
        split_rows = [row for row in rows if row["split"] == split]
        if not split_rows:
            raise ValueError(f"No rows for split {split}")
        selected.append(split_rows[0])
    return selected


def convert_row(
    repo_root: Path,
    row: dict[str, str],
    label_map: dict,
    output_dir: Path,
    conflict_policy: str,
) -> dict:
    stl_path = repo_root / row["stl_path"]
    json_path = repo_root / row["json_path"]
    if not stl_path.exists():
        raise FileNotFoundError(stl_path)
    if not json_path.exists():
        raise FileNotFoundError(json_path)

    face_count = read_binary_stl_face_count(stl_path)
    obj = json.loads(json_path.read_text(encoding="utf-8-sig"))
    seg = obj.get("seg")
    if not isinstance(seg, dict) or not seg:
        raise ValueError(f"Missing or empty seg: {json_path}")

    face_labels = np.full(face_count, BACKGROUND_ID, dtype=np.int32)
    face_mask = np.zeros(face_count, dtype=np.bool_)
    conflict_mask = np.zeros(face_count, dtype=np.bool_)
    duplicate_counter: Counter[int] = Counter()
    raw_to_train_id = label_map["raw_to_train_id"]

    for raw_label, indices in seg.items():
        if raw_label not in raw_to_train_id:
            raise ValueError(f"Unknown raw label {raw_label}: {json_path}")
        if not isinstance(indices, list):
            raise ValueError(f"seg[{raw_label}] is not a list: {json_path}")
        train_id = raw_to_train_id[raw_label]
        for index in indices:
            if not isinstance(index, int):
                raise ValueError(f"Non-integer face index {index!r}: {json_path}")
            if index < 0 or index >= face_count:
                raise ValueError(
                    f"Face index {index} out of range 0..{face_count - 1}: {json_path}"
                )
            if conflict_mask[index]:
                duplicate_counter[index] += 1
                continue
            if face_mask[index]:
                if face_labels[index] == train_id:
                    continue
                duplicate_counter[index] += 1
                if conflict_policy == "ignore":
                    face_labels[index] = IGNORE_INDEX
                    face_mask[index] = False
                    conflict_mask[index] = True
                continue
            face_labels[index] = train_id
            face_mask[index] = True

    if duplicate_counter and conflict_policy == "strict":
        examples = ", ".join(str(index) for index in list(duplicate_counter)[:10])
        raise ValueError(f"Duplicate seg face annotations in {json_path}: {examples}")

    split_output_dir = output_dir / row["split"]
    split_output_dir.mkdir(parents=True, exist_ok=True)
    output_name = safe_sample_name(row["sample_key"]) + ".npz"
    output_path = split_output_dir / output_name
    raw_labels = np.array(sorted(seg.keys(), key=label_sort_key), dtype=str)
    np.savez_compressed(
        output_path,
        face_labels=face_labels,
        face_mask=face_mask,
        conflict_mask=conflict_mask,
        sample_key=np.array(row["sample_key"]),
        raw_labels=raw_labels,
    )

    labeled_faces = int(face_mask.sum())
    conflict_faces = int(conflict_mask.sum())
    return {
        "sample_key": row["sample_key"],
        "split": row["split"],
        "output_path": output_path.as_posix(),
        "face_count": str(face_count),
        "labeled_faces": str(labeled_faces),
        "conflict_faces": str(conflict_faces),
        "unlabeled_faces": str(face_count - labeled_faces - conflict_faces),
        "raw_label_count": str(len(seg)),
    }


def write_csv(path: Path, rows: list[dict[str, str]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split-dir", type=Path, default=SPLIT_DIR)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    parser.add_argument("--mode", choices=("smoke", "all"), default="smoke")
    parser.add_argument(
        "--conflict-policy",
        choices=("strict", "ignore"),
        default="strict",
        help="How to handle faces assigned to multiple seg labels.",
    )
    args = parser.parse_args()

    repo_root = Path.cwd()
    rows = load_split_rows(args.split_dir)
    label_map = build_label_map(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "label_map.json").write_text(
        json.dumps(label_map, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    selected_rows = rows_for_mode(rows, args.mode)
    converted: list[dict[str, str]] = []
    errors: list[dict[str, str]] = []
    for row in selected_rows:
        try:
            converted.append(
                convert_row(
                    repo_root,
                    row,
                    label_map,
                    args.output_dir,
                    args.conflict_policy,
                )
            )
        except Exception as exc:  # noqa: BLE001 - all failures are audit output here.
            errors.append(
                {
                    "sample_key": row.get("sample_key", ""),
                    "split": row.get("split", ""),
                    "error": repr(exc),
                }
            )

    fields = [
        "sample_key",
        "split",
        "output_path",
        "face_count",
        "labeled_faces",
        "conflict_faces",
        "unlabeled_faces",
        "raw_label_count",
    ]
    manifest_name = "manifest_smoke.csv" if args.mode == "smoke" else "manifest.csv"
    errors_name = "errors_smoke.csv" if args.mode == "smoke" else "errors.csv"
    write_csv(args.output_dir / manifest_name, converted, fields)
    write_csv(args.output_dir / errors_name, errors, ["sample_key", "split", "error"])

    summary = {
        "mode": args.mode,
        "selected": len(selected_rows),
        "converted": len(converted),
        "errors": len(errors),
        "conflict_policy": args.conflict_policy,
        "output_dir": args.output_dir.as_posix(),
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
