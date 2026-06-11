#!/usr/bin/env python3
"""Smoke test the converted face-label data loader."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from toothseg.data.face_labels import FaceLabelDataset, VALID_SPLITS


def summarize_split(dataset: FaceLabelDataset) -> dict[str, int]:
    summary = {
        "samples": 0,
        "faces": 0,
        "labeled_faces": 0,
        "ignore_faces": 0,
        "conflict_faces": 0,
    }
    label_counter: Counter[int] = Counter()
    for sample in dataset:
        summary["samples"] += 1
        summary["faces"] += sample.face_count
        summary["labeled_faces"] += sample.labeled_face_count
        summary["ignore_faces"] += sample.ignore_face_count
        summary["conflict_faces"] += sample.conflict_face_count
        label_counter.update(int(label) for label in sample.face_labels[sample.face_mask])
        if sample.ignore_face_count != sample.conflict_face_count:
            raise ValueError(
                f"{sample.path} has {sample.ignore_face_count} ignore faces but "
                f"{sample.conflict_face_count} conflict faces"
            )
        for raw_label in sample.raw_labels:
            train_id = dataset.label_map.encode(raw_label)
            if dataset.label_map.decode(train_id) != raw_label:
                raise ValueError(f"label_map roundtrip failed for {raw_label!r}")

    if dataset.label_map.background_or_unlabeled in label_counter:
        raise ValueError("Labeled face mask includes background ID 0")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed/v1_face_labels"))
    parser.add_argument("--split-dir", type=Path, default=Path("splits/v1_seed20260612"))
    args = parser.parse_args()

    overall: dict[str, dict[str, int] | int] = {}
    total_samples = 0
    for split in VALID_SPLITS:
        dataset = FaceLabelDataset(
            processed_dir=args.processed_dir,
            split_dir=args.split_dir,
            split=split,
        )
        split_summary = summarize_split(dataset)
        overall[split] = split_summary
        total_samples += split_summary["samples"]

    all_dataset = FaceLabelDataset(processed_dir=args.processed_dir, split_dir=args.split_dir)
    if len(all_dataset) != total_samples:
        raise ValueError(f"combined dataset length {len(all_dataset)} != split total {total_samples}")

    output = {
        "processed_dir": args.processed_dir.as_posix(),
        "split_dir": args.split_dir.as_posix(),
        "label_count": len(all_dataset.label_map.raw_to_train_id),
        "background_or_unlabeled": all_dataset.label_map.background_or_unlabeled,
        "ignore_index": all_dataset.label_map.ignore_index,
        "splits": overall,
    }
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
