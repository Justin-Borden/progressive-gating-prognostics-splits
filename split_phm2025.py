"""Reproducible PHM North America 2025 water-wash interval extraction and chronological splitting.

Reproduces the exact interval construction, chronological outer/inner partitioning,
and training-only preprocessing described in Supplementary Section S6 and Table S13.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

CONDITIONS = ["Sensed_Altitude", "Sensed_Mach", "Sensed_Pamb"]
SNAPSHOTS = (6, 7, 8)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_complete_intervals(csv_path: Path) -> tuple[list[dict[str, Any]], list[str], str]:
    """Average Snapshots 6-8 per cycle and extract complete water-wash intervals."""
    frame = pd.read_csv(csv_path)
    stable = frame[frame["Snapshot"].isin(SNAPSHOTS)].copy()
    keys = ["ESN", "Cycles_Since_New"]
    targets = ["Cycles_to_WW", "Cumulative_WWs"]
    if (stable.groupby(keys)[targets].nunique() > 1).any().any():
        raise ValueError("Maintenance labels disagree across snapshots at the same cycle")

    feature_columns = CONDITIONS + [c for c in frame.columns if c.startswith("Sensed_") and c not in CONDITIONS]
    cyc = stable.groupby(keys, as_index=False)[feature_columns + targets].mean().sort_values(keys)

    intervals: list[dict[str, Any]] = []
    for (esn, maintenance), part in cyc.groupby(["ESN", "Cumulative_WWs"], sort=True):
        part = part.sort_values("Cycles_Since_New")
        y = part["Cycles_to_WW"].to_numpy(dtype=np.float32)
        zeros = np.flatnonzero(np.isclose(y, 0.0))
        if not len(zeros):
            continue
        if len(zeros) != 1 or zeros[0] != len(y) - 1:
            raise ValueError("A complete interval must have exactly one terminal maintenance event")
        if len(part) < 2:
            continue
        cycles = part["Cycles_Since_New"].to_numpy(dtype=np.int64)
        if not np.allclose(y, cycles[-1] - cycles):
            raise ValueError("Cycles_to_WW is inconsistent with the maintenance boundary")
        intervals.append(
            {
                "engine_id": int(esn),
                "sample_id": f"ESN{int(esn)}_WW_{int(maintenance)}",
                "maintenance_id": int(maintenance),
                "cycle": cycles,
                "x": part[feature_columns].to_numpy(dtype=np.float64),
                "y": y,
            }
        )
    return intervals, feature_columns, sha256(csv_path)


def chronological_split(
    intervals: list[dict[str, Any]],
) -> tuple[list[int], list[int], list[int], list[int], list[dict[str, int]]]:
    """Split each engine chronologically using floor(0.8*N) outer and floor(0.8*N_dev) inner cuts."""
    inner_train, val, test, dev_pool, engine_rows = [], [], [], [], []
    for esn in sorted({item["engine_id"] for item in intervals}):
        indices = sorted(
            (i for i, item in enumerate(intervals) if item["engine_id"] == esn),
            key=lambda i: (intervals[i]["cycle"][0], intervals[i]["cycle"][-1]),
        )
        n = len(indices)
        cut = int(np.floor(0.8 * n))
        inner = int(np.floor(0.8 * cut))
        if not 0 < inner < cut < n:
            raise ValueError(f"Insufficient complete intervals for ESN {esn}: {n}")
        for left, right in zip(indices, indices[1:]):
            if intervals[left]["cycle"][-1] >= intervals[right]["cycle"][0]:
                raise ValueError(f"Overlapping intervals for ESN {esn}")
        inner_train.extend(indices[:inner])
        val.extend(indices[inner:cut])
        dev_pool.extend(indices[:cut])
        test.extend(indices[cut:])
        engine_rows.append(
            {
                "esn": int(esn),
                "complete_intervals": n,
                "train_pool": cut,
                "inner_train": inner,
                "inner_validation": cut - inner,
                "test": n - cut,
                "training_last_cycle": int(intervals[indices[cut - 1]]["cycle"][-1]),
                "test_first_cycle": int(intervals[indices[cut]]["cycle"][0]),
            }
        )
    return inner_train, val, test, dev_pool, engine_rows


def fit_scaler(intervals: list[dict[str, Any]], fitting_indices: list[int]) -> dict[str, Any]:
    """Fit training-only median imputation, Z-score statistics, and maximum horizon scale."""
    fit_x = np.concatenate([intervals[i]["x"] for i in fitting_indices], axis=0)
    median = np.nanmedian(fit_x, axis=0)
    if not np.isfinite(median).all():
        raise ValueError("Entirely missing training feature")
    fit_x = np.where(np.isfinite(fit_x), fit_x, median)
    mean = fit_x.mean(axis=0)
    std = fit_x.std(axis=0)
    std[std < 1e-8] = 1.0
    target_scale = float(max(np.max(intervals[i]["y"]) for i in fitting_indices))
    return {
        "median": median.tolist(),
        "mean": mean.tolist(),
        "std": std.tolist(),
        "target_scale": target_scale,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce PHM 2025 water-wash chronological splits (Supplementary Table S13)."
    )
    parser.add_argument("--csv", type=Path, required=True, help="Path to official PHM 2025 training_data.csv")
    parser.add_argument("--verify-json", type=Path, default=None, help="Optional splits/phm2025_ww_splits.json to verify against")
    parser.add_argument("--export-json", type=Path, default=None, help="Optional output path to save computed split metadata")
    args = parser.parse_args()

    intervals, feature_columns, source_hash = load_complete_intervals(args.csv)
    train_idx, val_idx, test_idx, dev_idx, engine_rows = chronological_split(intervals)
    sel_scaler = fit_scaler(intervals, train_idx)
    refit_scaler = fit_scaler(intervals, dev_idx)

    test_points = sum(len(intervals[i]["y"]) for i in test_idx)
    test_max_horizon = float(max(np.max(intervals[i]["y"]) for i in test_idx))

    for row in engine_rows:
        print(
            f"ESN{row['esn']}: complete={row['complete_intervals']}, "
            f"inner_train={row['inner_train']}, val={row['inner_validation']}, "
            f"dev={row['train_pool']}, test={row['test']}"
        )
    print(
        f"Total: complete={len(intervals)}, inner_train={len(train_idx)}, "
        f"val={len(val_idx)}, dev={len(dev_idx)}, test={len(test_idx)} "
        f"({test_points} test observations, max test horizon={test_max_horizon:.0f} cycles)"
    )
    print(
        f"Target scales: selection={sel_scaler['target_scale']:.0f} cycles, "
        f"refit={refit_scaler['target_scale']:.0f} cycles"
    )

    computed = {
        "feature_columns": feature_columns,
        "official_training_csv_sha256": source_hash,
        "target_scales": {
            "selection_inner_train_max_horizon": sel_scaler["target_scale"],
            "refit_development_max_horizon": refit_scaler["target_scale"],
            "test_max_horizon": test_max_horizon,
        },
        "engine_splits": engine_rows,
        "inner_train_ids": [intervals[i]["sample_id"] for i in train_idx],
        "validation_ids": [intervals[i]["sample_id"] for i in val_idx],
        "development_ids": [intervals[i]["sample_id"] for i in dev_idx],
        "test_ids": [intervals[i]["sample_id"] for i in test_idx],
        "intervals": [
            {
                "sample_id": item["sample_id"],
                "esn": item["engine_id"],
                "start_cycle": int(item["cycle"][0]),
                "end_cycle": int(item["cycle"][-1]),
                "n_points": int(len(item["y"])),
            }
            for item in intervals
        ],
    }

    if args.verify_json is not None:
        ref = json.loads(args.verify_json.read_text(encoding="utf-8"))
        for key in (
            "feature_columns",
            "official_training_csv_sha256",
            "target_scales",
            "engine_splits",
            "inner_train_ids",
            "validation_ids",
            "development_ids",
            "test_ids",
            "intervals",
        ):
            assert computed[key] == ref[key], f"PHM 2025 mismatch in field: {key}"
        assert test_points == 1646, f"Expected 1646 test observations, got {test_points}"
        print(f"VERIFIED: exact match against {args.verify_json}")

    if args.export_json is not None:
        args.export_json.parent.mkdir(parents=True, exist_ok=True)
        args.export_json.write_text(json.dumps(computed, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
