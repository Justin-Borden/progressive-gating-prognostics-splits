"""Reproducible engine-disjoint C-MAPSS data splitting and standardization.

Reproduces the exact training/validation/test partition (split seed 20260909)
and training-only Z-score preprocessing described in Supplementary Section S1.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

DATASETS = ("FD001", "FD002", "FD003", "FD004")
COLUMNS = (
    ["engine_id", "cycle"]
    + [f"setting_{i}" for i in range(1, 4)]
    + [f"sensor_{i}" for i in range(1, 22)]
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_frame(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
    if frame.shape[1] != 26 or frame.isna().any().any():
        raise ValueError(f"Invalid C-MAPSS file: {path}")
    return frame.sort_values(["engine_id", "cycle"]).reset_index(drop=True)


def split_subset(
    data_dir: Path,
    dataset: str,
    split_seed: int = 20260909,
    val_fraction: float = 0.2,
    rul_cap: float = 125.0,
) -> dict[str, Any]:
    """Compute the engine-disjoint split and training-only Z-score scaler."""
    paths = {
        "train": data_dir / f"train_{dataset}.txt",
        "test": data_dir / f"test_{dataset}.txt",
        "rul": data_dir / f"RUL_{dataset}.txt",
    }
    for p in paths.values():
        if not p.exists():
            raise FileNotFoundError(f"Missing official C-MAPSS file: {p}")

    train_frame = read_frame(paths["train"])
    ids = np.sort(train_frame["engine_id"].unique()).astype(int)
    rng = np.random.default_rng(split_seed)
    shuffled = rng.permutation(ids)
    n_val = max(1, int(np.ceil(len(ids) * val_fraction)))
    val_ids = np.sort(shuffled[:n_val]).astype(int)
    train_ids = np.sort(shuffled[n_val:]).astype(int)

    fitting = train_frame[train_frame["engine_id"].isin(train_ids)].iloc[:, 2:].to_numpy(dtype=np.float64)
    mean = fitting.mean(axis=0)
    scale = fitting.std(axis=0)
    scale[scale < 1e-8] = 1.0

    test_frame = read_frame(paths["test"])
    final_rul = np.atleast_1d(np.loadtxt(paths["rul"]))
    test_ids = np.sort(test_frame["engine_id"].unique()).astype(int)
    if not np.array_equal(test_ids, np.arange(1, len(final_rul) + 1)):
        raise ValueError(f"Test engine IDs do not match RUL file length for {dataset}")

    return {
        "dataset": dataset,
        "split_seed": int(split_seed),
        "val_fraction": float(val_fraction),
        "rul_cap": float(rul_cap),
        "n_train_engines": int(len(train_ids)),
        "n_validation_engines": int(len(val_ids)),
        "n_test_engines": int(len(test_ids)),
        "train_engine_ids": train_ids.tolist(),
        "validation_engine_ids": val_ids.tolist(),
        "test_engine_ids": test_ids.tolist(),
        "scaler_mean": mean.tolist(),
        "scaler_scale": scale.tolist(),
        "official_file_sha256": {k: sha256(v) for k, v in paths.items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce engine-disjoint C-MAPSS splits (Supplementary Table S1)."
    )
    parser.add_argument("--data-dir", type=Path, required=True, help="Directory containing train/test/RUL_FD00*.txt")
    parser.add_argument("--datasets", nargs="+", default=list(DATASETS), choices=DATASETS)
    parser.add_argument("--split-seed", type=int, default=20260909)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--verify-json", type=Path, default=None, help="Optional splits/cmapss_splits.json to verify against")
    parser.add_argument("--export-json", type=Path, default=None, help="Optional output path to save computed split metadata")
    args = parser.parse_args()

    results = {}
    for ds in args.datasets:
        res = split_subset(args.data_dir, ds, split_seed=args.split_seed, val_fraction=args.val_fraction)
        results[ds] = res
        print(
            f"{ds}: train={res['n_train_engines']} engines, "
            f"validation={res['n_validation_engines']} engines, "
            f"test={res['n_test_engines']} engines"
        )

    if args.verify_json is not None:
        frozen = json.loads(args.verify_json.read_text(encoding="utf-8"))["datasets"]
        for ds, res in results.items():
            ref = frozen[ds]
            assert res["train_engine_ids"] == ref["train_engine_ids"], f"{ds}: train ID mismatch"
            assert res["validation_engine_ids"] == ref["validation_engine_ids"], f"{ds}: val ID mismatch"
            assert res["test_engine_ids"] == ref["test_engine_ids"], f"{ds}: test ID mismatch"
            assert res["official_file_sha256"] == ref["official_file_sha256"], f"{ds}: source file hash mismatch"
        print(f"VERIFIED: exact match against {args.verify_json}")

    if args.export_json is not None:
        args.export_json.parent.mkdir(parents=True, exist_ok=True)
        args.export_json.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
