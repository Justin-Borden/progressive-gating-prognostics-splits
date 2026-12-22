# Data-Splitting Scripts and Partition Indices for Progressive Gating Wear-out Prognostics

This repository accompanies the manuscript:

> **Progressive Gating for Wear-out Prognostics under Non-stationary Operating Conditions**

It provides official public links to the two benchmark datasets, deterministic data-splitting scripts, and frozen partition indices required to reproduce the exact training, validation, and test partitions reported in the main article and Supplementary Material (Tables S1 and S13). Raw benchmark datasets are **not** redistributed in this repository; please obtain them directly from the official repositories below.

## Official Public Datasets

1. **NASA C-MAPSS Turbofan Engine Degradation Simulation Data Set**
   - Official repository: <https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data>
   - Required files: `train_FD001.txt`–`train_FD004.txt`, `test_FD001.txt`–`test_FD004.txt`, and `RUL_FD001.txt`–`RUL_FD004.txt`.

2. **PHM North America 2025 Conference Data Challenge**
   - Official repository: <https://data.phmsociety.org/phm-north-america-2025-conference-data-challenge/>
   - Required file: `training_data.csv` (labeled engines `ESN101`–`ESN104`), subject to the PHM Society access terms.

## Repository Contents

| Path | Description |
| --- | --- |
| `split_cmapss.py` | Reproduces the engine-disjoint 80%/20% C-MAPSS partition (`split_seed=20260909`), training-only Z-score standardization, and piecewise-linear RUL capping at 125 cycles. |
| `split_phm2025.py` | Reproduces Snapshot 6–8 aggregation, complete water-wash interval extraction, chronological outer/inner splitting, and training-only preprocessing for `ESN101`–`ESN104`. |
| `splits/cmapss_splits.json` | Frozen engine-ID partition indices and official file SHA-256 checksums for `FD001`–`FD004` (Supplementary Table S1). |
| `splits/phm2025_ww_splits.json` | Frozen chronological water-wash interval partition indices and official source checksum for PHM 2025 (Supplementary Table S13). |

## Partition Summary

### C-MAPSS (Supplementary Table S1, seed `20260909`)

| Subset | Training Engines | Validation Engines | Official Test Engines |
| --- | ---: | ---: | ---: |
| FD001 | 80 | 20 | 100 |
| FD002 | 208 | 52 | 259 |
| FD003 | 80 | 20 | 100 |
| FD004 | 199 | 50 | 248 |

### PHM 2025 Water-Wash Intervals (Supplementary Table S13)

| Engine | Complete Intervals | Inner Train | Validation | Development (Refit) | Test |
| --- | ---: | ---: | ---: | ---: | ---: |
| ESN101 | 21 | 12 | 4 | 16 | 5 |
| ESN102 | 20 | 12 | 4 | 16 | 4 |
| ESN103 | 21 | 12 | 4 | 16 | 5 |
| ESN104 | 21 | 12 | 4 | 16 | 5 |
| **Total** | **83** | **48** | **16** | **64** | **19** |

## Quick Verification

Requirements: Python 3.9+, `numpy`, and `pandas`.

```bash
# Verify C-MAPSS engine-disjoint splits against frozen indices
python split_cmapss.py --data-dir /path/to/CMAPSS --verify-json splits/cmapss_splits.json

# Verify PHM 2025 chronological water-wash splits against frozen indices
python split_phm2025.py --csv /path/to/PHM2025/training_data.csv --verify-json splits/phm2025_ww_splits.json
```

## License

The scripts and partition index files in this repository are released under the MIT License. All underlying benchmark datasets remain governed by their respective official licenses and access terms.
