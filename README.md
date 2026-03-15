# Spectral Bridge Challenge — Submission Repository

A deep learning solution for **gap-filling irregularly sampled time-series data** in the Spectral Bridge Challenge. This repository implements **SpectralBridgeNet**, a Transformer encoder-decoder with Fourier time embeddings, achieving validation MSE of **~0.00164** with approximately **2.76M parameters**.

---

## Table of Contents

- [Overview](#overview)
- [Problem Statement](#problem-statement)
- [Project Structure](#project-structure)
- [Architecture](#architecture)
- [Installation](#installation)
- [Data Format](#data-format)
- [Usage](#usage)
- [Configuration](#configuration)
- [Results](#results)
- [Scripts Reference](#scripts-reference)
- [References](#references)

---

## Overview

This project solves the **Spectral Bridge Challenge** — a time-series imputation task where:

- **Input**: CSV with `Sample_ID`, `Time_ms`, `Is_Context`, and `Value`
- **Task**: Predict `Value` for rows where `Is_Context=0` using known points (`Is_Context=1`)
- **Approach**: Transformer encoder-decoder with learnable Fourier time embeddings (SpectralBridgeNet)

Each sample has up to **100 time points** (1–100 ms). Some points are context (observed), the rest are targets to predict. The model learns to bridge the gaps between sparse observations.

---

## Problem Statement

Given irregularly sampled time-series data:

| Column      | Type   | Description                          |
|-------------|--------|--------------------------------------|
| `Sample_ID` | int32  | Unique sample identifier             |
| `Time_ms`   | int16  | Time point (1–100 ms)                |
| `Is_Context`| int8   | 1 = known value, 0 = to predict      |
| `Value`     | float32| Observed value (0 for targets)       |

- **100 rows per sample** (one per time point)
- Rows sorted by `Sample_ID`, then `Time_ms`
- For target rows (`Is_Context=0`), `Value` is typically 0 or placeholder
- **Goal**: Predict `Value` for all target rows

The challenge is analogous to **audio inpainting** or **signal reconstruction** — inferring missing segments from sparse observations.

---

## Project Structure

```
spectral_submission/
├── README.md                           # This file
├── codebase/                           # Main source code
│   ├── data.py                         # Data loading, dataset, augmentation
│   ├── model.py                        # SpectralBridgeNet + SpectralNeuralProcess
│   ├── train.py                        # Training script
│   ├── predict.py                      # CLI prediction (SpectralBridgeNet)
│   ├── run_predict.py                  # Quick inference (hardcoded paths)
│   ├── fill_and_estimate.py            # Fill gaps + MSE estimation via holdout
│   ├── autoresearch.py                 # Optuna hyperparameter search
│   ├── generate_blog.py                # Generates illustrated_blog.ipynb
│   ├── test_features_spectral - test_features_spectral.csv  # Test data
│   ├── outputs/                        # Training outputs
│   │   ├── autoresearch/               # Optuna search results
│   │   │   ├── best_config.json
│   │   │   ├── best_trial.json
│   │   │   ├── final_result.json
│   │   │   ├── trial_000/ ... trial_003/
│   │   │   └── best_final/             # Best config final run
│   │   └── final_full_best/            # Best checkpoint (production)
│   │       ├── checkpoints/best.pt
│   │       └── train_result.json
│   └── papers/
│       └── Deep_Prior-Based_Audio_Inpainting_Using_Multi-Resolution_Harmonic_Convolutional_Neural_Networks.pdf
└── submission/                         # Submission artifacts
    ├── submission.csv                  # Competition submission (predictions)
    └── illustrated_blog.ipynb          # Blog notebook with code + visualizations
```

---

## Architecture

### SpectralBridgeNet (Primary Model)

A Transformer-based encoder-decoder with:

1. **FourierTimeEmbedding**: Learnable Fourier features for time
   - Maps time `t ∈ [0, 1]` to `[sin(2π·t·f), cos(2π·t·f)]` for learnable frequencies `f`
   - Provides flexible spectral inductive bias for irregular sampling

2. **Context Encoder**: Processes context points `(time, value)` via self-attention
   - Input: `[time_embed, value]` per context point
   - Output: Memory representation for cross-attention

3. **Target Decoder**: CrossSelfDecoderLayer stack
   - **Cross-attention**: Target queries attend over context memory
   - **Self-attention**: Global consistency over target positions
   - **FFN**: GELU + dropout

4. **Output Head**: Linear projection to scalar predictions per target time

### SpectralNeuralProcess (Alternative)

A simpler encoder-decoder with fixed log-spaced Fourier frequencies. Supported in `predict.py` for legacy checkpoints.

### Key Hyperparameters (Best Config)

| Parameter        | Value |
|------------------|-------|
| `hidden_dim`     | 192   |
| `fourier_dim`    | 64    |
| `num_heads`      | 4     |
| `num_enc_layers` | 2     |
| `num_dec_layers` | 3     |
| `dropout`        | ~0.054|
| `batch_size`     | 128   |
| `lr`             | ~8.5e-5 |
| `weight_decay`   | ~5.3e-4 |

---

## Installation

### Requirements

- Python 3.8+
- PyTorch 2.0+ (with CUDA/MPS support recommended)
- NumPy, Pandas, tqdm
- Optuna (for hyperparameter search)
- Matplotlib, Seaborn (for blog generation)

### Setup

```bash
# Create virtual environment (optional)
python -m venv venv
source venv/bin/activate  # Linux/macOS
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install torch numpy pandas tqdm optuna matplotlib seaborn
```

Or create a `requirements.txt`:

```
torch>=2.0
numpy
pandas
tqdm
optuna
matplotlib
seaborn
```

Then:

```bash
pip install -r requirements.txt
```

---

## Data Format

### Input CSV

| Column      | Type   | Description                          |
|-------------|--------|--------------------------------------|
| Sample_ID   | int32  | Sample identifier                    |
| Time_ms     | int16  | Time point (1–100)                   |
| Is_Context  | int8   | 1 = known, 0 = to predict            |
| Value       | float32| Observed value (0 for targets)       |

- **100 rows per sample**
- Sorted by `Sample_ID`, then `Time_ms`
- Total rows = multiple of 100

### Output / Submission CSV

Same schema as input, with `Value` filled for `Is_Context=0` rows.

Alternative prediction output (from `predict.py`):

| Column           | Type   |
|------------------|--------|
| Sample_ID        | int    |
| Time_ms          | int    |
| Predicted_Value  | float  |

---

## Usage

All commands assume you are in the `codebase/` directory:

```bash
cd codebase
```

### 1. Training

**Default config:**

```bash
python train.py --csv_path spectral_graffiti_headley_recovered.csv --out_dir outputs/my_run
```

**With JSON config:**

```bash
python train.py --config outputs/autoresearch/best_config.json
```

**Override specific params:**

```bash
python train.py --csv_path data.csv --epochs 100 --batch_size 128 --device cuda
```

**Device options:** `auto`, `cuda`, `mps` (Apple Silicon), `cpu`

### 2. Prediction (CLI)

```bash
python predict.py \
  --test_csv "test_features_spectral - test_features_spectral.csv" \
  --checkpoint outputs/final_full_best/checkpoints/best.pt \
  --output_csv submission.csv
```

Output: `Sample_ID`, `Time_ms`, `Predicted_Value`.

### 3. Quick Run (Hardcoded Paths)

For fast inference with default paths:

```bash
python run_predict.py
```

- **Test CSV**: `test_features_spectral - test_features_spectral.csv`
- **Checkpoint**: `outputs/final_full_best/checkpoints/best.pt`
- **Output**: `submission.csv` (same schema as input, `Value` filled for targets)

### 4. Hyperparameter Search (Optuna)

```bash
python autoresearch.py \
  --csv_path spectral_graffiti_headley_recovered.csv \
  --out_dir outputs/autoresearch \
  --trials 20
```

Tunes: `hidden_dim`, `num_heads`, `num_enc_layers`, `num_dec_layers`, `fourier_dim`, `dropout`, `lr`, `weight_decay`, `batch_size`.

### 5. Fill and MSE Estimation

Fills test CSV and estimates MSE via context holdout:

```bash
python fill_and_estimate.py \
  --test_csv "test_features_spectral - test_features_spectral.csv" \
  --checkpoint outputs/final_full_best/checkpoints/best.pt \
  --filled_output_csv test_filled.csv \
  --report_json mse_report.json
```

### 6. Generate Blog Notebook

```bash
python generate_blog.py
```

Creates `submission/illustrated_blog.ipynb` with code cells and matplotlib visualizations.

---

## Configuration

### Training Config (JSON)

Example `best_config.json`:

```json
{
  "csv_path": "spectral_graffiti_headley_recovered.csv",
  "out_dir": "outputs/autoresearch/best_final",
  "seed": 42,
  "val_ratio": 0.1,
  "augment_train": true,
  "batch_size": 128,
  "hidden_dim": 192,
  "fourier_dim": 64,
  "num_heads": 4,
  "num_enc_layers": 2,
  "num_dec_layers": 3,
  "dropout": 0.054,
  "lr": 8.5e-5,
  "weight_decay": 0.0005,
  "epochs": 200,
  "patience": 30,
  "device": "mps"
}
```

### Model Config (SpectralBridgeConfig)

| Parameter                 | Default | Description                    |
|---------------------------|---------|--------------------------------|
| `hidden_dim`              | 256     | Transformer hidden size       |
| `fourier_dim`             | 64      | Fourier embedding dimension   |
| `num_heads`               | 8       | Attention heads                |
| `num_enc_layers`          | 4       | Encoder layers                |
| `num_dec_layers`          | 4       | Decoder layers                |
| `dropout`                 | 0.1     | Dropout rate                   |
| `use_gradient_checkpointing` | false | Memory-saving training        |

---

## Results

### Best Checkpoint

- **Path**: `codebase/outputs/final_full_best/checkpoints/best.pt`
- **Best validation MSE**: 0.001637
- **Best epoch**: 161
- **Total epochs**: 201
- **Parameters**: ~2.76M
- **Device**: MPS (Apple Silicon)

### Training History

Training converges within ~160 epochs with OneCycleLR. Validation MSE drops from ~0.06 (epoch 1) to ~0.0016 (epoch 161).

---

## Scripts Reference

| Script               | Purpose                                                                 |
|----------------------|-------------------------------------------------------------------------|
| `data.py`            | `load_spectral_csv()`, `SpectralDataset`, `spectral_collate_fn()`, `create_datasets()` |
| `model.py`           | `SpectralBridgeConfig`, `SpectralBridgeNet`, `SpectralNeuralProcess`    |
| `train.py`           | `train_model()`, `default_config()`, CLI training                        |
| `predict.py`         | CLI prediction for SpectralBridgeNet (outputs `Predicted_Value`)        |
| `run_predict.py`     | Quick inference, fills `Value` in-place, writes `submission.csv`         |
| `fill_and_estimate.py` | Fill gaps + MSE estimation via context holdout                        |
| `autoresearch.py`    | Optuna hyperparameter search                                            |
| `generate_blog.py`   | Builds `illustrated_blog.ipynb` from source files                       |

### Data Augmentation (SpectralDataset)

- **Time reversal**: Flip time axis with probability 0.5
- **Context resampling**: Randomly subsample context points (15–25) with probability 0.3

---

## References

- **Paper**: `codebase/papers/Deep_Prior-Based_Audio_Inpainting_Using_Multi-Resolution_Harmonic_Convolutional_Neural_Networks.pdf`
- **Blog**: `submission/illustrated_blog.ipynb` — walkthrough with code and visualizations

---

## License

See repository root for license information.
