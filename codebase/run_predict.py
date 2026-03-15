"""
Run prediction on test CSV using the SpectralBridgeNet checkpoint.
Replaces Value column for Is_Context=0 rows with model predictions.

Usage:
    conda activate cogni
    python run_predict.py
"""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from model import SpectralBridgeConfig, SpectralBridgeNet

# ─── Config ────────────────────────────────────────────────────────────────
TEST_CSV = "test_features_spectral - test_features_spectral.csv"
CHECKPOINT = "outputs/final_full_best/checkpoints/best.pt"
OUTPUT_CSV = "submission.csv"
BATCH_SIZE = 256
# ───────────────────────────────────────────────────────────────────────────


def resolve_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def normalize_time(t: np.ndarray) -> np.ndarray:
    """Map Time_ms from [1, 100] → [0, 1]."""
    return (t.astype(np.float32) - 1.0) / 99.0


def build_samples(df: pd.DataFrame) -> List[Dict[str, np.ndarray]]:
    """Group rows by Sample_ID and split context/target."""
    df = df.sort_values(["Sample_ID", "Time_ms"], kind="stable").reset_index(drop=True)
    samples: List[Dict[str, np.ndarray]] = []

    for sid, g in df.groupby("Sample_ID", sort=False):
        times = g["Time_ms"].to_numpy(dtype=np.int16)
        is_ctx = g["Is_Context"].to_numpy(dtype=np.int8)
        values = g["Value"].to_numpy(dtype=np.float32)

        ctx_mask = is_ctx == 1
        tgt_mask = ~ctx_mask

        samples.append({
            "sample_id": np.int64(sid),
            "ctx_times": normalize_time(times[ctx_mask]),
            "ctx_values": values[ctx_mask],
            "tgt_times": normalize_time(times[tgt_mask]),
            "tgt_times_raw": times[tgt_mask].astype(np.int16),
        })

    return samples


def collate_batch(batch: List[Dict[str, np.ndarray]]) -> Dict[str, torch.Tensor]:
    """Pad and collate a list of samples into tensors."""
    b = len(batch)
    max_ctx = max(len(x["ctx_times"]) for x in batch)
    max_tgt = max(len(x["tgt_times"]) for x in batch)

    ctx_times = torch.zeros(b, max_ctx, dtype=torch.float32)
    ctx_values = torch.zeros(b, max_ctx, dtype=torch.float32)
    ctx_mask = torch.ones(b, max_ctx, dtype=torch.bool)   # True = padding

    tgt_times = torch.zeros(b, max_tgt, dtype=torch.float32)
    tgt_mask = torch.ones(b, max_tgt, dtype=torch.bool)   # True = padding

    sample_ids = torch.zeros(b, dtype=torch.int64)

    for i, x in enumerate(batch):
        c_len = len(x["ctx_times"])
        t_len = len(x["tgt_times"])

        ctx_times[i, :c_len] = torch.from_numpy(x["ctx_times"])
        ctx_values[i, :c_len] = torch.from_numpy(x["ctx_values"])
        ctx_mask[i, :c_len] = False

        tgt_times[i, :t_len] = torch.from_numpy(x["tgt_times"])
        tgt_mask[i, :t_len] = False
        sample_ids[i] = int(x["sample_id"])

    return {
        "sample_ids": sample_ids,
        "ctx_times": ctx_times,
        "ctx_values": ctx_values,
        "ctx_mask": ctx_mask,
        "tgt_times": tgt_times,
        "tgt_mask": tgt_mask,
    }


@torch.no_grad()
def run_inference(
    model: SpectralBridgeNet,
    samples: List[Dict[str, np.ndarray]],
    device: torch.device,
    batch_size: int,
) -> Dict[int, Dict[int, float]]:
    """
    Returns: {sample_id: {time_ms: predicted_value, ...}, ...}
    """
    predictions: Dict[int, Dict[int, float]] = {}
    model.eval()

    for start in tqdm(range(0, len(samples), batch_size), desc="Predicting"):
        chunk = samples[start : start + batch_size]
        batch = collate_batch(chunk)

        pred = model(
            ctx_times=batch["ctx_times"].to(device),
            ctx_values=batch["ctx_values"].to(device),
            tgt_times=batch["tgt_times"].to(device),
            ctx_key_padding_mask=batch["ctx_mask"].to(device),
            tgt_key_padding_mask=batch["tgt_mask"].to(device),
        )
        pred_np = pred.detach().cpu().numpy()

        for i, sample in enumerate(chunk):
            sid = int(sample["sample_id"])
            t_len = len(sample["tgt_times"])
            p = pred_np[i, :t_len]
            time_to_pred = {}
            for tm, val in zip(sample["tgt_times_raw"], p):
                time_to_pred[int(tm)] = float(val)
            predictions[sid] = time_to_pred

    return predictions


def main() -> None:
    device = resolve_device()
    print(f"Using device: {device}")

    # Load model
    print(f"Loading checkpoint: {CHECKPOINT}")
    ckpt = torch.load(CHECKPOINT, map_location="cpu")
    model_cfg = SpectralBridgeConfig(**ckpt["model_config"])
    model = SpectralBridgeNet(model_cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    print(f"Model loaded — best_val_mse={ckpt.get('best_val_mse', '?')}, best_epoch={ckpt.get('best_epoch', '?')}")

    # Load test data
    print(f"Reading test CSV: {TEST_CSV}")
    df = pd.read_csv(TEST_CSV)
    print(f"  Total rows: {len(df):,}")
    print(f"  Is_Context=1 (known): {(df['Is_Context'] == 1).sum():,}")
    print(f"  Is_Context=0 (to predict): {(df['Is_Context'] == 0).sum():,}")

    # Build samples and run inference
    samples = build_samples(df)
    print(f"  Unique samples: {len(samples):,}")
    predictions = run_inference(model, samples, device, BATCH_SIZE)

    # Fill predictions into the DataFrame
    print("Filling predictions into Value column for Is_Context=0 rows...")
    filled_count = 0
    for idx, row in df.iterrows():
        if row["Is_Context"] == 0:
            sid = int(row["Sample_ID"])
            t_ms = int(row["Time_ms"])
            if sid in predictions and t_ms in predictions[sid]:
                df.at[idx, "Value"] = predictions[sid][t_ms]
                filled_count += 1

    print(f"  Filled {filled_count:,} prediction values")

    # Save output
    output_path = Path(OUTPUT_CSV)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Saved to {output_path} ({len(df):,} rows)")


if __name__ == "__main__":
    main()
