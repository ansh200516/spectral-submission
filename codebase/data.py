from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


@dataclass
class DataBundle:
    sample_ids: np.ndarray
    times: np.ndarray
    values: np.ndarray
    context_mask: np.ndarray


def load_spectral_csv(csv_path: str | Path) -> DataBundle:
    """
    Load and compact the challenge CSV into dense per-sample arrays.

    Output shapes:
      - sample_ids: [N]
      - times: [N, 100]
      - values: [N, 100]
      - context_mask: [N, 100] (bool)
    """
    df = pd.read_csv(
        csv_path,
        dtype={
            "Sample_ID": np.int32,
            "Time_ms": np.int16,
            "Is_Context": np.int8,
            "Value": np.float32,
        },
    )
    df = df.sort_values(["Sample_ID", "Time_ms"], kind="stable").reset_index(drop=True)

    total_rows = len(df)
    if total_rows % 100 != 0:
        raise ValueError(f"Unexpected row count {total_rows}; expected multiple of 100.")

    sample_ids = df["Sample_ID"].to_numpy(dtype=np.int32)
    time_vals = df["Time_ms"].to_numpy(dtype=np.int16)
    ctx_vals = df["Is_Context"].to_numpy(dtype=np.int8)
    value_vals = df["Value"].to_numpy(dtype=np.float32)

    num_samples = total_rows // 100
    sample_ids_2d = sample_ids.reshape(num_samples, 100)
    times = time_vals.reshape(num_samples, 100)
    context_mask = ctx_vals.reshape(num_samples, 100).astype(bool)
    values = value_vals.reshape(num_samples, 100)

    # Validate contiguous grouping and per-sample completeness.
    first_ids = sample_ids_2d[:, 0]
    if not np.all(sample_ids_2d == first_ids[:, None]):
        raise ValueError("Rows are not grouped by complete Sample_ID blocks.")
    if not np.all(np.sort(times, axis=1) == times):
        raise ValueError("Time axis is not sorted within each sample.")

    return DataBundle(
        sample_ids=first_ids,
        times=times,
        values=values,
        context_mask=context_mask,
    )


def build_train_val_indices(
    num_samples: int,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    idx = np.arange(num_samples, dtype=np.int64)
    rng.shuffle(idx)
    val_size = int(round(num_samples * val_ratio))
    val_idx = np.sort(idx[:val_size])
    train_idx = np.sort(idx[val_size:])
    return train_idx, val_idx


class SpectralDataset(Dataset):
    def __init__(
        self,
        bundle: DataBundle,
        indices: np.ndarray,
        augment: bool = False,
        context_resample_prob: float = 0.3,
        time_reverse_prob: float = 0.5,
        min_context_points: int = 15,
        max_context_points: int = 25,
        seed: int = 42,
    ) -> None:
        self.bundle = bundle
        self.indices = indices
        self.augment = augment
        self.context_resample_prob = context_resample_prob
        self.time_reverse_prob = time_reverse_prob
        self.min_context_points = min_context_points
        self.max_context_points = max_context_points
        self.rng = np.random.default_rng(seed)

        if self.min_context_points < 2:
            raise ValueError("min_context_points must be >= 2")
        if self.max_context_points >= 100:
            raise ValueError("max_context_points must be < 100")
        if self.min_context_points > self.max_context_points:
            raise ValueError("min_context_points must be <= max_context_points")

    def __len__(self) -> int:
        return len(self.indices)

    @staticmethod
    def _normalize_times(times: np.ndarray) -> np.ndarray:
        # Dataset times are 1..100 ms; normalize to [0, 1].
        return (times.astype(np.float32) - 1.0) / 99.0

    def __getitem__(self, item: int) -> Dict[str, torch.Tensor]:
        idx = int(self.indices[item])

        times = self.bundle.times[idx].copy()
        values = self.bundle.values[idx].copy()
        context_mask = self.bundle.context_mask[idx].copy()

        if self.augment:
            if self.rng.random() < self.time_reverse_prob:
                times = times[::-1]
                values = values[::-1]
                context_mask = context_mask[::-1]

            if self.rng.random() < self.context_resample_prob:
                n_ctx = int(self.rng.integers(self.min_context_points, self.max_context_points + 1))
                perm = self.rng.permutation(100)
                new_ctx_indices = perm[:n_ctx]
                context_mask = np.zeros(100, dtype=bool)
                context_mask[new_ctx_indices] = True

        target_mask = ~context_mask
        times_norm = self._normalize_times(times)

        ctx_times = torch.from_numpy(times_norm[context_mask]).float()
        ctx_values = torch.from_numpy(values[context_mask]).float()
        tgt_times = torch.from_numpy(times_norm[target_mask]).float()
        tgt_values = torch.from_numpy(values[target_mask]).float()

        return {
            "sample_id": torch.tensor(int(self.bundle.sample_ids[idx]), dtype=torch.int64),
            "ctx_times": ctx_times,
            "ctx_values": ctx_values,
            "tgt_times": tgt_times,
            "tgt_values": tgt_values,
        }


def spectral_collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    batch_size = len(batch)
    max_ctx = max(item["ctx_times"].shape[0] for item in batch)
    max_tgt = max(item["tgt_times"].shape[0] for item in batch)

    ctx_times = torch.zeros(batch_size, max_ctx, dtype=torch.float32)
    ctx_values = torch.zeros(batch_size, max_ctx, dtype=torch.float32)
    ctx_key_padding_mask = torch.ones(batch_size, max_ctx, dtype=torch.bool)

    tgt_times = torch.zeros(batch_size, max_tgt, dtype=torch.float32)
    tgt_values = torch.zeros(batch_size, max_tgt, dtype=torch.float32)
    tgt_valid_mask = torch.zeros(batch_size, max_tgt, dtype=torch.bool)

    sample_ids = torch.zeros(batch_size, dtype=torch.int64)

    for i, item in enumerate(batch):
        c_len = item["ctx_times"].shape[0]
        t_len = item["tgt_times"].shape[0]

        ctx_times[i, :c_len] = item["ctx_times"]
        ctx_values[i, :c_len] = item["ctx_values"]
        ctx_key_padding_mask[i, :c_len] = False

        tgt_times[i, :t_len] = item["tgt_times"]
        tgt_values[i, :t_len] = item["tgt_values"]
        tgt_valid_mask[i, :t_len] = True

        sample_ids[i] = item["sample_id"]

    return {
        "sample_ids": sample_ids,
        "ctx_times": ctx_times,
        "ctx_values": ctx_values,
        "ctx_key_padding_mask": ctx_key_padding_mask,
        "tgt_times": tgt_times,
        "tgt_values": tgt_values,
        "tgt_valid_mask": tgt_valid_mask,
    }


def create_datasets(
    csv_path: str | Path,
    val_ratio: float = 0.1,
    seed: int = 42,
    augment_train: bool = True,
) -> Tuple[SpectralDataset, SpectralDataset]:
    bundle = load_spectral_csv(csv_path)
    train_idx, val_idx = build_train_val_indices(len(bundle.sample_ids), val_ratio=val_ratio, seed=seed)

    train_dataset = SpectralDataset(
        bundle=bundle,
        indices=train_idx,
        augment=augment_train,
        seed=seed,
    )
    val_dataset = SpectralDataset(
        bundle=bundle,
        indices=val_idx,
        augment=False,
        seed=seed + 1,
    )
    return train_dataset, val_dataset
