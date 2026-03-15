from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from model import SpectralBridgeConfig, SpectralBridgeNet


def resolve_device(requested: str = "auto") -> torch.device:
    if requested == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        raise RuntimeError("MPS requested but not available.")
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        raise RuntimeError("CUDA requested but not available.")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def normalize_time_ms(t: np.ndarray) -> np.ndarray:
    return (t.astype(np.float32) - 1.0) / 99.0


def collate_infer(batch: List[Dict[str, np.ndarray]]) -> Dict[str, torch.Tensor]:
    bsz = len(batch)
    max_ctx = max(len(x["ctx_times"]) for x in batch)
    max_tgt = max(len(x["tgt_times"]) for x in batch)

    ctx_times = torch.zeros(bsz, max_ctx, dtype=torch.float32)
    ctx_values = torch.zeros(bsz, max_ctx, dtype=torch.float32)
    ctx_mask = torch.ones(bsz, max_ctx, dtype=torch.bool)  # True => padding

    tgt_times = torch.zeros(bsz, max_tgt, dtype=torch.float32)
    tgt_mask = torch.ones(bsz, max_tgt, dtype=torch.bool)  # True => padding

    for i, item in enumerate(batch):
        c_len = len(item["ctx_times"])
        t_len = len(item["tgt_times"])
        ctx_times[i, :c_len] = torch.from_numpy(item["ctx_times"])
        ctx_values[i, :c_len] = torch.from_numpy(item["ctx_values"])
        ctx_mask[i, :c_len] = False
        tgt_times[i, :t_len] = torch.from_numpy(item["tgt_times"])
        tgt_mask[i, :t_len] = False

    return {
        "ctx_times": ctx_times,
        "ctx_values": ctx_values,
        "ctx_mask": ctx_mask,
        "tgt_times": tgt_times,
        "tgt_mask": tgt_mask,
    }


def load_checkpoint_model(checkpoint_path: Path, device: torch.device) -> SpectralBridgeNet:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model_cfg = SpectralBridgeConfig(**ckpt["model_config"])
    model = SpectralBridgeNet(model_cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model


def load_test_frame(csv_path: Path) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(
        csv_path,
        dtype={
            "Sample_ID": np.int32,
            "Time_ms": np.int16,
            "Is_Context": np.int8,
            "Value": np.float32,
        },
    )
    required = {"Sample_ID", "Time_ms", "Is_Context", "Value"}
    if not required.issubset(df.columns):
        raise ValueError("Input CSV must include Sample_ID, Time_ms, Is_Context, Value columns.")

    df["_row_id"] = np.arange(len(df), dtype=np.int64)
    sorted_df = df.sort_values(["Sample_ID", "Time_ms"], kind="stable").reset_index(drop=True)
    return df, sorted_df


def make_dense_arrays(sorted_df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    total_rows = len(sorted_df)
    if total_rows % 100 != 0:
        raise ValueError(f"Unexpected row count {total_rows}; expected multiple of 100.")

    n_samples = total_rows // 100
    sample_ids = sorted_df["Sample_ID"].to_numpy(dtype=np.int32).reshape(n_samples, 100)
    times = sorted_df["Time_ms"].to_numpy(dtype=np.int16).reshape(n_samples, 100)
    is_context = sorted_df["Is_Context"].to_numpy(dtype=np.int8).reshape(n_samples, 100).astype(bool)
    values = sorted_df["Value"].to_numpy(dtype=np.float32).reshape(n_samples, 100)

    first_ids = sample_ids[:, 0]
    if not np.all(sample_ids == first_ids[:, None]):
        raise ValueError("Rows are not grouped by complete Sample_ID blocks.")
    if not np.all(np.sort(times, axis=1) == times):
        raise ValueError("Time axis is not sorted within each sample.")

    return first_ids, times, is_context, values


@torch.no_grad()
def fill_missing_values(
    model: SpectralBridgeNet,
    times: np.ndarray,
    is_context: np.ndarray,
    values: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    filled_values = values.copy()
    n_samples = times.shape[0]

    for start in tqdm(range(0, n_samples, batch_size), desc="fill_targets"):
        end = min(n_samples, start + batch_size)
        batch_list: List[Dict[str, np.ndarray]] = []
        batch_meta: List[Tuple[int, np.ndarray]] = []

        for sample_idx in range(start, end):
            ctx_idx = np.where(is_context[sample_idx])[0]
            tgt_idx = np.where(~is_context[sample_idx])[0]
            if tgt_idx.size == 0:
                continue

            batch_list.append(
                {
                    "ctx_times": normalize_time_ms(times[sample_idx, ctx_idx]),
                    "ctx_values": filled_values[sample_idx, ctx_idx].astype(np.float32),
                    "tgt_times": normalize_time_ms(times[sample_idx, tgt_idx]),
                }
            )
            batch_meta.append((sample_idx, tgt_idx))

        if not batch_list:
            continue

        collated = collate_infer(batch_list)
        pred = model(
            ctx_times=collated["ctx_times"].to(device),
            ctx_values=collated["ctx_values"].to(device),
            tgt_times=collated["tgt_times"].to(device),
            ctx_key_padding_mask=collated["ctx_mask"].to(device),
            tgt_key_padding_mask=collated["tgt_mask"].to(device),
        ).detach().cpu().numpy()

        for i, (sample_idx, tgt_idx) in enumerate(batch_meta):
            t_len = len(tgt_idx)
            filled_values[sample_idx, tgt_idx] = pred[i, :t_len]

    return filled_values


@torch.no_grad()
def estimate_mse_from_context_holdout(
    model: SpectralBridgeNet,
    sample_ids: np.ndarray,
    times: np.ndarray,
    is_context: np.ndarray,
    values: np.ndarray,
    device: torch.device,
    batch_size: int,
    rounds: int,
    holdout_frac: float,
    seed: int,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    n_samples = len(sample_ids)
    squared_errors: List[np.ndarray] = []
    per_sample_sum = np.zeros(n_samples, dtype=np.float64)
    per_sample_count = np.zeros(n_samples, dtype=np.int64)
    skipped_samples = 0

    for rnd in range(rounds):
        jobs: List[Dict[str, np.ndarray]] = []
        meta: List[Tuple[int, np.ndarray, np.ndarray]] = []

        for sample_idx in range(n_samples):
            ctx_idx = np.where(is_context[sample_idx])[0]
            if ctx_idx.size < 2:
                skipped_samples += 1
                continue

            holdout_count = int(round(ctx_idx.size * holdout_frac))
            holdout_count = max(1, min(holdout_count, ctx_idx.size - 1))

            perm = rng.permutation(ctx_idx.size)
            holdout_idx = np.sort(ctx_idx[perm[:holdout_count]])
            keep_idx = np.sort(ctx_idx[perm[holdout_count:]])

            jobs.append(
                {
                    "ctx_times": normalize_time_ms(times[sample_idx, keep_idx]),
                    "ctx_values": values[sample_idx, keep_idx].astype(np.float32),
                    "tgt_times": normalize_time_ms(times[sample_idx, holdout_idx]),
                }
            )
            meta.append((sample_idx, holdout_idx, values[sample_idx, holdout_idx].astype(np.float32)))

        for start in tqdm(range(0, len(jobs), batch_size), desc=f"cv_round_{rnd + 1}/{rounds}"):
            end = min(len(jobs), start + batch_size)
            sub_jobs = jobs[start:end]
            sub_meta = meta[start:end]
            collated = collate_infer(sub_jobs)

            pred = model(
                ctx_times=collated["ctx_times"].to(device),
                ctx_values=collated["ctx_values"].to(device),
                tgt_times=collated["tgt_times"].to(device),
                ctx_key_padding_mask=collated["ctx_mask"].to(device),
                tgt_key_padding_mask=collated["tgt_mask"].to(device),
            ).detach().cpu().numpy()

            for i, (sample_idx, holdout_idx, truth_vals) in enumerate(sub_meta):
                pred_vals = pred[i, : len(holdout_idx)]
                err_sq = (pred_vals - truth_vals) ** 2
                squared_errors.append(err_sq)
                per_sample_sum[sample_idx] += float(np.sum(err_sq))
                per_sample_count[sample_idx] += len(err_sq)

    if not squared_errors:
        raise RuntimeError("No holdout predictions were produced; cannot estimate MSE.")

    all_sq = np.concatenate(squared_errors, axis=0)
    per_sample_mse = np.divide(
        per_sample_sum,
        np.maximum(per_sample_count, 1),
        out=np.zeros_like(per_sample_sum, dtype=np.float64),
        where=per_sample_count > 0,
    )
    valid_sample_mask = per_sample_count > 0
    valid_per_sample_mse = per_sample_mse[valid_sample_mask]

    percentiles = [5, 25, 50, 75, 95]
    pct_values = np.percentile(valid_per_sample_mse, percentiles)

    stats: Dict[str, float] = {
        "holdout_point_mse_mean": float(np.mean(all_sq)),
        "holdout_point_rmse": float(np.sqrt(np.mean(all_sq))),
        "per_sample_mse_mean": float(np.mean(valid_per_sample_mse)),
        "per_sample_mse_std": float(np.std(valid_per_sample_mse)),
        "num_rounds": int(rounds),
        "holdout_fraction": float(holdout_frac),
        "num_samples_total": int(n_samples),
        "num_samples_evaluated": int(np.sum(valid_sample_mask)),
        "num_samples_skipped": int(skipped_samples),
        "num_holdout_points_total": int(all_sq.size),
    }
    for p, val in zip(percentiles, pct_values):
        stats[f"per_sample_mse_p{p}"] = float(val)

    return stats


def build_filled_dataframe(sorted_df: pd.DataFrame, filled_values: np.ndarray) -> pd.DataFrame:
    out_sorted = sorted_df.copy()
    out_sorted["Value"] = filled_values.reshape(-1).astype(np.float32)
    out_full = out_sorted.sort_values("_row_id", kind="stable").drop(columns=["_row_id"]).reset_index(drop=True)
    return out_full


def read_training_best_val_mse(train_result_json: Path) -> float | None:
    if not train_result_json.exists():
        return None
    with train_result_json.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    best_val = payload.get("best_val_mse")
    if best_val is None:
        return None
    return float(best_val)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fill missing test values with model predictions and estimate MSE via context holdout."
    )
    parser.add_argument(
        "--test_csv",
        type=str,
        default="test_features_spectral - test_features_spectral.csv",
        help="Input competition test CSV.",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="outputs/final_full_best/checkpoints/best.pt",
        help="Path to trained best.pt checkpoint.",
    )
    parser.add_argument(
        "--filled_output_csv",
        type=str,
        default="test_features_filled.csv",
        help="Output CSV with Value filled for Is_Context=0 rows.",
    )
    parser.add_argument(
        "--train_result_json",
        type=str,
        default="outputs/final_full_best/train_result.json",
        help="Training result JSON to read best_val_mse reference.",
    )
    parser.add_argument(
        "--report_json",
        type=str,
        default="mse_estimate_report.json",
        help="Path to save MSE estimate report JSON.",
    )
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "mps", "cpu", "cuda"])
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--cv_rounds", type=int, default=5)
    parser.add_argument("--cv_holdout_frac", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not (0.0 < args.cv_holdout_frac < 1.0):
        raise ValueError("--cv_holdout_frac must be between 0 and 1.")
    if args.cv_rounds < 1:
        raise ValueError("--cv_rounds must be >= 1.")

    device = resolve_device(args.device)
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print(f"Using device: {device}")
    print(f"Loading checkpoint: {checkpoint_path}")
    model = load_checkpoint_model(checkpoint_path, device=device)

    test_path = Path(args.test_csv)
    print(f"Loading test CSV: {test_path}")
    original_df, sorted_df = load_test_frame(test_path)
    del original_df

    sample_ids, times, is_context, values = make_dense_arrays(sorted_df)
    print(f"Loaded {len(sample_ids)} samples ({len(sorted_df)} rows).")

    print("Running target-point inference to fill Is_Context=0 rows...")
    filled_values = fill_missing_values(
        model=model,
        times=times,
        is_context=is_context,
        values=values,
        device=device,
        batch_size=args.batch_size,
    )

    filled_df = build_filled_dataframe(sorted_df, filled_values)
    filled_output_path = Path(args.filled_output_csv)
    filled_output_path.parent.mkdir(parents=True, exist_ok=True)
    filled_df.to_csv(filled_output_path, index=False)
    print(f"Saved filled CSV to: {filled_output_path}")

    print(
        "Estimating MSE via context holdout "
        f"(rounds={args.cv_rounds}, holdout_frac={args.cv_holdout_frac:.2f})..."
    )
    mse_stats = estimate_mse_from_context_holdout(
        model=model,
        sample_ids=sample_ids,
        times=times,
        is_context=is_context,
        values=filled_values,
        device=device,
        batch_size=args.batch_size,
        rounds=args.cv_rounds,
        holdout_frac=args.cv_holdout_frac,
        seed=args.seed,
    )

    train_best_val_mse = read_training_best_val_mse(Path(args.train_result_json))
    report = {
        "inputs": {
            "test_csv": str(test_path),
            "checkpoint": str(checkpoint_path),
            "filled_output_csv": str(filled_output_path),
            "train_result_json": args.train_result_json,
        },
        "model_config": asdict(model.config),
        "mse_estimation": mse_stats,
        "training_reference": {
            "best_val_mse": train_best_val_mse,
        },
        "notes": [
            "Competition target ground truth is unavailable; this is a proxy estimate.",
            "Proxy MSE uses random holdout of known context points and measures prediction error on held-out points.",
        ],
    }

    report_path = Path(args.report_json)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Saved MSE estimate report to: {report_path}")
    print("---- Estimated Metrics ----")
    print(f"Proxy holdout point MSE: {mse_stats['holdout_point_mse_mean']:.8f}")
    print(f"Proxy holdout point RMSE: {mse_stats['holdout_point_rmse']:.8f}")
    print(f"Per-sample MSE mean: {mse_stats['per_sample_mse_mean']:.8f}")
    print(f"Per-sample MSE median (p50): {mse_stats['per_sample_mse_p50']:.8f}")
    if train_best_val_mse is not None:
        print(f"Training best val MSE (reference): {train_best_val_mse:.8f}")
    else:
        print("Training best val MSE (reference): unavailable")


if __name__ == "__main__":
    main()
