from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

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


def build_grouped_samples(df: pd.DataFrame) -> List[Dict[str, np.ndarray]]:
    df = df.sort_values(["Sample_ID", "Time_ms"], kind="stable").reset_index(drop=True)
    samples: List[Dict[str, np.ndarray]] = []
    for sid, g in df.groupby("Sample_ID", sort=False):
        times = g["Time_ms"].to_numpy(dtype=np.int16)
        is_ctx = g["Is_Context"].to_numpy(dtype=np.int8)
        values = g["Value"].to_numpy(dtype=np.float32)

        ctx_mask = is_ctx == 1
        tgt_mask = ~ctx_mask

        samples.append(
            {
                "sample_id": np.int64(sid),
                "ctx_times": normalize_time_ms(times[ctx_mask]),
                "ctx_values": values[ctx_mask],
                "tgt_times": normalize_time_ms(times[tgt_mask]),
                "tgt_times_raw": times[tgt_mask].astype(np.int16),
            }
        )
    return samples


def collate_infer(batch: List[Dict[str, np.ndarray]]) -> Dict[str, torch.Tensor]:
    b = len(batch)
    max_ctx = max(len(x["ctx_times"]) for x in batch)
    max_tgt = max(len(x["tgt_times"]) for x in batch)

    ctx_times = torch.zeros(b, max_ctx, dtype=torch.float32)
    ctx_values = torch.zeros(b, max_ctx, dtype=torch.float32)
    ctx_mask = torch.ones(b, max_ctx, dtype=torch.bool)  # True => padding

    tgt_times = torch.zeros(b, max_tgt, dtype=torch.float32)
    tgt_mask = torch.ones(b, max_tgt, dtype=torch.bool)  # True => padding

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
) -> pd.DataFrame:
    rows = []
    model.eval()

    for start in tqdm(range(0, len(samples), batch_size), desc="predict"):
        chunk = samples[start : start + batch_size]
        batch = collate_infer(chunk)

        pred = model(
            ctx_times=batch["ctx_times"].to(device),
            ctx_values=batch["ctx_values"].to(device),
            tgt_times=batch["tgt_times"].to(device),
            ctx_key_padding_mask=batch["ctx_mask"].to(device),
            tgt_key_padding_mask=batch["tgt_mask"].to(device),
        )
        pred = pred.detach().cpu().numpy()

        for i, sample in enumerate(chunk):
            t_len = len(sample["tgt_times"])
            p = pred[i, :t_len]
            for tm, val in zip(sample["tgt_times_raw"], p):
                rows.append(
                    {
                        "Sample_ID": int(sample["sample_id"]),
                        "Time_ms": int(tm),
                        "Predicted_Value": float(val),
                    }
                )

    return pd.DataFrame(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict missing points for Spectral Bridge")
    parser.add_argument("--test_csv", type=str, required=True, help="Path to test CSV")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best.pt checkpoint")
    parser.add_argument("--output_csv", type=str, default="submission.csv")
    parser.add_argument("--device", type=str, default="mps", choices=["auto", "mps", "cpu", "cuda"])
    parser.add_argument("--batch_size", type=int, default=256)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    ckpt = torch.load(args.checkpoint, map_location="cpu")
    model_cfg = SpectralBridgeConfig(**ckpt["model_config"])
    model = SpectralBridgeNet(model_cfg)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)

    df = pd.read_csv(args.test_csv)
    if not {"Sample_ID", "Time_ms", "Is_Context", "Value"}.issubset(df.columns):
        raise ValueError("Input CSV must include Sample_ID, Time_ms, Is_Context, Value columns.")

    samples = build_grouped_samples(df)
    out_df = run_inference(model=model, samples=samples, device=device, batch_size=args.batch_size)
    out_df = out_df.sort_values(["Sample_ID", "Time_ms"], kind="stable")

    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    print(f"Saved predictions to {output_path}")


if __name__ == "__main__":
    main()
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from model import ModelConfig, SpectralNeuralProcess


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_checkpoint(checkpoint_path: str, hparams_json: str = None):
    ckpt = torch.load(checkpoint_path, map_location="cpu")

    if hparams_json is not None:
        with open(hparams_json, "r", encoding="utf-8") as f:
            hp = json.load(f)
        model_cfg = ModelConfig(
            d_model=int(hp["d_model"]),
            n_heads=int(hp["n_heads"]),
            n_encoder_layers=int(hp["n_encoder_layers"]),
            n_decoder_layers=int(hp["n_decoder_layers"]),
            ff_mult=int(hp["ff_mult"]),
            dropout=float(hp["dropout"]),
            n_fourier_freqs=int(hp["n_fourier_freqs"]),
        )
    else:
        model_cfg = ModelConfig(**ckpt["model_cfg"])

    model = SpectralNeuralProcess(model_cfg)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


@torch.no_grad()
def predict_file(
    model: SpectralNeuralProcess,
    csv_path: str,
    out_csv: str,
    batch_size: int = 512,
) -> None:
    device = get_device()
    model.to(device)

    df = pd.read_csv(
        csv_path,
        usecols=["Sample_ID", "Time_ms", "Is_Context", "Value"],
        dtype={"Sample_ID": np.int32, "Time_ms": np.int16, "Is_Context": np.int8, "Value": np.float32},
    )
    df.sort_values(["Sample_ID", "Time_ms"], inplace=True)
    arr = df.to_numpy()

    sample_ids = arr[:, 0].astype(np.int32).reshape(-1, 100)
    times = arr[:, 1].astype(np.int16).reshape(-1, 100)
    is_context = arr[:, 2].astype(np.int8).reshape(-1, 100).astype(np.bool_)
    values = arr[:, 3].astype(np.float32).reshape(-1, 100)

    ctx_counts = is_context.sum(axis=1)
    tgt_counts = (~is_context).sum(axis=1)
    fixed_shape = np.all(ctx_counts == ctx_counts[0]) and np.all(tgt_counts == tgt_counts[0])

    rows_out = []
    n_samples = times.shape[0]

    if fixed_shape:
        nc = int(ctx_counts[0])
        nt = int(tgt_counts[0])
        for start in tqdm(range(0, n_samples, batch_size), desc="predict"):
            end = min(n_samples, start + batch_size)
            t_batch = times[start:end]
            c_batch = is_context[start:end]
            y_batch = values[start:end]

            ctx_t = np.stack([t_batch[i][c_batch[i]] for i in range(end - start)], axis=0).astype(np.int16)
            ctx_y = np.stack([y_batch[i][c_batch[i]] for i in range(end - start)], axis=0).astype(np.float32)
            tgt_t = np.stack([t_batch[i][~c_batch[i]] for i in range(end - start)], axis=0).astype(np.int16)

            assert ctx_t.shape[1] == nc and tgt_t.shape[1] == nt

            pred = model(
                ctx_t_ms=torch.from_numpy(ctx_t).to(device),
                ctx_y=torch.from_numpy(ctx_y).to(device),
                tgt_t_ms=torch.from_numpy(tgt_t).to(device),
            )
            pred_np = pred.detach().cpu().numpy()

            for i in range(end - start):
                sid = int(sample_ids[start + i, 0])
                tgt_times = tgt_t[i]
                tgt_preds = pred_np[i]
                for t_ms, p in zip(tgt_times.tolist(), tgt_preds.tolist()):
                    rows_out.append((sid, int(t_ms), float(p)))
    else:
        for i in tqdm(range(n_samples), desc="predict"):
            ctx_mask = is_context[i]
            ctx_t = torch.from_numpy(times[i][ctx_mask][None, :]).to(device)
            ctx_y = torch.from_numpy(values[i][ctx_mask][None, :]).to(device)
            tgt_t_np = times[i][~ctx_mask]
            tgt_t = torch.from_numpy(tgt_t_np[None, :]).to(device)
            pred = model(ctx_t_ms=ctx_t, ctx_y=ctx_y, tgt_t_ms=tgt_t)[0].detach().cpu().numpy()
            sid = int(sample_ids[i, 0])
            for t_ms, p in zip(tgt_t_np.tolist(), pred.tolist()):
                rows_out.append((sid, int(t_ms), float(p)))

    out_df = pd.DataFrame(rows_out, columns=["Sample_ID", "Time_ms", "Predicted_Value"])
    out_df.sort_values(["Sample_ID", "Time_ms"], inplace=True)
    Path(out_csv).parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(out_csv, index=False)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate submission CSV for Spectral Bridge.")
    p.add_argument("--csv-path", required=True, help="Path to test CSV")
    p.add_argument("--checkpoint", required=True, help="Path to best_model.pt")
    p.add_argument("--out-csv", default="artifacts/submission.csv")
    p.add_argument("--hparams-json", default=None, help="Optional path to best_hparams.json")
    p.add_argument("--batch-size", type=int, default=512)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    model = load_checkpoint(args.checkpoint, args.hparams_json)
    predict_file(model=model, csv_path=args.csv_path, out_csv=args.out_csv, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
