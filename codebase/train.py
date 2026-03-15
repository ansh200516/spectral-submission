from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from data import create_datasets, spectral_collate_fn
from model import SpectralBridgeConfig, SpectralBridgeNet


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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

    # auto
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def masked_mse_loss(pred: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    err = (pred - target) ** 2
    err = err.masked_select(valid_mask)
    if err.numel() == 0:
        return torch.tensor(0.0, device=pred.device, dtype=pred.dtype)
    return err.mean()


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
    device: torch.device,
    grad_clip: float = 1.0,
    max_batches: Optional[int] = None,
) -> float:
    model.train()
    total_loss = 0.0
    total_batches = 0

    progress = tqdm(loader, desc="train", leave=False)
    for batch in progress:
        ctx_times = batch["ctx_times"].to(device)
        ctx_values = batch["ctx_values"].to(device)
        ctx_key_padding_mask = batch["ctx_key_padding_mask"].to(device)
        tgt_times = batch["tgt_times"].to(device)
        tgt_values = batch["tgt_values"].to(device)
        tgt_valid_mask = batch["tgt_valid_mask"].to(device)
        tgt_key_padding_mask = ~tgt_valid_mask

        optimizer.zero_grad(set_to_none=True)

        pred = model(
            ctx_times=ctx_times,
            ctx_values=ctx_values,
            tgt_times=tgt_times,
            ctx_key_padding_mask=ctx_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )
        loss = masked_mse_loss(pred, tgt_values, tgt_valid_mask)
        loss.backward()

        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total_loss += float(loss.item())
        total_batches += 1
        progress.set_postfix({"mse": f"{total_loss / max(total_batches, 1):.6f}"})
        if max_batches is not None and total_batches >= max_batches:
            break

    return total_loss / max(total_batches, 1)


@torch.no_grad()
def eval_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> float:
    model.eval()
    total_loss = 0.0
    total_batches = 0

    for batch in tqdm(loader, desc="val", leave=False):
        ctx_times = batch["ctx_times"].to(device)
        ctx_values = batch["ctx_values"].to(device)
        ctx_key_padding_mask = batch["ctx_key_padding_mask"].to(device)
        tgt_times = batch["tgt_times"].to(device)
        tgt_values = batch["tgt_values"].to(device)
        tgt_valid_mask = batch["tgt_valid_mask"].to(device)
        tgt_key_padding_mask = ~tgt_valid_mask

        pred = model(
            ctx_times=ctx_times,
            ctx_values=ctx_values,
            tgt_times=tgt_times,
            ctx_key_padding_mask=ctx_key_padding_mask,
            tgt_key_padding_mask=tgt_key_padding_mask,
        )
        loss = masked_mse_loss(pred, tgt_values, tgt_valid_mask)

        total_loss += float(loss.item())
        total_batches += 1
        if max_batches is not None and total_batches >= max_batches:
            break

    return total_loss / max(total_batches, 1)


def train_model(config: Dict[str, Any], trial: Optional[Any] = None) -> Dict[str, Any]:
    set_seed(int(config["seed"]))
    device = resolve_device(config.get("device", "auto"))

    out_dir = Path(config["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_ds, val_ds = create_datasets(
        csv_path=config["csv_path"],
        val_ratio=float(config["val_ratio"]),
        seed=int(config["seed"]),
        augment_train=bool(config["augment_train"]),
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=int(config["batch_size"]),
        shuffle=True,
        num_workers=int(config["num_workers"]),
        pin_memory=False,
        collate_fn=spectral_collate_fn,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        num_workers=int(config["num_workers"]),
        pin_memory=False,
        collate_fn=spectral_collate_fn,
        drop_last=False,
    )

    model_cfg = SpectralBridgeConfig(
        hidden_dim=int(config["hidden_dim"]),
        fourier_dim=int(config["fourier_dim"]),
        num_heads=int(config["num_heads"]),
        num_enc_layers=int(config["num_enc_layers"]),
        num_dec_layers=int(config["num_dec_layers"]),
        dropout=float(config["dropout"]),
        use_gradient_checkpointing=bool(config["use_gradient_checkpointing"]),
    )
    model = SpectralBridgeNet(model_cfg).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["lr"]),
        weight_decay=float(config["weight_decay"]),
        betas=(0.9, 0.95),
    )

    max_epochs = int(config["epochs"])
    max_train_batches = config.get("max_train_batches")
    if max_train_batches is not None:
        max_train_batches = int(max_train_batches)
    steps_per_epoch = max(1, min(len(train_loader), max_train_batches or len(train_loader)))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=float(config["lr"]),
        epochs=max_epochs,
        steps_per_epoch=steps_per_epoch,
        pct_start=float(config["pct_start"]),
        anneal_strategy="cos",
        div_factor=10.0,
        final_div_factor=100.0,
    )

    history = []
    best_val = math.inf
    best_epoch = -1
    no_improve = 0
    patience = int(config["patience"])
    grad_clip = float(config["grad_clip"])
    max_train_batches = config.get("max_train_batches")
    max_val_batches = config.get("max_val_batches")
    if max_train_batches is not None:
        max_train_batches = int(max_train_batches)
    if max_val_batches is not None:
        max_val_batches = int(max_val_batches)

    start = time.time()
    for epoch in range(1, max_epochs + 1):
        train_mse = train_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
            grad_clip=grad_clip,
            max_batches=max_train_batches,
        )
        val_mse = eval_epoch(
            model=model,
            loader=val_loader,
            device=device,
            max_batches=max_val_batches,
        )

        epoch_rec = {"epoch": epoch, "train_mse": train_mse, "val_mse": val_mse}
        history.append(epoch_rec)
        print(f"epoch={epoch:03d} train_mse={train_mse:.8f} val_mse={val_mse:.8f}")

        if val_mse < best_val:
            best_val = val_mse
            best_epoch = epoch
            no_improve = 0
            best_ckpt_path = ckpt_dir / "best.pt"
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "model_config": asdict(model_cfg),
                    "train_config": config,
                    "best_val_mse": best_val,
                    "best_epoch": best_epoch,
                },
                best_ckpt_path,
            )
        else:
            no_improve += 1

        if trial is not None:
            trial.report(val_mse, step=epoch)
            if trial.should_prune():
                import optuna

                raise optuna.TrialPruned(f"Pruned at epoch {epoch} with val_mse={val_mse:.8f}")

        if no_improve >= patience:
            print(f"Early stopping triggered at epoch {epoch}.")
            break

    elapsed = time.time() - start
    result = {
        "best_val_mse": float(best_val),
        "best_epoch": int(best_epoch),
        "epochs_ran": len(history),
        "elapsed_sec": elapsed,
        "num_parameters": model.num_parameters,
        "device": str(device),
        "history": history,
        "checkpoint_path": str(ckpt_dir / "best.pt"),
    }

    with (out_dir / "train_result.json").open("w") as f:
        json.dump(result, f, indent=2)

    return result


def default_config() -> Dict[str, Any]:
    return {
        "csv_path": "spectral_graffiti_headley_recovered.csv",
        "out_dir": "outputs/final_run",
        "seed": 42,
        "val_ratio": 0.1,
        "augment_train": True,
        "batch_size": 256,
        "num_workers": 0,
        "hidden_dim": 256,
        "fourier_dim": 64,
        "num_heads": 8,
        "num_enc_layers": 4,
        "num_dec_layers": 4,
        "dropout": 0.1,
        "use_gradient_checkpointing": False,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "epochs": 200,
        "pct_start": 0.1,
        "patience": 30,
        "grad_clip": 1.0,
        "device": "auto",
        "max_train_batches": None,
        "max_val_batches": None,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SpectralBridgeNet")
    parser.add_argument("--config", type=str, default=None, help="Path to JSON config file.")
    parser.add_argument("--csv_path", type=str, default=None)
    parser.add_argument("--out_dir", type=str, default=None)
    parser.add_argument("--device", type=str, default=None, choices=["auto", "mps", "cpu", "cuda"])
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--hidden_dim", type=int, default=None)
    parser.add_argument("--fourier_dim", type=int, default=None)
    parser.add_argument("--num_heads", type=int, default=None)
    parser.add_argument("--num_enc_layers", type=int, default=None)
    parser.add_argument("--num_dec_layers", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument("--max_train_batches", type=int, default=None)
    parser.add_argument("--max_val_batches", type=int, default=None)
    parser.add_argument("--no_augment", action="store_true")
    parser.add_argument("--use_gradient_checkpointing", action="store_true")
    return parser.parse_args()


def merge_config(args: argparse.Namespace) -> Dict[str, Any]:
    cfg = default_config()

    if args.config:
        with open(args.config, "r") as f:
            file_cfg = json.load(f)
        cfg.update(file_cfg)

    overrides = {
        "csv_path": args.csv_path,
        "out_dir": args.out_dir,
        "device": args.device,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "hidden_dim": args.hidden_dim,
        "fourier_dim": args.fourier_dim,
        "num_heads": args.num_heads,
        "num_enc_layers": args.num_enc_layers,
        "num_dec_layers": args.num_dec_layers,
        "dropout": args.dropout,
        "seed": args.seed,
        "patience": args.patience,
        "max_train_batches": args.max_train_batches,
        "max_val_batches": args.max_val_batches,
    }
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v

    if args.no_augment:
        cfg["augment_train"] = False
    if args.use_gradient_checkpointing:
        cfg["use_gradient_checkpointing"] = True

    return cfg


def main() -> None:
    args = parse_args()
    cfg = merge_config(args)
    print(json.dumps(cfg, indent=2))
    result = train_model(cfg)
    print("Training complete.")
    print(json.dumps({k: result[k] for k in result if k != "history"}, indent=2))


if __name__ == "__main__":
    main()
import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from model import ModelConfig, SpectralNeuralProcess


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


@dataclass
class TrainConfig:
    csv_path: str
    output_dir: str = "artifacts"
    batch_size: int = 512
    epochs: int = 150
    lr: float = 3e-4
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    aug_ratio: float = 0.5
    n_ctx_min: int = 15
    n_ctx_max: int = 25
    patience: int = 20
    seed: int = 42
    val_start_id: int = 82000
    val_end_id: int = 89999
    num_workers: int = 0
    phase2_start_epoch: int = 100
    checkpoint_name: str = "best_model.pt"
    max_train_batches: Optional[int] = None
    max_val_batches: Optional[int] = None


def load_arrays(csv_path: str, cache_npz_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cache_path = Path(cache_npz_path)
    if cache_path.exists():
        data = np.load(cache_path)
        return (
            data["sample_ids"],
            data["times"],
            data["is_context"],
            data["values"],
        )

    df = pd.read_csv(
        csv_path,
        usecols=["Sample_ID", "Time_ms", "Is_Context", "Value"],
        dtype={"Sample_ID": np.int32, "Time_ms": np.int16, "Is_Context": np.int8, "Value": np.float32},
    )
    df.sort_values(["Sample_ID", "Time_ms"], inplace=True)

    sample_ids = df["Sample_ID"].to_numpy().reshape(-1, 100)[:, 0]
    times = df["Time_ms"].to_numpy().reshape(-1, 100)
    is_context = df["Is_Context"].to_numpy().reshape(-1, 100).astype(np.bool_)
    values = df["Value"].to_numpy().reshape(-1, 100)

    if not np.all(np.diff(sample_ids) == 1):
        raise ValueError("Expected contiguous sample IDs after sorting.")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        sample_ids=sample_ids,
        times=times,
        is_context=is_context,
        values=values,
    )
    return sample_ids, times, is_context, values


class SpectralDataset(Dataset):
    def __init__(
        self,
        times: np.ndarray,
        is_context: np.ndarray,
        values: np.ndarray,
        augment: bool,
        aug_ratio: float,
        n_ctx_min: int,
        n_ctx_max: int,
    ) -> None:
        self.times = times
        self.is_context = is_context
        self.values = values
        self.augment = augment
        self.aug_ratio = aug_ratio
        self.n_ctx_min = n_ctx_min
        self.n_ctx_max = n_ctx_max

    def set_augment(self, augment: bool, aug_ratio: Optional[float] = None) -> None:
        self.augment = augment
        if aug_ratio is not None:
            self.aug_ratio = aug_ratio

    def __len__(self) -> int:
        return self.times.shape[0]

    def __getitem__(self, idx: int) -> Dict[str, np.ndarray]:
        t = self.times[idx]
        y = self.values[idx]
        original_ctx_mask = self.is_context[idx]

        if self.augment and random.random() < self.aug_ratio:
            n_ctx = random.randint(self.n_ctx_min, self.n_ctx_max)
            n_ctx = max(1, min(99, n_ctx))
            ctx_indices = np.sort(np.random.choice(100, size=n_ctx, replace=False))
            ctx_mask = np.zeros(100, dtype=np.bool_)
            ctx_mask[ctx_indices] = True
            tgt_mask = ~ctx_mask
        else:
            ctx_mask = original_ctx_mask
            tgt_mask = ~ctx_mask

        ctx_t = t[ctx_mask]
        ctx_y = y[ctx_mask]

        return {
            "ctx_t": ctx_t.astype(np.int16),
            "ctx_y": ctx_y.astype(np.float32),
            "tgt_t_full": t.astype(np.int16),
            "tgt_y_full": y.astype(np.float32),
            "tgt_loss_mask": tgt_mask.astype(np.float32),
        }


def collate_fn(batch: list) -> Dict[str, torch.Tensor]:
    bsz = len(batch)
    max_ctx = max(item["ctx_t"].shape[0] for item in batch)

    ctx_t = np.zeros((bsz, max_ctx), dtype=np.int16)
    ctx_y = np.zeros((bsz, max_ctx), dtype=np.float32)
    ctx_pad = np.ones((bsz, max_ctx), dtype=np.bool_)

    tgt_t_full = np.stack([item["tgt_t_full"] for item in batch], axis=0).astype(np.int16)
    tgt_y_full = np.stack([item["tgt_y_full"] for item in batch], axis=0).astype(np.float32)
    tgt_loss_mask = np.stack([item["tgt_loss_mask"] for item in batch], axis=0).astype(np.float32)

    for i, item in enumerate(batch):
        n_ctx = item["ctx_t"].shape[0]
        ctx_t[i, :n_ctx] = item["ctx_t"]
        ctx_y[i, :n_ctx] = item["ctx_y"]
        ctx_pad[i, :n_ctx] = False

    return {
        "ctx_t": torch.from_numpy(ctx_t),
        "ctx_y": torch.from_numpy(ctx_y),
        "ctx_pad_mask": torch.from_numpy(ctx_pad),
        "tgt_t_full": torch.from_numpy(tgt_t_full),
        "tgt_y_full": torch.from_numpy(tgt_y_full),
        "tgt_loss_mask": torch.from_numpy(tgt_loss_mask),
    }


def make_splits(
    sample_ids: np.ndarray,
    val_start_id: int,
    val_end_id: int,
) -> Tuple[np.ndarray, np.ndarray]:
    is_val = (sample_ids >= val_start_id) & (sample_ids <= val_end_id)
    train_idx = np.where(~is_val)[0]
    val_idx = np.where(is_val)[0]
    return train_idx, val_idx


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    sq = (pred - target) ** 2
    denom = mask.sum().clamp(min=1.0)
    return (sq * mask).sum() / denom


def train_one_epoch(
    model: SpectralNeuralProcess,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float,
    max_batches: Optional[int] = None,
) -> float:
    model.train()
    running_loss = 0.0
    total_batches = 0

    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        ctx_t = batch["ctx_t"].to(device)
        ctx_y = batch["ctx_y"].to(device)
        ctx_pad = batch["ctx_pad_mask"].to(device)
        tgt_t = batch["tgt_t_full"].to(device)
        tgt_y = batch["tgt_y_full"].to(device)
        tgt_mask = batch["tgt_loss_mask"].to(device)

        optimizer.zero_grad(set_to_none=True)
        pred = model(ctx_t_ms=ctx_t, ctx_y=ctx_y, tgt_t_ms=tgt_t, ctx_padding_mask=ctx_pad)
        loss = masked_mse(pred, tgt_y, tgt_mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()

        running_loss += float(loss.item())
        total_batches += 1

    return running_loss / max(1, total_batches)


@torch.no_grad()
def evaluate(
    model: SpectralNeuralProcess,
    loader: DataLoader,
    device: torch.device,
    max_batches: Optional[int] = None,
) -> float:
    model.eval()
    total_sq = 0.0
    total_n = 0.0

    for batch_idx, batch in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        ctx_t = batch["ctx_t"].to(device)
        ctx_y = batch["ctx_y"].to(device)
        ctx_pad = batch["ctx_pad_mask"].to(device)
        tgt_t = batch["tgt_t_full"].to(device)
        tgt_y = batch["tgt_y_full"].to(device)
        tgt_mask = batch["tgt_loss_mask"].to(device)

        pred = model(ctx_t_ms=ctx_t, ctx_y=ctx_y, tgt_t_ms=tgt_t, ctx_padding_mask=ctx_pad)
        sq = (pred - tgt_y) ** 2
        total_sq += float((sq * tgt_mask).sum().item())
        total_n += float(tgt_mask.sum().item())

    return total_sq / max(1.0, total_n)


def build_loaders(cfg: TrainConfig) -> Tuple[DataLoader, DataLoader]:
    output_dir = Path(cfg.output_dir)
    cache_npz_path = str(output_dir / "dataset_cache.npz")
    sample_ids, times, is_context, values = load_arrays(cfg.csv_path, cache_npz_path)

    train_idx, val_idx = make_splits(
        sample_ids=sample_ids,
        val_start_id=cfg.val_start_id,
        val_end_id=cfg.val_end_id,
    )

    train_ds = SpectralDataset(
        times=times[train_idx],
        is_context=is_context[train_idx],
        values=values[train_idx],
        augment=True,
        aug_ratio=cfg.aug_ratio,
        n_ctx_min=cfg.n_ctx_min,
        n_ctx_max=cfg.n_ctx_max,
    )
    val_ds = SpectralDataset(
        times=times[val_idx],
        is_context=is_context[val_idx],
        values=values[val_idx],
        augment=False,
        aug_ratio=0.0,
        n_ctx_min=20,
        n_ctx_max=20,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        collate_fn=collate_fn,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        collate_fn=collate_fn,
        drop_last=False,
    )
    return train_loader, val_loader


def run_training(
    model_cfg: ModelConfig,
    train_cfg: TrainConfig,
    trial=None,
    save_checkpoints: bool = True,
) -> Dict[str, float]:
    set_seed(train_cfg.seed)
    device = get_device()
    output_dir = Path(train_cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_loader, val_loader = build_loaders(train_cfg)
    model = SpectralNeuralProcess(model_cfg).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=train_cfg.lr,
        weight_decay=train_cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=50, T_mult=2, eta_min=train_cfg.lr / 100.0
    )

    best_val = float("inf")
    best_epoch = -1
    wait = 0
    history = []

    pbar = tqdm(range(1, train_cfg.epochs + 1), desc="training", leave=False)
    for epoch in pbar:
        # Two-phase schedule: disable random split augmentation in phase 2.
        if epoch >= train_cfg.phase2_start_epoch:
            train_loader.dataset.set_augment(True, aug_ratio=0.0)
        else:
            train_loader.dataset.set_augment(True, aug_ratio=train_cfg.aug_ratio)

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            grad_clip=train_cfg.grad_clip,
            max_batches=train_cfg.max_train_batches,
        )
        val_mse = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            max_batches=train_cfg.max_val_batches,
        )
        scheduler.step(epoch - 1)

        history.append({"epoch": epoch, "train_loss": train_loss, "val_mse": val_mse})
        pbar.set_postfix({"train_loss": f"{train_loss:.6f}", "val_mse": f"{val_mse:.6f}"})

        if trial is not None:
            trial.report(val_mse, step=epoch)
            if trial.should_prune():
                raise RuntimeError("trial_pruned")

        if val_mse < best_val:
            best_val = val_mse
            best_epoch = epoch
            wait = 0
            if save_checkpoints:
                ckpt_path = output_dir / train_cfg.checkpoint_name
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "model_cfg": asdict(model_cfg),
                        "train_cfg": asdict(train_cfg),
                        "best_val_mse": best_val,
                        "best_epoch": best_epoch,
                    },
                    ckpt_path,
                )
        else:
            wait += 1

        if wait >= train_cfg.patience:
            break

    metrics_path = output_dir / "metrics.json"
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(
            {"best_val_mse": best_val, "best_epoch": best_epoch, "history": history},
            f,
            indent=2,
        )

    return {"best_val_mse": best_val, "best_epoch": float(best_epoch)}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Spectral Neural Process model.")
    p.add_argument("--csv-path", required=True, help="Path to spectral_graffiti_headley_recovered.csv")
    p.add_argument("--output-dir", default="artifacts")
    p.add_argument("--hparams-json", default=None)
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--aug-ratio", type=float, default=0.5)
    p.add_argument("--n-ctx-min", type=int, default=15)
    p.add_argument("--n-ctx-max", type=int, default=25)
    p.add_argument("--phase2-start-epoch", type=int, default=100)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-train-batches", type=int, default=None)
    p.add_argument("--max-val-batches", type=int, default=None)

    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--n-heads", type=int, default=8)
    p.add_argument("--n-encoder-layers", type=int, default=6)
    p.add_argument("--n-decoder-layers", type=int, default=6)
    p.add_argument("--ff-mult", type=int, default=4)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--n-fourier-freqs", type=int, default=64)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    model_cfg = ModelConfig(
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_encoder_layers=args.n_encoder_layers,
        n_decoder_layers=args.n_decoder_layers,
        ff_mult=args.ff_mult,
        dropout=args.dropout,
        n_fourier_freqs=args.n_fourier_freqs,
    )
    train_cfg = TrainConfig(
        csv_path=args.csv_path,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        aug_ratio=args.aug_ratio,
        n_ctx_min=args.n_ctx_min,
        n_ctx_max=args.n_ctx_max,
        phase2_start_epoch=args.phase2_start_epoch,
        patience=args.patience,
        seed=args.seed,
        max_train_batches=args.max_train_batches,
        max_val_batches=args.max_val_batches,
    )

    if args.hparams_json is not None:
        with open(args.hparams_json, "r", encoding="utf-8") as f:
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
        train_cfg.batch_size = int(hp["batch_size"])
        train_cfg.lr = float(hp["lr"])
        train_cfg.weight_decay = float(hp["weight_decay"])
        train_cfg.aug_ratio = float(hp["aug_ratio"])
        train_cfg.n_ctx_min = int(hp["n_ctx_min"])
        train_cfg.n_ctx_max = int(hp["n_ctx_max"])

    metrics = run_training(model_cfg=model_cfg, train_cfg=train_cfg, trial=None, save_checkpoints=True)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
