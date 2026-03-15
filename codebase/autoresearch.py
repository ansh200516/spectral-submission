from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import optuna

from model import SpectralBridgeConfig, SpectralBridgeNet
from train import default_config, train_model


def estimate_num_params(cfg: Dict[str, Any]) -> int:
    model_cfg = SpectralBridgeConfig(
        hidden_dim=int(cfg["hidden_dim"]),
        fourier_dim=int(cfg["fourier_dim"]),
        num_heads=int(cfg["num_heads"]),
        num_enc_layers=int(cfg["num_enc_layers"]),
        num_dec_layers=int(cfg["num_dec_layers"]),
        dropout=float(cfg["dropout"]),
        use_gradient_checkpointing=bool(cfg["use_gradient_checkpointing"]),
    )
    model = SpectralBridgeNet(model_cfg)
    return model.num_parameters


def apply_memory_guard(cfg: Dict[str, Any]) -> Dict[str, Any]:
    cfg = dict(cfg)

    # Conservative guard to avoid RAM spikes on M3 Pro.
    hidden_dim = int(cfg["hidden_dim"])
    if hidden_dim >= 384 and int(cfg["batch_size"]) > 256:
        cfg["batch_size"] = 256
    if hidden_dim >= 256 and int(cfg["batch_size"]) > 384:
        cfg["batch_size"] = 384

    if hidden_dim >= 384 or (int(cfg["num_enc_layers"]) + int(cfg["num_dec_layers"])) >= 10:
        cfg["use_gradient_checkpointing"] = True

    return cfg


def build_trial_config(base_cfg: Dict[str, Any], trial: optuna.Trial, out_root: Path) -> Dict[str, Any]:
    cfg = dict(base_cfg)

    cfg["hidden_dim"] = trial.suggest_categorical("hidden_dim", [96, 128, 192, 256])
    cfg["num_heads"] = trial.suggest_categorical("num_heads", [4, 8])
    cfg["num_enc_layers"] = trial.suggest_categorical("num_enc_layers", [2, 3, 4])
    cfg["num_dec_layers"] = trial.suggest_categorical("num_dec_layers", [2, 3, 4])
    cfg["fourier_dim"] = trial.suggest_categorical("fourier_dim", [32, 64, 128])
    cfg["dropout"] = trial.suggest_float("dropout", 0.0, 0.15)

    cfg["lr"] = trial.suggest_float("lr", 5e-5, 5e-3, log=True)
    cfg["weight_decay"] = trial.suggest_float("weight_decay", 1e-5, 1e-3, log=True)
    cfg["batch_size"] = trial.suggest_categorical("batch_size", [128, 256, 384])
    cfg["use_gradient_checkpointing"] = False

    cfg = apply_memory_guard(cfg)
    cfg["epochs"] = int(base_cfg["search_epochs"])
    cfg["patience"] = int(base_cfg["search_patience"])
    cfg["augment_train"] = True
    cfg["max_train_batches"] = int(base_cfg["search_train_batches"])
    cfg["max_val_batches"] = int(base_cfg["search_val_batches"])
    cfg["out_dir"] = str(out_root / f"trial_{trial.number:03d}")
    return cfg


def run_search(args: argparse.Namespace) -> None:
    out_root = Path(args.out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    base_cfg = default_config()
    base_cfg["csv_path"] = args.csv_path
    base_cfg["device"] = args.device
    base_cfg["seed"] = args.seed
    base_cfg["search_epochs"] = args.search_epochs
    base_cfg["search_patience"] = args.search_patience
    base_cfg["search_train_batches"] = args.search_train_batches
    base_cfg["search_val_batches"] = args.search_val_batches

    def objective(trial: optuna.Trial) -> float:
        cfg = build_trial_config(base_cfg, trial, out_root=out_root)
        num_params = estimate_num_params(cfg)
        if num_params > args.max_params:
            raise optuna.TrialPruned(f"Model too large ({num_params} params)")

        result = train_model(cfg, trial=trial)
        trial.set_user_attr("best_epoch", result["best_epoch"])
        trial.set_user_attr("num_parameters", result["num_parameters"])
        trial.set_user_attr("checkpoint_path", result["checkpoint_path"])
        return float(result["best_val_mse"])

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=args.seed),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=5,
            n_warmup_steps=max(3, args.search_epochs // 4),
            interval_steps=1,
        ),
        study_name="spectral_bridge_autoresearch",
    )
    study.optimize(objective, n_trials=args.trials, gc_after_trial=True)

    complete_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if complete_trials:
        best = study.best_trial
        best_cfg = build_trial_config(base_cfg, best, out_root=out_root)
        best_meta = {
            "trial_number": best.number,
            "value": best.value,
            "params": best.params,
            "user_attrs": best.user_attrs,
        }
    else:
        # Fallback if all sampled trials are pruned by memory guard.
        best_cfg = dict(base_cfg)
        best_cfg.update(
            {
                "hidden_dim": 128,
                "num_heads": 4,
                "num_enc_layers": 3,
                "num_dec_layers": 3,
                "fourier_dim": 64,
                "dropout": 0.08,
                "lr": 8e-4,
                "weight_decay": 1e-4,
                "batch_size": 256,
                "use_gradient_checkpointing": False,
            }
        )
        best_cfg = apply_memory_guard(best_cfg)
        best_meta = {
            "trial_number": None,
            "value": None,
            "params": None,
            "user_attrs": {"note": "No complete trial; using fallback safe config"},
        }

    best_cfg["epochs"] = args.final_epochs
    best_cfg["patience"] = args.final_patience
    best_cfg["max_train_batches"] = None
    best_cfg["max_val_batches"] = None
    best_cfg["out_dir"] = str(out_root / "best_final")

    with (out_root / "best_trial.json").open("w") as f:
        json.dump(
            best_meta,
            f,
            indent=2,
        )
    with (out_root / "best_config.json").open("w") as f:
        json.dump(best_cfg, f, indent=2)

    # Final longer run with the best discovered configuration.
    final_result = train_model(best_cfg)
    with (out_root / "final_result.json").open("w") as f:
        json.dump(final_result, f, indent=2)

    print("Autoresearch complete.")
    print(json.dumps({"best_trial": best_meta["trial_number"], "best_val_mse": best_meta["value"]}, indent=2))
    print(f"Final checkpoint: {final_result['checkpoint_path']}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optuna autoresearch for SpectralBridgeNet")
    parser.add_argument("--csv_path", type=str, default="spectral_graffiti_headley_recovered.csv")
    parser.add_argument("--out_dir", type=str, default="outputs/autoresearch")
    parser.add_argument("--device", type=str, default="mps", choices=["auto", "mps", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--search_epochs", type=int, default=35)
    parser.add_argument("--search_patience", type=int, default=10)
    parser.add_argument("--search_train_batches", type=int, default=40)
    parser.add_argument("--search_val_batches", type=int, default=8)
    parser.add_argument("--final_epochs", type=int, default=220)
    parser.add_argument("--final_patience", type=int, default=40)
    parser.add_argument("--max_params", type=int, default=5_000_000)
    return parser.parse_args()


if __name__ == "__main__":
    run_search(parse_args())
