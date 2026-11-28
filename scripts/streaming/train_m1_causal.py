"""
train_m1_causal.py (Phase B7 & B7b ablation)
Train M1 (CNN1DBinaryDS Variant B) across seeds 42, 43, 44 on data/processed_causal
using the exact same training recipe as train_cnn1d_binary_ds_kd.py (M0):
  - Default (--alpha 0.5): KD with 3 M1-Reg teachers -> checkpoints/cnn1d_binary_dsB_kd_causal_best_seed{S}.pt
  - Ablation (--alpha 1.0): Pure weighted CE (no filtfilt teacher) -> checkpoints/cnn1d_binary_dsB_nokd_causal_best_seed{S}.pt
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.data.binary_dataset import ECGBinaryDataset, make_binary_dataloader
from src.models.cnn1d_binary_ds import CNN1DBinaryDS, DS_VARIANTS
from train_cnn1d_binary_ds_kd import (
    CFG,
    augment_ecg_batch,
    compute_binary_metrics,
    load_teacher_ensemble,
    run_epoch_kd,
    set_seed,
)

CAUSAL_DATA_DIR = ROOT / "data" / "processed_causal"
CKPT_DIR = ROOT / "checkpoints"


def run_epoch_ce_only(
    student: nn.Module,
    loader,
    ce_criterion: nn.Module,
    optimizer,
    device: torch.device,
    is_train: bool,
):
    if is_train:
        student.train()
    else:
        student.eval()

    total_loss = 0.0
    all_probs_pos = []
    all_labels = []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for X, y in loader:
            X, y = X.to(device), y.to(device)
            if is_train:
                X = augment_ecg_batch(X)
                optimizer.zero_grad()

            logits_s = student(X)
            loss = ce_criterion(logits_s, y)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(y)
            probs = torch.softmax(logits_s.detach(), dim=1)[:, 1].cpu().numpy()
            all_probs_pos.append(probs)
            all_labels.append(y.cpu().numpy())

    n_samples = len(loader.dataset)
    y_true = np.concatenate(all_labels, axis=0)
    probs_pos = np.concatenate(all_probs_pos, axis=0)
    metrics = compute_binary_metrics(y_true, probs_pos, threshold=0.5)
    return {"loss": float(total_loss / n_samples), **metrics}


def train_seed_m1(seed: int, teachers, device: torch.device, epochs: int = 40, alpha: float = 0.5):
    set_seed(seed)
    variant = "B"
    use_kd = alpha < 1.0
    tag = "kd" if use_kd else "nokd"
    temperature = CFG["training"]["kd"]["temperature"]
    var_cfg = DS_VARIANTS[variant]

    print(f"\n{'='*76}")
    print(f"TRAINING M1 ({tag.upper()}, alpha={alpha}) | Variant {variant} | SEED = {seed} | DEVICE = {device}")
    print(f"{'='*76}", flush=True)

    train_loader = make_binary_dataloader(
        str(CAUSAL_DATA_DIR),
        "train",
        batch_size=CFG["training"]["batch_size"],
        add_channel_dim=True,
        shuffle=True,
    )
    val_loader = make_binary_dataloader(
        str(CAUSAL_DATA_DIR),
        "val",
        batch_size=256,
        add_channel_dim=True,
        shuffle=False,
    )

    train_ds: ECGBinaryDataset = train_loader.dataset
    class_weights = train_ds.get_binary_class_weights().to(device)

    student = CNN1DBinaryDS(variant=variant, num_classes=2).to(device)
    ce_criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(
        student.parameters(),
        lr=CFG["training"]["learning_rate"],
        weight_decay=CFG["training"]["weight_decay"],
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=epochs,
        eta_min=CFG["training"]["min_lr"],
    )

    best_val_auroc = -1.0
    best_epoch = -1

    history = {
        "model_tag": f"M1_causal_sos_{tag}",
        "variant": variant,
        "seed": seed,
        "data_dir": str(CAUSAL_DATA_DIR.relative_to(ROOT)).replace("\\", "/"),
        "kd_alpha": alpha,
        "kd_temperature": temperature if use_kd else None,
        "teacher_seeds": CFG["training"]["kd"]["teacher_seeds"] if use_kd else [],
        "class_weights": class_weights.cpu().tolist(),
        "epochs": [],
        "lr": [],
        "train_loss": [],
        "val_loss": [],
        "train_auroc": [],
        "val_auroc": [],
        "val_pr_auc": [],
        "val_recall_non_N": [],
        "val_specificity_N": [],
        "best_epoch": -1,
        "best_val_auroc": -1.0,
    }

    results_dir = ROOT / "results" / "streaming" / ("m1_causal" if use_kd else "m1_causal_nokd")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"cnn1d_binary_dsB_{tag}_causal_best_seed{seed}.pt"

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        current_lr = optimizer.param_groups[0]["lr"]
        if use_kd:
            tr = run_epoch_kd(
                student, teachers, train_loader, ce_criterion, optimizer, device, alpha, temperature, is_train=True
            )
            vl = run_epoch_kd(
                student, teachers, val_loader, ce_criterion, optimizer, device, alpha, temperature, is_train=False
            )
        else:
            tr = run_epoch_ce_only(student, train_loader, ce_criterion, optimizer, device, is_train=True)
            vl = run_epoch_ce_only(student, val_loader, ce_criterion, optimizer, device, is_train=False)
        scheduler.step()

        history["epochs"].append(epoch)
        history["lr"].append(current_lr)
        history["train_loss"].append(tr["loss"])
        history["val_loss"].append(vl["loss"])
        history["train_auroc"].append(tr["auroc"])
        history["val_auroc"].append(vl["auroc"])
        history["val_pr_auc"].append(vl["pr_auc"])
        history["val_recall_non_N"].append(vl["recall_non_N"])
        history["val_specificity_N"].append(vl["specificity_N"])

        is_best = vl["auroc"] > best_val_auroc
        if is_best:
            best_val_auroc = vl["auroc"]
            best_epoch = epoch
            history["best_epoch"] = best_epoch
            history["best_val_auroc"] = best_val_auroc

            torch.save(
                {
                    "epoch": epoch,
                    "seed": seed,
                    "variant": variant,
                    "kd_alpha": alpha,
                    "kd_temperature": temperature if use_kd else None,
                    "model_name": f"CNN1DBinaryDS_B_{tag.upper()}_CausalSOS",
                    "data_dir": "data/processed_causal",
                    "model_state_dict": student.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_auroc": best_val_auroc,
                    "val_metrics_at_0_5": vl,
                    "class_weights": class_weights.cpu().tolist(),
                    "variant_config": var_cfg,
                },
                ckpt_path,
            )

        if epoch == 1 or epoch % 5 == 0 or is_best:
            mark = " <-- [BEST]" if is_best else ""
            print(
                f"Ep {epoch:2d}/{epochs} (lr={current_lr:.5f}) | "
                f"TrAUC: {tr['auroc']:.4f} | VlAUC: {vl['auroc']:.4f} VlPR: {vl['pr_auc']:.4f} "
                f"Rec: {vl['recall_non_N']:.4f} Spec: {vl['specificity_N']:.4f}{mark}",
                flush=True,
            )

    elapsed = time.time() - t0
    with open(results_dir / f"history_seed{seed}.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(
        f"M1 ({tag}) Seed {seed} done in {elapsed:.1f}s | Best Ep={best_epoch} (Val AUROC={best_val_auroc:.4f}) -> {ckpt_path}",
        flush=True,
    )
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--alpha", type=float, default=0.5, help="1.0 disables KD teacher")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    teachers = load_teacher_ensemble(device) if args.alpha < 1.0 else None

    for seed in args.seeds:
        train_seed_m1(seed, teachers, device, epochs=args.epochs, alpha=args.alpha)


if __name__ == "__main__":
    main()
