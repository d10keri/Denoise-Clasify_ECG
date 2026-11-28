"""
train_m3_causal_rr.py (Pre-Phase C Step 2)
Train M3 = CNN1DBinaryDSRR (Variant B + 3 causal RR features via late fusion before Linear)
on data/processed_causal across seeds 42, 43, 44 (40 epochs) using pure weighted CE (alpha=1.0,
matching M1_noKD recipe: AdamW lr=1e-3, wd=1e-3, CosineAnnealingLR, waveform augmentation,
plus mild Gaussian jitter sigma=0.015 on RR features during training for detector-jitter robustness).

Saves checkpoints to: checkpoints/cnn1d_binary_dsB_rr_causal_best_seed{42,43,44}.pt
and histories to: results/streaming/m3_causal_rr/history_seed{42,43,44}.json.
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
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.models.cnn1d_binary_ds import DS_VARIANTS, count_bn_folded_params
from src.models.cnn1d_binary_ds_rr import CNN1DBinaryDSRR
from src.streaming.rr_features import compute_causal_rr_features
from train_cnn1d_binary_ds_kd import CFG, augment_ecg_batch, compute_binary_metrics, set_seed

CAUSAL_DATA_DIR = ROOT / "data" / "processed_causal"
CKPT_DIR = ROOT / "checkpoints"
RESULTS_DIR = ROOT / "results" / "streaming" / "m3_causal_rr"


class ECGBinaryRRDataset(Dataset):
    def __init__(self, data_dir: Path, split: str):
        d = np.load(data_dir / f"{split}.npz", allow_pickle=False)
        self.X = d["X"].astype(np.float32)
        self.y5 = d["y"].astype(np.int64)
        self.y_bin = (self.y5 > 0).astype(np.int64)
        self.RR = compute_causal_rr_features(d["record_ids"], d["beat_indices"])

    def __len__(self):
        return len(self.y_bin)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.X[idx]).unsqueeze(0)  # (1, 260)
        rr = torch.from_numpy(self.RR[idx])             # (3,)
        y = torch.tensor(self.y_bin[idx], dtype=torch.long)
        return x, rr, y

    def get_binary_class_weights(self) -> torch.Tensor:
        total = len(self.y_bin)
        n0 = int(np.sum(self.y_bin == 0))
        n1 = int(np.sum(self.y_bin == 1))
        return torch.tensor([total / (2.0 * max(n0, 1)), total / (2.0 * max(n1, 1))], dtype=torch.float32)


def run_epoch_rr(model, loader, criterion, optimizer, device, is_train: bool, rr_jitter_std: float = 0.015):
    model.train() if is_train else model.eval()
    total_loss = 0.0
    all_probs = []
    all_labels = []

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for X, RR, y in loader:
            X, RR, y = X.to(device), RR.to(device), y.to(device)
            if is_train:
                X = augment_ecg_batch(X)
                if rr_jitter_std > 0:
                    RR = RR + torch.randn_like(RR) * rr_jitter_std
                optimizer.zero_grad()

            logits = model(X, RR)
            loss = criterion(logits, y)
            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * len(y)
            all_probs.append(torch.softmax(logits.detach(), dim=1)[:, 1].cpu().numpy())
            all_labels.append(y.cpu().numpy())

    y_true = np.concatenate(all_labels, axis=0)
    probs = np.concatenate(all_probs, axis=0)
    metrics = compute_binary_metrics(y_true, probs, threshold=0.5)
    return {"loss": float(total_loss / len(loader.dataset)), **metrics}


def train_seed_m3(seed: int, device: torch.device, epochs: int = 40, rr_jitter_std: float = 0.015):
    set_seed(seed)
    variant = "B"
    var_cfg = DS_VARIANTS[variant]

    print(f"\n{'='*76}")
    print(f"TRAINING M3 (Causal SOS + 3 Causal RR Features) | SEED = {seed} | DEVICE = {device}")
    print(f"{'='*76}", flush=True)

    train_ds = ECGBinaryRRDataset(CAUSAL_DATA_DIR, "train")
    val_ds = ECGBinaryRRDataset(CAUSAL_DATA_DIR, "val")

    train_loader = DataLoader(
        train_ds, batch_size=CFG["training"]["batch_size"], shuffle=True, pin_memory=torch.cuda.is_available()
    )
    val_loader = DataLoader(
        val_ds, batch_size=256, shuffle=False, pin_memory=torch.cuda.is_available()
    )

    class_weights = train_ds.get_binary_class_weights().to(device)
    model = CNN1DBinaryDSRR(variant=variant, num_classes=2, rr_dim=3).to(device)
    if seed == 42:
        print(f"M3 MCU Fused Params: {count_bn_folded_params(model):,} (+6 over M2-B)", flush=True)

    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(
        model.parameters(),
        lr=CFG["training"]["learning_rate"],
        weight_decay=CFG["training"]["weight_decay"],
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs, eta_min=CFG["training"]["min_lr"]
    )

    best_val_auroc = -1.0
    best_epoch = -1
    history = {
        "model_tag": "M3_causal_sos_rr",
        "variant": variant,
        "seed": seed,
        "rr_dim": 3,
        "rr_jitter_std": rr_jitter_std,
        "epochs": [],
        "train_auroc": [],
        "val_auroc": [],
        "val_pr_auc": [],
        "best_epoch": -1,
        "best_val_auroc": -1.0,
    }

    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = CKPT_DIR / f"cnn1d_binary_dsB_rr_causal_best_seed{seed}.pt"

    t0 = time.time()
    for epoch in range(1, epochs + 1):
        lr = optimizer.param_groups[0]["lr"]
        tr = run_epoch_rr(model, train_loader, criterion, optimizer, device, is_train=True, rr_jitter_std=rr_jitter_std)
        vl = run_epoch_rr(model, val_loader, criterion, optimizer, device, is_train=False, rr_jitter_std=0.0)
        scheduler.step()

        history["epochs"].append(epoch)
        history["train_auroc"].append(tr["auroc"])
        history["val_auroc"].append(vl["auroc"])
        history["val_pr_auc"].append(vl["pr_auc"])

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
                    "rr_dim": 3,
                    "model_name": "CNN1DBinaryDSRR_B_CausalSOS",
                    "data_dir": "data/processed_causal",
                    "model_state_dict": model.state_dict(),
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
                f"Ep {epoch:2d}/{epochs} (lr={lr:.5f}) | TrAUC: {tr['auroc']:.4f} | "
                f"VlAUC: {vl['auroc']:.4f} VlPR: {vl['pr_auc']:.4f} "
                f"Rec: {vl['recall_non_N']:.4f} Spec: {vl['specificity_N']:.4f}{mark}",
                flush=True,
            )

    elapsed = time.time() - t0
    with open(RESULTS_DIR / f"history_seed{seed}.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    print(
        f"M3 Seed {seed} done in {elapsed:.1f}s | Best Ep={best_epoch} (Val AUROC={best_val_auroc:.4f}) -> {ckpt_path}",
        flush=True,
    )
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--rr-jitter", type=float, default=0.015)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for seed in args.seeds:
        train_seed_m3(seed, device, epochs=args.epochs, rr_jitter_std=args.rr_jitter)


if __name__ == "__main__":
    main()
