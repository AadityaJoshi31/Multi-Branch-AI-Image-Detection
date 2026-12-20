"""
train_from_cache.py  (patched)
================================
Fast Branch 1 baseline training on the CACHED 768-dim CLIP embeddings
produced by `clip_branch.py --cache-all`. CLIP's backbone is frozen, so its
output is deterministic per image; caching it once means every training run
only trains the small (768 -> 512 -> 1) projection + classifier head.

What changed versus the previous version
----------------------------------------
* Metrics that are honest under class imbalance. The validation/test splits
  are ~83% AI, so accuracy and AI-class F1 flatter the model. Every
  evaluation now also reports real-class recall, balanced accuracy and AUROC.
* Best epoch is chosen on VALIDATION (default: AUROC), and the final numbers
  are reported from that checkpoint. The TEST split is evaluated only if you
  pass --test-cache, exactly once, at the end. Leave it off while you are
  still comparing designs, so the test set stays untouched.
* --balance-method {none, pos_weight, sampler} so the same script can train
  on the balanced cache (use `none`) or on the originals-only cache from
  analyze_augmented_pairs.py --export (use `sampler` or `pos_weight`).
* --holdout-generator N (1..5): trains WITHOUT generator N and also reports
  performance on real images + generator N only (never seen in training).
  Generator ids come from Defactify's Label_B:
      1=SD 2.1  2=SDXL  3=SD3  4=DALL-E 3  5=Midjourney v6
* --tag NAME appends _NAME to every output file, so ablation runs don't
  overwrite each other's plots/checkpoints. Everything goes under --out-dir.
* AdamW with weight decay and early stopping (--patience), since validation
  loss was rising while training loss approached zero.

Typical runs (from the src/ folder):
    # A) balanced (augmented) cache
    python train_from_cache.py --train-cache data/clip_embeddings/clip_train.npz \
        --val-cache data/clip_embeddings/clip_validation.npz --tag balanced_aug

    # B) originals only, natural 1:5 ratio, balanced by sampling instead
    python train_from_cache.py --train-cache data/pair_analysis/clip_train_originals.npz \
        --val-cache data/clip_embeddings/clip_validation.npz --balance-method sampler --tag originals_sampler

    # C) generalization: hold out Midjourney
    python train_from_cache.py --train-cache data/clip_embeddings/clip_train.npz \
        --val-cache data/clip_embeddings/clip_validation.npz --holdout-generator 5 --tag balanced_aug_holdout_mj
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")  # we only ever save figures to disk
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler

from clip_branch import CLIPBranchConfig, CachedSemanticDataset, build_projection_head_only

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_from_cache")

GENERATOR_NAMES = {1: "SD2.1", 2: "SDXL", 3: "SD3", 4: "DALL-E3", 5: "Midjourney-v6"}


# --------------------------------------------------------------------------- #
# Model: projection head (768 -> 512, trainable) + binary classifier head
# --------------------------------------------------------------------------- #
class CachedCLIPClassifier(nn.Module):
    """Operates entirely on cached 768-dim CLIP embeddings -- never touches
    the CLIP backbone. Only the projection head and classifier head exist
    in memory, so this trains fast even on CPU."""

    def __init__(self, cfg: CLIPBranchConfig, clip_embed_dim: int = 768):
        super().__init__()
        self.projection = build_projection_head_only(cfg, clip_embed_dim=clip_embed_dim)
        self.classifier_head = nn.Sequential(
            nn.Linear(cfg.output_dim, 128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 1),  # raw logit
        )

    def forward(self, clip_embeds: torch.Tensor) -> torch.Tensor:
        semantic_token = self.projection(clip_embeds)             # [B, 512]
        logit = self.classifier_head(semantic_token).squeeze(-1)  # [B]
        return logit


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def compute_metrics(labels, probs, threshold: float = 0.5) -> Dict:
    """label 0 = real, 1 = AI-generated. 'ai_*' metrics treat AI as the
    positive class; 'real_*' metrics treat real as the positive class."""
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs, dtype=float)
    preds = (probs > threshold).astype(int)

    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    real_recall = tn / max(tn + fp, 1)
    ai_recall = tp / max(tp + fn, 1)
    real_precision = tn / max(tn + fn, 1)
    ai_precision, _, ai_f1, _ = precision_recall_fscore_support(
        labels, preds, average="binary", zero_division=0
    )
    try:
        auroc = float(roc_auc_score(labels, probs))
    except ValueError:  # only one class present
        auroc = float("nan")

    return {
        "n": int(len(labels)),
        "accuracy": float((tn + tp) / max(len(labels), 1)),
        "balanced_accuracy": float((real_recall + ai_recall) / 2),
        "real_recall": float(real_recall),
        "real_precision": float(real_precision),
        "ai_recall": float(ai_recall),
        "ai_precision": float(ai_precision),
        "ai_f1": float(ai_f1),
        "auroc": auroc,
        "cm": cm,
    }


# --------------------------------------------------------------------------- #
# Train / eval loops
# --------------------------------------------------------------------------- #
def run_epoch(model, loader, device, criterion, optimizer=None) -> Dict:
    is_train = optimizer is not None
    model.train(mode=is_train)

    total_loss = 0.0
    all_probs, all_labels = [], []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch in loader:
            clip_embeds = batch["clip_embedding"].to(device)
            # label_a: 0 = real, 1 = AI-generated (Defactify Label_A)
            labels = batch["label_a"].float().to(device)

            logits = model(clip_embeds)
            loss = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            all_probs.extend(torch.sigmoid(logits).detach().cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    metrics = compute_metrics(all_labels, all_probs)
    metrics["loss"] = total_loss / max(len(all_labels), 1)
    return metrics


def make_subset(dataset: CachedSemanticDataset, mask: np.ndarray) -> Subset:
    return Subset(dataset, np.where(mask)[0].tolist())


def build_train_loader(subset: Subset, labels: np.ndarray, method: str, batch_size: int) -> DataLoader:
    if method == "sampler":
        counts = np.bincount(labels, minlength=2)
        class_weights = 1.0 / np.clip(counts, 1, None)
        sample_weights = class_weights[labels]
        logger.info("WeightedRandomSampler: class counts=%s -> per-class weights=%s",
                    counts.tolist(), class_weights.tolist())
        sampler = WeightedRandomSampler(
            torch.from_numpy(sample_weights).double(), num_samples=len(labels), replacement=True
        )
        return DataLoader(subset, batch_size=batch_size, sampler=sampler)
    return DataLoader(subset, batch_size=batch_size, shuffle=True)


def build_criterion(labels: np.ndarray, method: str, device) -> nn.Module:
    if method == "pos_weight":
        n_pos = int((labels == 1).sum())   # AI
        n_neg = int((labels == 0).sum())   # real
        weight = n_neg / max(n_pos, 1)
        logger.info("pos_weight (AI class) = real/AI = %d/%d = %.3f", n_neg, n_pos, weight)
        return nn.BCEWithLogitsLoss(pos_weight=torch.tensor(weight, device=device))
    return nn.BCEWithLogitsLoss()


# --------------------------------------------------------------------------- #
# Plotting / saving helpers
# --------------------------------------------------------------------------- #
def plot_training_results(history: dict, save_path: str) -> None:
    epochs = range(1, len(history["val_auroc"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", marker="o")
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", marker="o")
    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)

    axes[1].plot(epochs, history["val_auroc"], label="Val AUROC", marker="s")
    axes[1].plot(epochs, history["val_bal_acc"], label="Val Balanced Accuracy", marker="s")
    axes[1].plot(epochs, history["val_real_recall"], label="Val Real-class Recall", marker="s")
    axes[1].plot(epochs, history["val_acc"], label="Val Accuracy (inflated by AI majority)",
                 marker="s", linestyle="--", alpha=0.6)
    axes[1].set_title("Validation Performance")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend(fontsize=8)
    axes[1].grid(True)

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close(fig)
    logger.info("Saved training curves to %s", save_path)


def save_confusion_matrix(cm, save_path: str, title: str = "Branch 1: Confusion Matrix") -> None:
    fig, ax = plt.subplots(figsize=(6, 6))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Real", "AI-Generated"])
    disp.plot(cmap=plt.cm.Blues, ax=ax, values_format="d", colorbar=False)
    plt.title(title, fontsize=12, pad=12)
    plt.grid(False)
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    logger.info("Saved confusion matrix to %s", save_path)


def log_metrics(name: str, m: Dict) -> None:
    logger.info(
        "%-34s n=%-6d acc=%.4f | BAL-ACC=%.4f | real_recall=%.4f real_prec=%.4f | "
        "ai_recall=%.4f ai_prec=%.4f ai_f1=%.4f | AUROC=%.4f",
        name, m["n"], m["accuracy"], m["balanced_accuracy"], m["real_recall"], m["real_precision"],
        m["ai_recall"], m["ai_precision"], m["ai_f1"], m["auroc"],
    )


def jsonable(m: Dict) -> Dict:
    out = {}
    for k, v in m.items():
        if k == "cm":
            out[k] = np.asarray(v).tolist()
        elif isinstance(v, float) and np.isnan(v):
            out[k] = None
        else:
            out[k] = v
    return out


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train Branch 1 classifier from cached CLIP embeddings.")
    p.add_argument("--train-cache", type=str, required=True)
    p.add_argument("--val-cache", type=str, required=True)
    p.add_argument("--test-cache", type=str, default=None,
                   help="Optional. Evaluated ONCE at the end with the best checkpoint. Leave unset while still comparing designs.")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--patience", type=int, default=8, help="Early-stopping patience in epochs (0 disables).")
    p.add_argument("--select-metric", type=str, default="auroc",
                   choices=["auroc", "balanced_accuracy", "real_recall", "ai_f1"],
                   help="Validation metric used to pick the best epoch.")
    p.add_argument("--balance-method", type=str, default="none", choices=["none", "pos_weight", "sampler"],
                   help="Use 'none' for the already-balanced cache; 'sampler'/'pos_weight' for the originals-only cache.")
    p.add_argument("--holdout-generator", type=int, default=None, choices=[1, 2, 3, 4, 5],
                   help="Exclude this Label_B generator from training/selection and evaluate on real + that generator only.")
    p.add_argument("--tag", type=str, default="", help="Suffix for all output files, e.g. balanced_aug.")
    p.add_argument("--out-dir", type=str, default="data", help="Where plots, checkpoints and results.json are written.")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    suffix = f"_{args.tag}" if args.tag else ""
    out_dir = Path(args.out_dir)
    logger.info("Using device: %s | balance=%s | holdout=%s | tag='%s'",
                device, args.balance_method, args.holdout_generator, args.tag)

    cfg = CLIPBranchConfig()

    train_ds = CachedSemanticDataset(Path(args.train_cache))
    val_ds = CachedSemanticDataset(Path(args.val_cache))
    test_ds = CachedSemanticDataset(Path(args.test_cache)) if args.test_cache else None
    clip_embed_dim = train_ds.embeddings.shape[1]

    # ---- Optional generator holdout (uses Label_B already stored in the cache) ----
    g = args.holdout_generator
    train_mask = np.ones(len(train_ds), dtype=bool)
    val_sel_mask = np.ones(len(val_ds), dtype=bool)
    if g is not None:
        train_mask = train_ds.labels_b.numpy() != g
        val_sel_mask = val_ds.labels_b.numpy() != g   # epoch selection never sees the held-out generator
        logger.info("HOLDOUT: excluding generator %d (%s) from training and epoch selection.", g, GENERATOR_NAMES[g])

    train_subset = make_subset(train_ds, train_mask)
    train_labels = train_ds.labels_a.numpy()[train_mask]
    val_sel_subset = make_subset(val_ds, val_sel_mask)

    logger.info("Train rows used: %d (real=%d, AI=%d, ratio 1:%.2f) | selection-val rows: %d | embedding dim: %d",
                len(train_labels), int((train_labels == 0).sum()), int((train_labels == 1).sum()),
                (train_labels == 1).sum() / max((train_labels == 0).sum(), 1), len(val_sel_subset), clip_embed_dim)

    train_loader = build_train_loader(train_subset, train_labels, args.balance_method, args.batch_size)
    val_loader = DataLoader(val_sel_subset, batch_size=args.batch_size, shuffle=False)
    criterion = build_criterion(train_labels, args.balance_method, device)
    eval_criterion = nn.BCEWithLogitsLoss()

    model = CachedCLIPClassifier(cfg, clip_embed_dim=clip_embed_dim).to(device)
    logger.info("Model built (no CLIP backbone in memory). Parameters: %.3fM",
                sum(p.numel() for p in model.parameters()) / 1e6)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    history = {k: [] for k in ["train_loss", "val_loss", "val_acc", "val_bal_acc", "val_auroc", "val_real_recall"]}
    best_score, best_state, best_epoch, bad_epochs = -1.0, None, 0, 0

    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, device, criterion, optimizer)
        va = run_epoch(model, val_loader, device, eval_criterion)

        history["train_loss"].append(tr["loss"])
        history["val_loss"].append(va["loss"])
        history["val_acc"].append(va["accuracy"])
        history["val_bal_acc"].append(va["balanced_accuracy"])
        history["val_auroc"].append(va["auroc"])
        history["val_real_recall"].append(va["real_recall"])

        logger.info(
            "Epoch %d/%d | train_loss=%.4f | val_loss=%.4f acc=%.4f bal_acc=%.4f real_recall=%.4f auroc=%.4f",
            epoch, args.epochs, tr["loss"], va["loss"], va["accuracy"], va["balanced_accuracy"],
            va["real_recall"], va["auroc"],
        )

        score = va[args.select_metric]
        if np.isnan(score):
            score = -1.0
        if score > best_score:
            best_score, best_epoch, bad_epochs = score, epoch, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
            if args.patience and bad_epochs >= args.patience:
                logger.info("Early stopping: no %s improvement for %d epochs.", args.select_metric, args.patience)
                break

    # ---- Restore best checkpoint and save ----
    model.load_state_dict(best_state)
    ckpt_path = out_dir / "checkpoints" / f"clip_branch_best{suffix}.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, ckpt_path)
    logger.info("Best epoch: %d (%s=%.4f). Saved checkpoint to %s", best_epoch, args.select_metric, best_score, ckpt_path)

    plot_training_results(history, str(out_dir / f"clip_branch_metrics{suffix}.png"))

    # ---- Final evaluations with the best checkpoint ----
    results: Dict[str, Dict] = {}

    def evaluate(name: str, dataset: CachedSemanticDataset, mask: Optional[np.ndarray], cm_file: Optional[str]) -> None:
        subset = make_subset(dataset, mask) if mask is not None else dataset
        if len(subset) == 0:
            logger.warning("%s: no rows selected, skipping.", name)
            return
        m = run_epoch(model, DataLoader(subset, batch_size=args.batch_size, shuffle=False), device, eval_criterion)
        results[name] = m
        log_metrics(name, m)
        if cm_file:
            save_confusion_matrix(m["cm"], str(out_dir / f"{cm_file}{suffix}.png"), title=f"{name}")

    logger.info("=" * 100)
    logger.info("FINAL RESULTS (best checkpoint, epoch %d)", best_epoch)
    logger.info("=" * 100)
    evaluate("validation (selection set)", val_ds, val_sel_mask if g is not None else None, "clip_branch_cm")

    if g is not None:
        hold_val = np.isin(val_ds.labels_b.numpy(), [0, g])
        evaluate(f"validation HELD-OUT {GENERATOR_NAMES[g]} + real", val_ds, hold_val, "clip_branch_cm_holdout_val")

    if test_ds is not None:
        logger.info("Evaluating the TEST split now (one time only -- do not tune on these numbers).")
        evaluate("TEST (all generators)" if g is None else "TEST (seen generators + real)",
                 test_ds, None if g is None else (test_ds.labels_b.numpy() != g), "clip_branch_cm_test")
        if g is not None:
            hold_test = np.isin(test_ds.labels_b.numpy(), [0, g])
            evaluate(f"TEST HELD-OUT {GENERATOR_NAMES[g]} + real", test_ds, hold_test, "clip_branch_cm_holdout_test")
    else:
        logger.info("No --test-cache given: test split left untouched (recommended until the design is final).")

    out_json = out_dir / f"results{suffix}.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as f:
        json.dump({"args": vars(args), "best_epoch": best_epoch,
                   "results": {k: jsonable(v) for k, v in results.items()}}, f, indent=2)
    logger.info("Saved metrics to %s", out_json)
    logger.info("Done. Outputs are in %s", out_dir.resolve())


if __name__ == "__main__":
    main()