"""
train_from_cache.py
======================
Fast Branch 1 baseline training using the CACHED 768-dim CLIP embeddings
produced by `clip_branch.py --cache`. Because CLIP's backbone is frozen,
its output is deterministic per image -- caching it once means every
subsequent training epoch skips the expensive 305M-parameter forward pass
entirely and only trains the lightweight (768 -> 512 -> 1) projection +
classifier head, which is dramatically faster and lets you iterate quickly.

Prerequisite:
    python clip_branch.py --cache --split train
    python clip_branch.py --cache --split validation

Usage:
    python train_from_cache.py --train-cache ../data/clip_embeddings/clip_train.npz \
                                --val-cache   ../data/clip_embeddings/clip_validation.npz
"""

from __future__ import annotations

import argparse
import logging
from typing import Dict

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

from clip_branch import CLIPBranchConfig, CachedSemanticDataset, build_projection_head_only

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_from_cache")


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
        semantic_token = self.projection(clip_embeds)     # [B, 512]
        logit = self.classifier_head(semantic_token).squeeze(-1)  # [B]
        return logit


# --------------------------------------------------------------------------- #
# Train / eval loop
# --------------------------------------------------------------------------- #
def run_epoch(model, loader, device, optimizer=None) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(mode=is_train)
    criterion = nn.BCEWithLogitsLoss()

    total_loss = 0.0
    all_preds, all_labels = [], []

    context = torch.enable_grad() if is_train else torch.no_grad()
    with context:
        for batch in loader:
            clip_embeds = batch["clip_embedding"].to(device)
            # label_a is assumed to be the real(0) / AI-generated(1) binary
            # label from the Defactify dataset -- confirm this mapping
            # against the dataset card before trusting the numbers below.
            labels = batch["label_a"].float().to(device)

            logits = model(clip_embeds)
            loss = criterion(logits, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)
            preds = (torch.sigmoid(logits) > 0.5).float()
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())

    avg_loss = total_loss / max(len(all_labels), 1)
    accuracy = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="binary", zero_division=0
    )
    return {
        "loss": avg_loss, "accuracy": accuracy,
        "precision": precision, "recall": recall, "f1": f1,
        "_preds": all_preds, "_labels": all_labels,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Branch 1 classifier from cached CLIP embeddings.")
    parser.add_argument("--train-cache", type=str, required=True)
    parser.add_argument("--val-cache", type=str, required=True)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Using device: %s", device)

    cfg = CLIPBranchConfig()

    train_dataset = CachedSemanticDataset(__import__("pathlib").Path(args.train_cache))
    val_dataset = CachedSemanticDataset(__import__("pathlib").Path(args.val_cache))
    clip_embed_dim = train_dataset.embeddings.shape[1]
    logger.info(
        "Loaded cache -> train: %d samples, val: %d samples, embedding dim: %d",
        len(train_dataset), len(val_dataset), clip_embed_dim,
    )

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    model = CachedCLIPClassifier(cfg, clip_embed_dim=clip_embed_dim).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info("Model built (no CLIP backbone in memory). Trainable parameters: %.3fM", n_params / 1e6)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_f1 = -1.0
    best_state = None
    best_cm = None  # To store the confusion matrix of the best model
    history = {"train_loss": [], "val_loss": [], "val_acc": [], "val_f1": []}

    # SINGLE TRAINING LOOP
    for epoch in range(1, args.epochs + 1):
        train_metrics = run_epoch(model, train_loader, device, optimizer)
        val_metrics = run_epoch(model, val_loader, device, optimizer=None)

        # Track history for plotting
        history["train_loss"].append(train_metrics["loss"])
        history["val_loss"].append(val_metrics["loss"])
        history["val_acc"].append(val_metrics["accuracy"])
        history["val_f1"].append(val_metrics["f1"])

        logger.info(
            "Epoch %d/%d | train_loss=%.4f acc=%.3f | val_loss=%.4f acc=%.3f prec=%.3f rec=%.3f f1=%.3f",
            epoch, args.epochs,
            train_metrics["loss"], train_metrics["accuracy"],
            val_metrics["loss"], val_metrics["accuracy"],
            val_metrics["precision"], val_metrics["recall"], val_metrics["f1"],
        )

        # Update best model and confusion matrix
        if val_metrics["f1"] > best_f1:
            best_f1 = val_metrics["f1"]
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            best_cm = confusion_matrix(val_metrics["_labels"], val_metrics["_preds"])
            logger.info("  New best val F1=%.3f | Confusion matrix [[TN,FP],[FN,TP]]:\n%s", best_f1, best_cm)

    # 1. Save checkpoint
    if best_state is not None:
        out_path = "../data/checkpoints/clip_branch_best.pt"
        __import__("pathlib").Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(best_state, out_path)
        logger.info("Saved best model (val F1=%.3f) to %s", best_f1, out_path)

    # 2. Save training metrics plot
    plot_training_results(history, save_path="data/clip_branch_metrics.png")

    # 3. Save confusion matrix image unconditionally if we have one
    if best_cm is not None:
        save_confusion_matrix(best_cm, save_path="data/clip_branch_cm.png")

    logger.info("Done. Check src/data/ for clip_branch_metrics.png and clip_branch_cm.png!")



def plot_training_results(history: dict, save_path: str = "training_metrics.png") -> None:
    epochs = range(1, len(history["val_f1"]) + 1)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot 1: Loss
    axes[0].plot(epochs, history["train_loss"], label="Train Loss", marker="o")
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", marker="o")
    axes[0].set_title("Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(True)
    
    # Plot 2: Metrics (Accuracy, Precision, Recall, F1)
    axes[1].plot(epochs, history["val_acc"], label="Validation Accuracy", marker="s")
    axes[1].plot(epochs, history["val_f1"], label="Validation F1 Score", marker="s")
    axes[1].set_title("Validation Performance")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].legend()
    axes[1].grid(True)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    print(f"Graph saved successfully to {save_path}")




def save_confusion_matrix(cm, save_path: str = "data/clip_branch_cm.png") -> None:
    """Plots and saves the confusion matrix as a high-resolution PNG image."""
    fig, ax = plt.subplots(figsize=(6, 6))
    
    # Create display with custom class labels
    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm, 
        display_labels=["Real", "AI-Generated"]
    )
    
    # Plot using a nice blue color map
    disp.plot(cmap=plt.cm.Blues, ax=ax, values_format="d", colorbar=False)
    
    plt.title("Branch 1: Confusion Matrix", fontsize=14, pad=12)
    plt.grid(False)  # Turn off background grid lines over the matrix
    
    # Save image
    __import__("pathlib").Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)  # Close figure to free memory
    logger.info("Saved confusion matrix plot to %s", save_path)


if __name__ == "__main__":
    main()
    
