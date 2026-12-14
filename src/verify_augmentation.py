"""
verify_augmentation.py
========================
Checks whether the appearance-based balancing augmentation in clip_branch.py
actually produced genuinely diverse embeddings, or just near-duplicates
(the same failure mode the earlier geometric augmentation had).

Core idea: the VALIDATION cache is guaranteed 100% natural and untouched
(clip_branch.py never augments/balances validation or test). So the
nearest-neighbor similarity distribution among validation's real-class
embeddings tells you exactly what "healthy natural photo diversity" looks
like for this dataset. Compare that against the same distribution computed
on TRAIN's real-class embeddings (which include your augmented copies):

    - If train's distribution looks similar to validation's -> augmentation
      is adding genuine diversity, blending in with natural variation.
    - If train's distribution has a cluster near similarity=1.0 that
      validation doesn't have -> augmentation is still producing
      near-duplicates, same problem as before.

Also re-confirms the exact class balance landed correctly, and re-runs the
cross-split (train vs val) duplicate check as a basic sanity gate.

Usage:
    python verify_augmentation.py --train-cache ../data/clip_embeddings/clip_train.npz \
                                   --val-cache   ../data/clip_embeddings/clip_validation.npz
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict, Tuple

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("verify_augmentation")


# --------------------------------------------------------------------------- #
# Helper: nearest-neighbor cosine similarity distribution within a set
# --------------------------------------------------------------------------- #
def nearest_neighbor_similarities(embeddings: np.ndarray, sample_cap: int = 3000, seed: int = 0) -> np.ndarray:
    if len(embeddings) > sample_cap:
        idx = np.random.default_rng(seed).choice(len(embeddings), size=sample_cap, replace=False)
        embeddings = embeddings[idx]

    normed = embeddings / np.clip(np.linalg.norm(embeddings, axis=1, keepdims=True), 1e-8, None)
    sims = normed @ normed.T
    np.fill_diagonal(sims, -1.0)
    return sims.max(axis=1)  # each point's similarity to its single closest neighbor


def summarize(sims: np.ndarray) -> Dict[str, float]:
    return {
        "mean": float(sims.mean()),
        "median": float(np.median(sims)),
        "p90": float(np.percentile(sims, 90)),
        "p99": float(np.percentile(sims, 99)),
        "frac_above_0.98": float((sims > 0.98).mean()),
        "frac_above_0.999": float((sims > 0.999).mean()),
    }


# --------------------------------------------------------------------------- #
# Plot: class balance bar chart (train vs val)
# --------------------------------------------------------------------------- #
def plot_class_balance(train_labels: np.ndarray, val_labels: np.ndarray, output_dir: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)

    counts = {
        "Train": [int((train_labels == 0).sum()), int((train_labels == 1).sum())],
        "Validation": [int((val_labels == 0).sum()), int((val_labels == 1).sum())],
    }

    fig, ax = plt.subplots(figsize=(6, 5))
    x = np.arange(2)
    width = 0.35
    ax.bar(x - width / 2, counts["Train"], width, label="Train")
    ax.bar(x + width / 2, counts["Validation"], width, label="Validation")
    ax.set_xticks(x)
    ax.set_xticklabels(["Real", "AI-Generated"])
    ax.set_ylabel("Sample count")
    ax.set_title("Class balance: Train (balanced) vs Validation (natural)")
    for i, v in enumerate(counts["Train"]):
        ax.text(i - width / 2, v, str(v), ha="center", va="bottom", fontsize=9)
    for i, v in enumerate(counts["Validation"]):
        ax.text(i + width / 2, v, str(v), ha="center", va="bottom", fontsize=9)
    ax.legend()
    fig.tight_layout()
    out_path = output_dir / "class_balance.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Saved class balance chart -> %s", out_path)


# --------------------------------------------------------------------------- #
# Check A: class balance actually landed as expected
# --------------------------------------------------------------------------- #
def check_class_balance(train_labels: np.ndarray, val_labels: np.ndarray) -> None:
    logger.info("-" * 60)
    logger.info("CHECK A: Class balance")
    logger.info("-" * 60)
    n_real_train = int((train_labels == 0).sum())
    n_ai_train = int((train_labels == 1).sum())
    n_real_val = int((val_labels == 0).sum())
    n_ai_val = int((val_labels == 1).sum())

    logger.info("Train -> real: %d, AI: %d (ratio 1:%.3f)", n_real_train, n_ai_train, n_ai_train / max(n_real_train, 1))
    logger.info("Val   -> real: %d, AI: %d (ratio 1:%.3f, should be the NATURAL unbalanced ratio)", n_real_val, n_ai_val, n_ai_val / max(n_real_val, 1))

    if abs(n_real_train - n_ai_train) > max(2, 0.01 * n_ai_train):
        logger.warning("Train split is NOT exactly balanced (expected ~1:1). Check clip_branch.py balancing logic.")
    else:
        logger.info("Train split balance looks correct (~1:1).")


# --------------------------------------------------------------------------- #
# Check B: is train's real-class spread comparable to validation's natural spread?
# --------------------------------------------------------------------------- #
def check_augmentation_diversity(
    train_embeds: np.ndarray, train_labels: np.ndarray,
    val_embeds: np.ndarray, val_labels: np.ndarray,
    output_dir: Path,
) -> Dict:
    logger.info("-" * 60)
    logger.info("CHECK B: Train (augmented) vs Validation (natural) real-class embedding spread")
    logger.info("-" * 60)

    train_real = train_embeds[train_labels == 0]
    val_real = val_embeds[val_labels == 0]

    train_sims = nearest_neighbor_similarities(train_real)
    val_sims = nearest_neighbor_similarities(val_real)

    train_stats = summarize(train_sims)
    val_stats = summarize(val_sims)

    logger.info("TRAIN real-class (n=%d, includes augmented copies): %s", len(train_real), train_stats)
    logger.info("VAL   real-class (n=%d, natural baseline):          %s", len(val_real), val_stats)

    mean_gap = train_stats["mean"] - val_stats["mean"]
    extreme_gap = train_stats["frac_above_0.999"] - val_stats["frac_above_0.999"]

    logger.info(
        "Mean similarity gap (train - val): %.4f | Near-duplicate (>0.999) fraction gap: %.4f",
        mean_gap, extreme_gap,
    )

    if extreme_gap > 0.05:
        logger.warning(
            "LIKELY STILL NEAR-DUPLICATES: train has %.1f%% more near-identical pairs "
            "(similarity > 0.999) than validation's natural baseline. The augmentation "
            "may still be producing embeddings too similar to their source images.",
            extreme_gap * 100,
        )
    elif mean_gap > 0.05:
        logger.warning(
            "MODERATE CONCERN: train's real-class embeddings are somewhat more "
            "clustered than validation's natural spread (mean similarity %.4f higher). "
            "Not necessarily broken, but worth a closer look.", mean_gap,
        )
    else:
        logger.info(
            "GOOD SIGN: train's real-class embedding spread closely matches validation's "
            "natural baseline. The appearance augmentation appears to be producing "
            "genuinely diverse embeddings, not near-duplicates."
        )

    # Plot histogram overlay -- two panels: full range, and zoomed near 1.0
    # (where near-duplicates would show up but might be hard to see on a
    # full 0-1 axis if most mass sits in a narrow middle range).
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        output_dir.mkdir(parents=True, exist_ok=True)
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

        data_min = min(train_sims.min(), val_sims.min())
        bins_full = np.linspace(data_min, 1.0, 60)
        ax1.hist(val_sims, bins=bins_full, alpha=0.6, label="Validation (natural, untouched)", density=True)
        ax1.hist(train_sims, bins=bins_full, alpha=0.6, label="Train (includes augmented copies)", density=True)
        ax1.set_xlabel("Nearest-neighbor cosine similarity")
        ax1.set_ylabel("Density")
        ax1.set_title("Full range")
        ax1.legend()

        bins_zoom = np.linspace(0.9, 1.0, 60)
        val_in_zoom = val_sims[val_sims >= 0.9]
        train_in_zoom = train_sims[train_sims >= 0.9]
        if len(val_in_zoom) == 0 and len(train_in_zoom) == 0:
            ax2.text(
                0.5, 0.5, "No samples with similarity >= 0.90\n(zero near-duplicates in either set -- good sign)",
                ha="center", va="center", transform=ax2.transAxes, fontsize=11, color="darkgreen",
            )
            ax2.set_xlim(0.9, 1.0)
        else:
            if len(val_in_zoom) > 0:
                ax2.hist(val_in_zoom, bins=bins_zoom, alpha=0.6, label="Validation", density=True)
            if len(train_in_zoom) > 0:
                ax2.hist(train_in_zoom, bins=bins_zoom, alpha=0.6, label="Train", density=True)
            ax2.axvline(0.98, color="red", linestyle="--", linewidth=1, label="0.98 threshold")
            ax2.legend()
        ax2.set_xlabel("Nearest-neighbor cosine similarity")
        ax2.set_title("Zoomed: 0.90 - 1.00 (where near-duplicates would appear)")

        fig.suptitle("Real-class embedding nearest-neighbor similarity: Train vs Validation")
        fig.tight_layout()
        out_path = output_dir / "augmentation_diversity_comparison.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        logger.info("Saved comparison histogram -> %s", out_path)
    except ImportError:
        logger.info("matplotlib not available -- skipping histogram plot.")

    return {"train_stats": train_stats, "val_stats": val_stats, "mean_gap": mean_gap, "extreme_gap": extreme_gap}


# --------------------------------------------------------------------------- #
# Check C: cross-split (train vs val) duplicate sanity gate
# --------------------------------------------------------------------------- #
def check_cross_split_duplicates(
    train_embeds: np.ndarray, val_embeds: np.ndarray, output_dir: Path, threshold: float = 0.999
) -> np.ndarray:
    logger.info("-" * 60)
    logger.info("CHECK C: Cross-split (train vs val) duplicate sanity gate")
    logger.info("-" * 60)

    train_norm = train_embeds / np.clip(np.linalg.norm(train_embeds, axis=1, keepdims=True), 1e-8, None)
    val_norm = val_embeds / np.clip(np.linalg.norm(val_embeds, axis=1, keepdims=True), 1e-8, None)

    chunk = 500
    max_sims = np.zeros(len(val_norm))
    for start in range(0, len(val_norm), chunk):
        end = min(start + chunk, len(val_norm))
        sims = val_norm[start:end] @ train_norm.T
        max_sims[start:end] = sims.max(axis=1)

    n_flagged = int((max_sims > threshold).sum())
    logger.info("Max cross-split similarity: %.5f | flagged val samples: %d / %d", max_sims.max(), n_flagged, len(val_norm))
    if n_flagged > 0:
        logger.warning(
            "%d / %d (%.2f%%) validation samples have a near-identical train counterpart. "
            "At this scale (%d x %d comparisons) a small handful can be coincidental -- "
            "see the plotted distribution to judge whether this looks like a spike or just "
            "long-tail noise.", n_flagged, len(val_norm), 100 * n_flagged / len(val_norm),
            len(val_norm), len(train_embeds),
        )
    else:
        logger.info("No cross-split duplicates found.")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        output_dir.mkdir(parents=True, exist_ok=True)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(max_sims, bins=60, color="steelblue", edgecolor="white")
        ax.axvline(threshold, color="red", linestyle="--", label=f"Flag threshold ({threshold})")
        ax.set_xlabel("Each validation sample's similarity to its closest train sample")
        ax.set_ylabel("Count")
        ax.set_yscale("log")
        ax.set_title(f"Cross-split similarity distribution ({n_flagged} flagged / {len(val_norm)} total)")
        ax.legend()
        fig.tight_layout()
        out_path = output_dir / "cross_split_similarity_distribution.png"
        fig.savefig(out_path, dpi=150)
        plt.close(fig)
        logger.info("Saved cross-split similarity distribution -> %s", out_path)
    except ImportError:
        pass

    return max_sims


# --------------------------------------------------------------------------- #
# Plot: PCA scatter of train-real, train-AI, val-real, val-AI
# --------------------------------------------------------------------------- #
def plot_pca_scatter(
    train_embeds: np.ndarray, train_labels: np.ndarray,
    val_embeds: np.ndarray, val_labels: np.ndarray,
    output_dir: Path, sample_per_group: int = 500, seed: int = 0,
) -> None:
    from sklearn.decomposition import PCA
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)

    def subsample(embeds, mask, n):
        idx = np.where(mask)[0]
        if len(idx) > n:
            idx = rng.choice(idx, size=n, replace=False)
        return embeds[idx]

    train_real = subsample(train_embeds, train_labels == 0, sample_per_group)
    train_ai = subsample(train_embeds, train_labels == 1, sample_per_group)
    val_real = subsample(val_embeds, val_labels == 0, sample_per_group)
    val_ai = subsample(val_embeds, val_labels == 1, sample_per_group)

    all_embeds = np.vstack([train_real, train_ai, val_real, val_ai])
    groups = (
        ["Train - Real (incl. augmented)"] * len(train_real)
        + ["Train - AI"] * len(train_ai)
        + ["Val - Real (natural)"] * len(val_real)
        + ["Val - AI"] * len(val_ai)
    )

    pca = PCA(n_components=2, random_state=seed)
    coords = pca.fit_transform(all_embeds)
    explained = pca.explained_variance_ratio_.sum()

    output_dir.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 7))
    colors = {
        "Train - Real (incl. augmented)": "#1f77b4",
        "Train - AI": "#ff7f0e",
        "Val - Real (natural)": "#2ca02c",
        "Val - AI": "#d62728",
    }
    groups_arr = np.array(groups)
    for label, color in colors.items():
        mask = groups_arr == label
        ax.scatter(coords[mask, 0], coords[mask, 1], s=10, alpha=0.5, label=label, color=color)

    ax.set_title(f"PCA of CLIP embeddings (explained variance: {explained:.1%})")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(markerscale=2)
    fig.tight_layout()
    out_path = output_dir / "pca_scatter_all_groups.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    logger.info("Saved PCA scatter -> %s", out_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify augmentation quality using validation as a natural baseline.")
    parser.add_argument("--train-cache", type=str, required=True)
    parser.add_argument("--val-cache", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="data/augmentation_verification")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    train_data = np.load(args.train_cache)
    val_data = np.load(args.val_cache)
    output_dir = Path(args.output_dir)

    plot_class_balance(train_data["label_a"], val_data["label_a"], output_dir)
    check_class_balance(train_data["label_a"], val_data["label_a"])
    check_augmentation_diversity(
        train_data["embeddings"], train_data["label_a"],
        val_data["embeddings"], val_data["label_a"],
        output_dir,
    )
    check_cross_split_duplicates(train_data["embeddings"], val_data["embeddings"], output_dir)
    plot_pca_scatter(
        train_data["embeddings"], train_data["label_a"],
        val_data["embeddings"], val_data["label_a"],
        output_dir,
    )

    logger.info("=" * 60)
    logger.info("Verification complete. Plots saved to: %s", output_dir.resolve())
    logger.info("Review warnings above, and open the PNGs to inspect visually.")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()