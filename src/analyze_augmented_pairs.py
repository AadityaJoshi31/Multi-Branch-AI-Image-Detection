"""
analyze_augmented_pairs.py
============================
Answers two questions about the balancing augmentation in clip_branch.py,
using your EXISTING train cache (no re-caching, no CLIP, no GPU needed):

  1. Is each augmented embedding genuinely different from the original it
     came from?  (paired comparison: augmented copy vs. its own source)
  2. Does augmentation leave a detectable "fingerprint" that a classifier
     could exploit as a shortcut?  (probe: augmented-real vs. original-real)

How the pairing is recovered
----------------------------
clip_branch.py caches the train split in two blocks:
    rows [0, n_orig)        the normal pass over every image, dataset order
    rows [n_orig, n)        the extra augmented REAL copies, appended last
The extras come from BalancingAugmentedDataset, whose index map is
[0,0,0,0, 1,1,1,1, ...] over the real originals in dataset order (with the
remainder going to the first images when the count doesn't divide evenly).
So extra row j belongs to the k-th real original, and that original's cache
row is real_rows[k]. This script rebuilds that mapping from label_a alone.

Self-check: if the reconstruction were wrong, a copy would be no closer to
its "source" than to a random other real photo. The script measures both and
warns if they aren't clearly separated.

If your cache was written by a future clip_branch.py that stores
`is_augmented` / `source_row` arrays, those are used directly instead.

Usage:
    python analyze_augmented_pairs.py --train-cache data/clip_embeddings/clip_train.npz
    python analyze_augmented_pairs.py --train-cache data/clip_embeddings/clip_train.npz --export
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Dict

import numpy as np

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("analyze_augmented_pairs")


# --------------------------------------------------------------------------- #
# Recover which rows are augmented copies, and which original each came from
# --------------------------------------------------------------------------- #
def reconstruct_tags(label_a: np.ndarray, stored: Dict[str, np.ndarray] | None = None) -> Dict:
    n = len(label_a)

    if stored is not None and "is_augmented" in stored and "source_row" in stored:
        is_aug = stored["is_augmented"].astype(np.int8)
        source_row = stored["source_row"].astype(np.int64)
        n_orig = int((is_aug == 0).sum())
        logger.info("Using stored is_augmented/source_row arrays from the cache.")
        return {"is_aug": is_aug, "source_row": source_row, "n_orig": n_orig, "n_extra": n - n_orig,
                "real_rows": np.where((label_a == 0) & (is_aug == 0))[0]}

    non_real = np.where(label_a != 0)[0]
    if len(non_real) == 0:
        raise ValueError("Cache contains no AI rows -- cannot locate the augmented tail.")
    n_extra = n - 1 - int(non_real.max())  # length of the trailing run of real rows
    if n_extra == 0:
        raise ValueError(
            "No trailing block of real rows found, so this cache looks un-augmented "
            "(or was built with --no-balance)."
        )

    n_orig = n - n_extra
    real_rows = np.where(label_a[:n_orig] == 0)[0]
    n_real_orig = len(real_rows)

    base, rem = divmod(n_extra, n_real_orig)
    counts = base + (np.arange(n_real_orig) < rem)
    src_idx = np.repeat(np.arange(n_real_orig), counts)
    assert len(src_idx) == n_extra

    is_aug = np.zeros(n, dtype=np.int8)
    is_aug[n_orig:] = 1
    source_row = np.full(n, -1, dtype=np.int64)
    source_row[n_orig:] = real_rows[src_idx]

    n_ai = int((label_a == 1).sum())
    logger.info(
        "Reconstructed layout: %d original rows (%d real, %d AI) + %d augmented real copies "
        "(%d base copies per source, %d sources get one extra).",
        n_orig, n_real_orig, n_orig - n_real_orig, n_extra, base, rem,
    )
    if n_real_orig + n_extra != n_ai:
        logger.warning(
            "Real total (%d) != AI total (%d): this cache does not look exactly balanced, "
            "so the reconstructed layout may be off.", n_real_orig + n_extra, n_ai,
        )
    return {"is_aug": is_aug, "source_row": source_row, "n_orig": n_orig, "n_extra": n_extra,
            "real_rows": real_rows}


# --------------------------------------------------------------------------- #
# Similarity helpers
# --------------------------------------------------------------------------- #
def l2norm(x: np.ndarray) -> np.ndarray:
    return x / np.clip(np.linalg.norm(x, axis=1, keepdims=True), 1e-8, None)


def nearest_other_similarity(normed: np.ndarray, sample_cap: int, seed: int, chunk: int = 1000) -> np.ndarray:
    """For (a sample of) the rows, similarity to the closest DIFFERENT row."""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(normed))
    if len(idx) > sample_cap:
        idx = rng.choice(idx, size=sample_cap, replace=False)
    out = np.zeros(len(idx))
    for s in range(0, len(idx), chunk):
        rows = idx[s:s + chunk]
        sims = normed[rows] @ normed.T
        sims[np.arange(len(rows)), rows] = -1.0
        out[s:s + chunk] = sims.max(axis=1)
    return out


def summarize(x: np.ndarray) -> Dict[str, float]:
    return {
        "mean": float(x.mean()), "median": float(np.median(x)),
        "p5": float(np.percentile(x, 5)), "p95": float(np.percentile(x, 95)),
        ">0.98": float((x > 0.98).mean()), ">0.99": float((x > 0.99).mean()),
        ">0.999": float((x > 0.999).mean()),
    }


# --------------------------------------------------------------------------- #
# Analysis 1: paired similarity
# --------------------------------------------------------------------------- #
def paired_analysis(X: np.ndarray, tags: Dict, seed: int, nn_cap: int) -> Dict:
    Xn = l2norm(X)
    aug_rows = np.where(tags["is_aug"] == 1)[0]
    src_rows = tags["source_row"][aug_rows]
    real_rows = tags["real_rows"]
    rng = np.random.default_rng(seed)

    paired = (Xn[aug_rows] * Xn[src_rows]).sum(axis=1)

    # A random OTHER original real photo for each augmented copy (control).
    pos_in_real = np.searchsorted(real_rows, src_rows)
    shift = rng.integers(1, len(real_rows), size=len(aug_rows))
    other_rows = real_rows[(pos_in_real + shift) % len(real_rows)]
    random_other = (Xn[aug_rows] * Xn[other_rows]).sum(axis=1)

    # Closest DIFFERENT original real photo, for scale ("how far apart are
    # genuinely distinct real photos?").
    nn_other = nearest_other_similarity(Xn[real_rows], sample_cap=nn_cap, seed=seed)

    # Similarity between consecutive copies of the same source (sibling spread).
    same_src = src_rows[:-1] == src_rows[1:]
    siblings = (Xn[aug_rows[:-1]] * Xn[aug_rows[1:]]).sum(axis=1)[same_src]

    return {"paired": paired, "random_other": random_other, "nn_other": nn_other, "siblings": siblings}


# --------------------------------------------------------------------------- #
# Analysis 2: augmentation-fingerprint probe
# --------------------------------------------------------------------------- #
def fingerprint_probe(X: np.ndarray, tags: Dict, seed: int, max_sources: int = 1500) -> float:
    """Cross-validated AUROC of a linear probe that tries to tell augmented
    real embeddings from original real embeddings. Folds are grouped by
    source image, so a copy and its siblings never straddle train/test.
    ~0.5 means indistinguishable; near 1.0 means augmentation leaves a clear
    signature that a real-vs-AI classifier could latch onto."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    rng = np.random.default_rng(seed)
    real_rows = tags["real_rows"]
    chosen = rng.choice(real_rows, size=min(max_sources, len(real_rows)), replace=False)
    chosen_set = np.zeros(len(X), dtype=bool)
    chosen_set[chosen] = True

    aug_rows = np.where((tags["is_aug"] == 1) & chosen_set[np.clip(tags["source_row"], 0, None)])[0]
    rows = np.concatenate([chosen, aug_rows])
    y = np.concatenate([np.zeros(len(chosen)), np.ones(len(aug_rows))])
    groups = np.concatenate([chosen, tags["source_row"][aug_rows]])

    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300, class_weight="balanced", C=0.1))
    scores = cross_val_score(clf, X[rows], y, groups=groups, cv=GroupKFold(n_splits=5), scoring="roc_auc")
    return float(scores.mean())


# --------------------------------------------------------------------------- #
# Plot + verdict
# --------------------------------------------------------------------------- #
def make_plot(res: Dict, probe_auc: float, out_path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    lo = min(res["paired"].min(), res["random_other"].min(), res["nn_other"].min())
    bins = np.linspace(lo, 1.0, 70)
    ax.hist(res["paired"], bins=bins, alpha=0.6, density=True, label="Augmented copy vs its OWN source")
    ax.hist(res["nn_other"], bins=bins, alpha=0.6, density=True, label="Original vs closest DIFFERENT real photo")
    ax.hist(res["random_other"], bins=bins, alpha=0.6, density=True, label="Augmented copy vs RANDOM other real photo")
    ax.axvline(0.99, color="red", linestyle="--", linewidth=1, label="0.99 (near-identical)")
    ax.set_xlabel("Cosine similarity of CLIP embeddings")
    ax.set_ylabel("Density")
    ax.set_title(f"Augmented copies vs their sources  |  augmentation-fingerprint probe AUROC = {probe_auc:.3f}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    logger.info("Saved plot -> %s", out_path)


def verdict(res: Dict, probe_auc: float) -> None:
    p = summarize(res["paired"])
    r = summarize(res["random_other"])
    n = summarize(res["nn_other"])

    logger.info("-" * 64)
    logger.info("Augmented copy vs OWN source : %s", {k: round(v, 4) for k, v in p.items()})
    logger.info("Augmented copy vs RANDOM real: %s", {k: round(v, 4) for k, v in r.items()})
    logger.info("Original vs CLOSEST DIFFERENT real photo: %s", {k: round(v, 4) for k, v in n.items()})
    logger.info("Sibling copies of the same source (mean sim): %.4f", float(res["siblings"].mean()) if len(res["siblings"]) else float("nan"))
    logger.info("Fingerprint probe AUROC (augmented vs original real): %.3f", probe_auc)
    logger.info("-" * 64)

    # NOTE: thresholds below are rules of thumb, not statistical tests.
    if p["median"] - r["median"] < 0.05:
        logger.error(
            "PAIRING CHECK FAILED: copies are not clearly closer to their 'source' than to a random "
            "real photo. The layout reconstruction probably doesn't match how this cache was built "
            "(or the augmentation moved embeddings extremely far). The similarity and probe numbers "
            "above are NOT valid -- do not interpret them. Re-cache with source tagging instead."
        )
        return

    if p[">0.99"] > 0.20:
        logger.warning("%.0f%% of augmented copies are near-identical (>0.99) to their source: weak augmentation.", 100 * p[">0.99"])
    else:
        logger.info("Only %.1f%% of augmented copies are near-identical (>0.99) to their source: they are genuinely different points.", 100 * p[">0.99"])

    if p["median"] > n["median"]:
        logger.info(
            "Median copy-to-source similarity (%.3f) exceeds the similarity between distinct real photos (%.3f): "
            "copies are NEARBY variants of their source, not independent new photos. Effective real-class "
            "diversity is still roughly the number of original real images.", p["median"], n["median"],
        )

    if probe_auc >= 0.80:
        logger.warning("Probe AUROC %.3f: augmentation leaves a strong signature. Risk that a real-vs-AI classifier learns 'augmented => real'.", probe_auc)
    elif probe_auc >= 0.60:
        logger.warning("Probe AUROC %.3f: a detectable (moderate) signature. Run the ablation before trusting the balanced cache.", probe_auc)
    else:
        logger.info("Probe AUROC %.3f: augmented and original real embeddings are hard to tell apart (good).", probe_auc)


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def export_caches(data, tags: Dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    n_orig = tags["n_orig"]
    X, ya, yb = data["embeddings"], data["label_a"], data["label_b"]

    orig_path = out_dir / "clip_train_originals.npz"
    np.savez_compressed(orig_path, embeddings=X[:n_orig], label_a=ya[:n_orig], label_b=yb[:n_orig])
    logger.info("Wrote originals-only cache (%d rows, natural ~1:5 ratio) -> %s", n_orig, orig_path)

    tagged_path = out_dir / "clip_train_tagged.npz"
    np.savez_compressed(tagged_path, embeddings=X, label_a=ya, label_b=yb,
                        is_augmented=tags["is_aug"], source_row=tags["source_row"])
    logger.info("Wrote tagged full cache (adds is_augmented, source_row) -> %s", tagged_path)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Paired analysis of augmented vs original real embeddings.")
    p.add_argument("--train-cache", type=str, required=True)
    p.add_argument("--output-dir", type=str, default="data/pair_analysis")
    p.add_argument("--export", action="store_true", help="Also write originals-only and tagged caches.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--nn-cap", type=int, default=3000, help="Max sources used for the nearest-different-photo baseline.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    data = np.load(args.train_cache)
    stored = {k: data[k] for k in ("is_augmented", "source_row") if k in data.files}
    tags = reconstruct_tags(data["label_a"], stored or None)

    res = paired_analysis(data["embeddings"], tags, seed=args.seed, nn_cap=args.nn_cap)
    probe_auc = fingerprint_probe(data["embeddings"], tags, seed=args.seed)

    verdict(res, probe_auc)
    out_dir = Path(args.output_dir)
    make_plot(res, probe_auc, out_dir / "augmented_vs_source_similarity.png")

    if args.export:
        export_caches(data, tags, out_dir)


if __name__ == "__main__":
    main()
