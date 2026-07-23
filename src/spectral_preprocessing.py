"""
spectral_preprocessing.py
==========================
Dataset preparation pipeline for BRANCH 3 (Masked Spectral Transformer / MST)
of the Multi-Branch AI-Generated Image Detector proposal (Section 4.6.3).

This module picks up exactly where `data_pipeline.py` leaves off: it consumes
the manifest of raw, real-only COCO images already downloaded to
`data/raw_sample/`, and produces everything the MST encoder/decoder will need
at training time. Specifically it implements, in order:

    1. Grayscale conversion + resize to 256x256                (Fig 4.5, "Input Image")
    2. 2D FFT -> log-magnitude spectrum: F(u,v) = log(1+|FFT|) (Fig 4.5, "2D FFT" + "Log Magnitude")
    3. Dataset-level spectrum normalization statistics
    4. Hierarchical 3-stage non-overlapping patch tokenization:
           Stage 1:  8x8  patches -> 32x32 grid -> 1024 patches (local texture)
           Stage 2: 16x16 patches -> 16x16 grid ->  256 patches (mid-range correlations)
           Stage 3: 32x32 patches ->  8x8  grid ->   64 patches (global structure)
    5. Stage-specific masking at a 40% ratio:
           Stage 1 & 2: uniform random masking
           Stage 3:     contiguous block masking (BEiT-style)
    6. Fixed 2D sinusoidal positional encodings per stage (non-trainable)
    7. Train / validation split of the manifest (real images only -- the MST
       branch is trained exclusively on authentic photographs, per 4.6.3.3)
    8. A PyTorch Dataset + DataLoader that yields, per sample, a nested dict
       of {patches, mask, visible_indices, masked_indices} for each of the
       three stages -- ready to be linearly embedded by the model's patch
       embedding layer (that layer, and everything after it, is intentionally
       NOT implemented here).

No model or training-loop code is included by design.
"""

from __future__ import annotations

import json
import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image, ImageFile
try:
    from PIL import UnidentifiedImageError
except ImportError:  # pragma: no cover - older Pillow fallback
    class UnidentifiedImageError(Exception):  # type: ignore
        pass
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from data_pipeline import PipelineConfig  # reuses raw_sample_dir / manifest_path

ImageFile.LOAD_TRUNCATED_IMAGES = True

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("mst_spectral_pipeline")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class MSTConfig:
    """Configuration for the Branch 3 Masked Spectral Transformer pipeline.
    Mirrors the architecture described in Section 4.6.3.2 of the proposal.
    """

    download_cfg: PipelineConfig = field(default_factory=PipelineConfig)

    spectrum_size: int = 256                    # H = W of the log-magnitude spectrum
    patch_sizes: Tuple[int, int, int] = (8, 16, 32)   # Stage 1 / 2 / 3
    mask_ratio: float = 0.40                    # identical for all 3 stages per proposal
    mask_strategies: Tuple[str, str, str] = ("random", "random", "block")
    embed_dim: int = 512                        # for the (model-agnostic) positional encoding

    val_fraction: float = 0.10
    random_seed: int = 42

    # Spectrum normalization
    stats_sample_size: int = 2000
    stats_path: Path = field(
        default_factory=lambda: PipelineConfig().data_dir / "spectrum_stats.json"
    )

    # Split manifests
    train_manifest_path: Path = field(
        default_factory=lambda: PipelineConfig().data_dir / "train_manifest.json"
    )
    val_manifest_path: Path = field(
        default_factory=lambda: PipelineConfig().data_dir / "val_manifest.json"
    )

    def __post_init__(self):
        for ps in self.patch_sizes:
            if self.spectrum_size % ps != 0:
                raise ValueError(
                    f"spectrum_size ({self.spectrum_size}) must be divisible "
                    f"by every patch size, got patch_size={ps}"
                )


# --------------------------------------------------------------------------- #
# 1. Train / validation split of the (real-image-only) manifest
# --------------------------------------------------------------------------- #
def split_manifest(cfg: MSTConfig) -> Tuple[List[Dict], List[Dict]]:
    """Split `data/sample_manifest.json` (produced by data_pipeline.py) into
    train/val subsets for self-supervised MST pretraining. Writes both splits
    to disk and returns them in memory as well.
    """
    manifest_path = cfg.download_cfg.manifest_path
    if not manifest_path.exists():
        raise FileNotFoundError(
            f"No manifest found at {manifest_path}. Run data_pipeline.py first "
            f"to download and index the raw COCO sample."
        )

    with open(manifest_path, "r") as f:
        records: List[Dict] = json.load(f)

    rng = random.Random(cfg.random_seed)
    shuffled = records[:]
    rng.shuffle(shuffled)

    n_val = int(round(len(shuffled) * cfg.val_fraction))
    val_records = shuffled[:n_val]
    train_records = shuffled[n_val:]

    with open(cfg.train_manifest_path, "w") as f:
        json.dump(train_records, f, indent=2)
    with open(cfg.val_manifest_path, "w") as f:
        json.dump(val_records, f, indent=2)

    logger.info(
        "Split manifest: %d train / %d val (val_fraction=%.2f)",
        len(train_records), len(val_records), cfg.val_fraction,
    )
    return train_records, val_records


# --------------------------------------------------------------------------- #
# 2. Grayscale -> 2D FFT -> log-magnitude spectrum
# --------------------------------------------------------------------------- #
class GrayscaleSpectrumTransform:
    """Implements F(u, v) = log(1 + |FFT2(grayscale_image)|), the exact
    quantity fed into the hierarchical tokenizer in Figure 4.5.

    If `mean`/`std` are provided (loaded from `spectrum_stats.json`), the
    log-magnitude spectrum is additionally z-score normalized using
    dataset-level statistics, which stabilizes downstream transformer
    training. This is optional so the transform can also run before those
    statistics have been computed.
    """

    def __init__(
        self,
        spectrum_size: int = 256,
        mean: Optional[float] = None,
        std: Optional[float] = None,
    ):
        self.resize = T.Compose(
            [
                T.Grayscale(num_output_channels=1),
                T.Resize(spectrum_size),
                T.CenterCrop(spectrum_size),
                T.ToTensor(),  # [1, H, W], range [0, 1]
            ]
        )
        self.mean = mean
        self.std = std

    def __call__(self, image: Image.Image) -> torch.Tensor:
        gray = self.resize(image).squeeze(0)  # [H, W]

        freq = torch.fft.fft2(gray)
        freq = torch.fft.fftshift(freq)
        log_magnitude = torch.log1p(torch.abs(freq))  # F(u, v) = log(1 + |FFT|)

        if self.mean is not None and self.std is not None:
            log_magnitude = (log_magnitude - self.mean) / max(self.std, 1e-8)

        return log_magnitude  # [H, W], float32


def compute_spectrum_statistics(cfg: MSTConfig, records: List[Dict]) -> Dict[str, float]:
    """Estimate the global mean/std of the (un-normalized) log-magnitude
    spectrum over a random sample of the training manifest, so the full
    dataset can later be z-score normalized consistently. Writes the result
    to `cfg.stats_path` and returns it.
    """
    rng = random.Random(cfg.random_seed)
    sample = rng.sample(records, k=min(cfg.stats_sample_size, len(records)))

    raw_transform = GrayscaleSpectrumTransform(spectrum_size=cfg.spectrum_size)

    running_sum = 0.0
    running_sq_sum = 0.0
    n_pixels = 0
    n_used = 0

    logger.info("Estimating spectrum statistics over %d images...", len(sample))
    for rec in sample:
        try:
            with Image.open(rec["local_path"]) as img:
                spec = raw_transform(img)
        except (OSError, UnidentifiedImageError) as exc:
            logger.warning("Skipping %s while computing stats: %s", rec["local_path"], exc)
            continue

        running_sum += spec.sum().item()
        running_sq_sum += (spec ** 2).sum().item()
        n_pixels += spec.numel()
        n_used += 1

    mean = running_sum / n_pixels
    variance = (running_sq_sum / n_pixels) - mean ** 2
    std = float(np.sqrt(max(variance, 1e-12)))

    stats = {"mean": mean, "std": std, "n_images_used": n_used}
    with open(cfg.stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    logger.info("Spectrum stats: mean=%.4f std=%.4f (from %d images)", mean, std, n_used)
    return stats


def load_spectrum_statistics(cfg: MSTConfig) -> Optional[Dict[str, float]]:
    if cfg.stats_path.exists():
        with open(cfg.stats_path, "r") as f:
            return json.load(f)
    return None


# --------------------------------------------------------------------------- #
# 3. Patch extraction
# --------------------------------------------------------------------------- #
def extract_patches(spectrum: torch.Tensor, patch_size: int) -> torch.Tensor:
    """Split a [H, W] spectrum tensor into non-overlapping patches of size
    `patch_size x patch_size`, flattened to 1D. Returns a tensor of shape
    [N, patch_size * patch_size] where N = (H / patch_size) * (W / patch_size),
    in row-major (raster) patch order -- matching the position-encoding order
    generated by `sincos_2d_position_encoding` below.
    """
    h, w = spectrum.shape
    grid = h // patch_size
    # unfold both spatial dims into patches
    patches = spectrum.unfold(0, patch_size, patch_size).unfold(1, patch_size, patch_size)
    # patches: [grid, grid, patch_size, patch_size] -> flatten
    patches = patches.reshape(grid * grid, patch_size * patch_size)
    return patches


# --------------------------------------------------------------------------- #
# 4. Stage-specific masking strategies
# --------------------------------------------------------------------------- #
def random_mask(num_patches: int, mask_ratio: float, rng: np.random.Generator) -> np.ndarray:
    """Uniform random masking, used for Stage 1 (local texture) and
    Stage 2 (mid-range correlations). Returns a boolean array where
    True = masked (hidden from the encoder).
    """
    num_masked = int(round(num_patches * mask_ratio))
    mask = np.zeros(num_patches, dtype=bool)
    masked_idx = rng.choice(num_patches, size=num_masked, replace=False)
    mask[masked_idx] = True
    return mask


def block_mask(
    grid_size: int, mask_ratio: float, rng: np.random.Generator,
    min_block_area: int = 4, max_attempts_per_block: int = 10,
) -> np.ndarray:
    """Contiguous block masking (BEiT-style), used for Stage 3 (global
    structure). Iteratively places rectangular blocks of random aspect ratio
    until roughly `mask_ratio` of the grid is covered, forcing the model to
    perform macro-level spectral interpolation rather than relying on
    immediately-adjacent visible patches. Returns a boolean [grid*grid] mask.
    """
    num_patches = grid_size * grid_size
    target_masked = int(round(num_patches * mask_ratio))
    mask = np.zeros((grid_size, grid_size), dtype=bool)
    masked_count = 0

    while masked_count < target_masked:
        remaining = target_masked - masked_count
        if remaining <= min_block_area:
            block_area = remaining
        else:
            block_area = int(rng.integers(min_block_area, remaining + 1))

        placed = False
        for _ in range(max_attempts_per_block):
            aspect_ratio = np.exp(rng.uniform(np.log(0.3), np.log(1 / 0.3)))
            block_h = int(round(np.sqrt(block_area * aspect_ratio)))
            block_w = int(round(np.sqrt(block_area / aspect_ratio)))
            block_h = max(1, min(block_h, grid_size))
            block_w = max(1, min(block_w, grid_size))

            top = rng.integers(0, grid_size - block_h + 1)
            left = rng.integers(0, grid_size - block_w + 1)

            region = mask[top: top + block_h, left: left + block_w]
            newly_masked = (~region).sum()
            if newly_masked == 0:
                continue

            mask[top: top + block_h, left: left + block_w] = True
            masked_count = mask.sum()
            placed = True
            break

        if not placed:
            # Grid is saturated / hard to place a fresh block; fall back to
            # filling remaining patches randomly to hit the exact ratio.
            flat = mask.reshape(-1)
            unmasked_idx = np.where(~flat)[0]
            if len(unmasked_idx) == 0:
                break
            n_fill = min(target_masked - masked_count, len(unmasked_idx))
            fill_idx = rng.choice(unmasked_idx, size=n_fill, replace=False)
            flat[fill_idx] = True
            mask = flat.reshape(grid_size, grid_size)
            masked_count = mask.sum()

    # Block placement can overshoot the target ratio slightly (a placed
    # block may cover more new patches than strictly needed). Trim any
    # overshoot back to EXACTLY target_masked so every sample in a batch
    # has the same number of visible/masked patches -- required for
    # default_collate to stack index tensors across the batch.
    flat_mask = mask.reshape(-1)
    overshoot = int(flat_mask.sum()) - target_masked
    if overshoot > 0:
        masked_idx = np.where(flat_mask)[0]
        unmask_idx = rng.choice(masked_idx, size=overshoot, replace=False)
        flat_mask[unmask_idx] = False

    return flat_mask


def generate_stage_mask(
    stage_idx: int, num_patches: int, grid_size: int,
    mask_ratio: float, strategy: str, rng: np.random.Generator,
) -> np.ndarray:
    if strategy == "random":
        return random_mask(num_patches, mask_ratio, rng)
    elif strategy == "block":
        return block_mask(grid_size, mask_ratio, rng)
    else:
        raise ValueError(f"Unknown masking strategy '{strategy}' for stage {stage_idx}")


# --------------------------------------------------------------------------- #
# 5. Fixed 2D sinusoidal positional encoding (non-trainable)
# --------------------------------------------------------------------------- #
def sincos_2d_position_encoding(grid_size: int, embed_dim: int) -> torch.Tensor:
    """Standard 2D sin-cos positional encoding (as used in the original MAE
    paper), computed once per (grid_size, embed_dim) pair -- it does not
    depend on image content, only on patch grid geometry, so it is a fixed
    buffer the model adds to every patch token after embedding.

    Returns a tensor of shape [grid_size * grid_size, embed_dim], in the
    same row-major patch order produced by `extract_patches`.
    """
    if embed_dim % 4 != 0:
        raise ValueError("embed_dim must be divisible by 4 for 2D sin-cos encoding")

    def _1d_sincos(pos: np.ndarray, dim: int) -> np.ndarray:
        omega = np.arange(dim // 2, dtype=np.float64)
        omega /= dim / 2.0
        omega = 1.0 / (10000 ** omega)
        out = np.einsum("m,d->md", pos, omega)  # [num_pos, dim/2]
        return np.concatenate([np.sin(out), np.cos(out)], axis=1)  # [num_pos, dim]

    grid_y, grid_x = np.meshgrid(np.arange(grid_size), np.arange(grid_size), indexing="ij")
    pos_y = grid_y.reshape(-1).astype(np.float64)
    pos_x = grid_x.reshape(-1).astype(np.float64)

    emb_y = _1d_sincos(pos_y, embed_dim // 2)
    emb_x = _1d_sincos(pos_x, embed_dim // 2)
    pos_embed = np.concatenate([emb_y, emb_x], axis=1)  # [grid*grid, embed_dim]

    return torch.from_numpy(pos_embed).float()


# --------------------------------------------------------------------------- #
# 6. Hierarchical tokenizer: ties patching + masking + position encoding together
# --------------------------------------------------------------------------- #
class HierarchicalSpectralTokenizer:
    """Produces the 3-stage patch/mask structure described in Section 4.6.3.2
    for a single [H, W] log-magnitude spectrum tensor."""

    def __init__(self, cfg: MSTConfig):
        self.cfg = cfg
        self._pos_encodings: Dict[int, torch.Tensor] = {}
        # Precompute position encodings once (content-independent).
        for stage_idx, patch_size in enumerate(cfg.patch_sizes):
            grid_size = cfg.spectrum_size // patch_size
            self._pos_encodings[stage_idx] = sincos_2d_position_encoding(
                grid_size, cfg.embed_dim
            )

    def get_position_encoding(self, stage_idx: int) -> torch.Tensor:
        """Position encodings are identical for every sample -- call this
        once (e.g. when building the model) rather than per-batch."""
        return self._pos_encodings[stage_idx]

    def tokenize(self, spectrum: torch.Tensor, rng: np.random.Generator) -> Dict[str, Dict]:
        stages_out: Dict[str, Dict] = {}
        for stage_idx, (patch_size, strategy) in enumerate(
            zip(self.cfg.patch_sizes, self.cfg.mask_strategies)
        ):
            grid_size = self.cfg.spectrum_size // patch_size
            num_patches = grid_size * grid_size

            patches = extract_patches(spectrum, patch_size)  # [N, patch_size^2]
            mask_bool = generate_stage_mask(
                stage_idx, num_patches, grid_size,
                self.cfg.mask_ratio, strategy, rng,
            )

            mask_tensor = torch.from_numpy(mask_bool)
            visible_indices = torch.from_numpy(np.where(~mask_bool)[0]).long()
            masked_indices = torch.from_numpy(np.where(mask_bool)[0]).long()

            stages_out[f"stage{stage_idx + 1}"] = {
                "patches": patches,                # [N, patch_size^2] -- ALL patches (targets)
                "mask": mask_tensor,                # [N] bool, True = masked
                "visible_indices": visible_indices, # indices of unmasked patches (encoder input)
                "masked_indices": masked_indices,   # indices of masked patches (reconstruction target)
                "patch_size": patch_size,
                "grid_size": grid_size,
            }
        return stages_out


# --------------------------------------------------------------------------- #
# 7. PyTorch Dataset
# --------------------------------------------------------------------------- #
class MSTSpectralDataset(Dataset):
    """Yields hierarchical masked-spectral samples for Branch 3 pretraining.
    Trained exclusively on real photographs (Section 4.6.3.3), so this
    Dataset should only ever be pointed at the real-image COCO manifest.
    """

    def __init__(
        self,
        manifest_records: List[Dict],
        cfg: MSTConfig,
        deterministic: bool = False,
    ):
        """
        Args:
            manifest_records: list of {"id", "file_name", "local_path", ...}
            cfg: MSTConfig
            deterministic: if True, masks are seeded per-sample-id (reproducible,
                use for the validation set); if False, masks are re-sampled
                fresh every epoch (use for the training set).
        """
        self.records = manifest_records
        self.cfg = cfg
        self.deterministic = deterministic

        stats = load_spectrum_statistics(cfg)
        mean = stats["mean"] if stats else None
        std = stats["std"] if stats else None
        if stats is None:
            logger.warning(
                "No spectrum_stats.json found -- proceeding WITHOUT z-score "
                "normalization. Run compute_spectrum_statistics() first for "
                "stable training."
            )

        self.spectrum_transform = GrayscaleSpectrumTransform(
            spectrum_size=cfg.spectrum_size, mean=mean, std=std
        )
        self.tokenizer = HierarchicalSpectralTokenizer(cfg)

    def __len__(self) -> int:
        return len(self.records)

    def _rng_for(self, idx: int) -> np.random.Generator:
        if self.deterministic:
            seed = self.cfg.random_seed + self.records[idx]["id"]
            return np.random.default_rng(seed)
        return np.random.default_rng()  # fresh entropy each call -> new mask per epoch

    def __getitem__(self, idx: int) -> Dict:
        record = self.records[idx]
        rng = self._rng_for(idx)

        try:
            with Image.open(record["local_path"]) as img:
                spectrum = self.spectrum_transform(img)
        except (OSError, UnidentifiedImageError) as exc:
            logger.warning(
                "Skipping corrupt image %s (%s); returning zero spectrum.",
                record["local_path"], exc,
            )
            spectrum = torch.zeros(self.cfg.spectrum_size, self.cfg.spectrum_size)

        stages = self.tokenizer.tokenize(spectrum, rng)
        return {
            "image_id": record["id"],
            "file_name": record["file_name"],
            **stages,
        }


# --------------------------------------------------------------------------- #
# 8. DataLoader factory
# --------------------------------------------------------------------------- #
def build_mst_dataloaders(
    cfg: MSTConfig,
    batch_size: int = 16,
    num_workers: int = 4,
) -> Tuple[DataLoader, DataLoader]:
    """Builds train + val DataLoaders. Splits/writes manifests and computes
    spectrum normalization statistics if they don't already exist on disk."""

    if not (cfg.train_manifest_path.exists() and cfg.val_manifest_path.exists()):
        train_records, val_records = split_manifest(cfg)
    else:
        with open(cfg.train_manifest_path) as f:
            train_records = json.load(f)
        with open(cfg.val_manifest_path) as f:
            val_records = json.load(f)
        logger.info(
            "Loaded existing split: %d train / %d val", len(train_records), len(val_records)
        )

    if not cfg.stats_path.exists():
        compute_spectrum_statistics(cfg, train_records)

    train_dataset = MSTSpectralDataset(train_records, cfg, deterministic=False)
    val_dataset = MSTSpectralDataset(val_records, cfg, deterministic=True)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(), drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=torch.cuda.is_available(), drop_last=False,
    )
    return train_loader, val_loader


# --------------------------------------------------------------------------- #
# CLI entry point / sanity check
# --------------------------------------------------------------------------- #
def main() -> None:
    cfg = MSTConfig()

    train_loader, val_loader = build_mst_dataloaders(cfg, batch_size=4, num_workers=2)

    batch = next(iter(train_loader))
    logger.info("Sanity-check batch for %d samples:", len(batch["image_id"]))
    for stage_name in ("stage1", "stage2", "stage3"):
        stage = batch[stage_name]
        logger.info(
            "  %s -> patches: %s, mask: %s, patch_size=%d, grid_size=%d",
            stage_name,
            tuple(stage["patches"].shape),
            tuple(stage["mask"].shape),
            stage["patch_size"][0].item(),
            stage["grid_size"][0].item(),
        )

    tokenizer = HierarchicalSpectralTokenizer(cfg)
    pos_enc = tokenizer.get_position_encoding(0)
    logger.info("Stage 1 position encoding shape: %s", tuple(pos_enc.shape))

    logger.info(
        "MST data pipeline ready. Train manifest: %s (%d imgs), Val manifest: %s (%d imgs)",
        cfg.train_manifest_path, len(train_loader.dataset),
        cfg.val_manifest_path, len(val_loader.dataset),
    )


if __name__ == "__main__":
    main()