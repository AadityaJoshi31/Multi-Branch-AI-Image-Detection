"""
clip_branch.py
===============
Branch 1 (Semantic Token Generator) of the Multi-Branch AI-Generated Image
Detector, implementing Section 4.4 of the proposal.

    Image -> [frozen] CLIP ViT-L/14 image encoder -> 768-dim embedding
           -> [trainable] MLP projection -> 512-dim Semantic Token

This version:
    1. Caches embeddings for ALL THREE splits (train / validation / test)
       separately, so evaluation is never contaminated by anything used
       during balancing or training.
    2. Balances the ~1:5 real:AI class ratio using APPEARANCE-based
       augmentation (color jitter, grayscale, blur, sharpness, autocontrast,
       equalize, solarize -- optionally combined with mild geometric jitter)
       instead of pure geometric augmentation. CLIP is largely invariant to
       flips/rotations/crops (that invariance is part of its own
       pretraining), so geometric-only augmentation produced near-duplicate
       embeddings that didn't actually add new information. Appearance
       changes push images further from CLIP's "normal photograph"
       manifold and should produce genuinely more distinct embeddings.
    3. Reaches an EXACT 1:1 class balance in the training cache (not an
       approximate multiplier) by computing precisely how many extra real
       copies are needed and distributing them as evenly as possible.
    4. Applies a MILD version of the same augmentation pool to BOTH classes
       during normal caching (train split only), so "this sample looks
       augmented" does not itself become a shortcut correlated with the
       label -- only the STRONG augmentation, used to generate the extra
       balancing copies, is real-class-only.
    5. NEVER balances or augments validation/test -- they always reflect
       the natural class distribution, so reported metrics stay honest.
"""

from __future__ import annotations

import argparse
import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageFile
from datasets import load_dataset, Dataset as HFDataset
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from tqdm import tqdm

ImageFile.LOAD_TRUNCATED_IMAGES = True

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("clip_branch")

CLIP_IMAGE_SIZE = 224
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

ALL_SPLITS = ("train", "validation", "test")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CLIPBranchConfig:
    clip_model_name: str = "openai/clip-vit-large-patch14"
    output_dim: int = 512
    freeze_backbone: bool = True
    projection_hidden_dim: int = 1024
    projection_dropout: float = 0.1

    dataset_name: str = "Rajarshi-Roy-research/Defactify_Image_Dataset"
    cache_dir: Path = Path("data/clip_embeddings")


# --------------------------------------------------------------------------- #
# CLIP Preprocessing Transform (unchanged)
# --------------------------------------------------------------------------- #
class CLIPPreprocess:
    def __init__(self):
        self.transform = T.Compose(
            [
                T.Resize(CLIP_IMAGE_SIZE, interpolation=T.InterpolationMode.BICUBIC),
                T.CenterCrop(CLIP_IMAGE_SIZE),
                T.ToTensor(),
                T.Normalize(mean=CLIP_MEAN, std=CLIP_STD),
            ]
        )

    def __call__(self, image: Image.Image) -> torch.Tensor:
        if image.mode != "RGB":
            image = image.convert("RGB")
        return self.transform(image)


# --------------------------------------------------------------------------- #
# Appearance-based augmentation
# --------------------------------------------------------------------------- #
class AppearanceAugmentation:
    """STRONG appearance-based augmentation, used to generate the extra
    real-image copies needed to close the class-count gap. Combines a
    little geometric jitter with several photometric transforms that push
    the image further from CLIP's 'ordinary photograph' training
    distribution, aiming for genuinely distinct embeddings rather than the
    near-duplicates that pure geometric augmentation produced.

    Operates on a PIL Image, returns a PIL Image (composes before
    CLIPPreprocess).
    """

    def __init__(self):
        self.transform = T.Compose(
            [
                T.RandomHorizontalFlip(p=0.5),
                T.RandomRotation(degrees=10),
                T.RandomApply(
                    [T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1)], p=0.8
                ),
                T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.5, 2.0))], p=0.35),
                T.RandomGrayscale(p=0.2),
                T.RandomApply([T.RandomAdjustSharpness(sharpness_factor=2.5)], p=0.3),
                T.RandomApply([T.RandomAutocontrast()], p=0.3),
                T.RandomApply([T.RandomEqualize()], p=0.2),
                T.RandomApply([T.RandomSolarize(threshold=128)], p=0.15),
            ]
        )

    def __call__(self, image: Image.Image) -> Image.Image:
        if image.mode != "RGB":
            image = image.convert("RGB")
        return self.transform(image)


class MildAugmentation:
    """MILD appearance augmentation, applied at low probability to BOTH
    classes during normal (non-balancing) caching of the train split.

    Purpose: if only real images ever got augmented, the classifier could
    learn 'looks appearance-augmented -> predict real' as a trivial
    shortcut, since AI images would never carry that signature. Applying a
    gentle version of the same transform pool to both classes decorrelates
    'has this sample been augmented' from the actual label -- only the
    class COUNTS are being balanced, not a spurious visual tell.
    """

    def __init__(self, apply_probability: float = 0.4):
        self.apply_probability = apply_probability
        self.transform = T.Compose(
            [
                T.RandomApply(
                    [T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05)], p=0.5
                ),
                T.RandomApply([T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0))], p=0.2),
            ]
        )

    def __call__(self, image: Image.Image) -> Image.Image:
        if image.mode != "RGB":
            image = image.convert("RGB")
        if torch.rand(1).item() > self.apply_probability:
            return image  # left unmodified this time
        return self.transform(image)


# --------------------------------------------------------------------------- #
# Standalone Projection Head (768 -> 512)
# --------------------------------------------------------------------------- #
class SemanticProjectionHead(nn.Module):
    """The trainable adapter alone, usable directly on cached 768-dim CLIP
    embeddings without loading the frozen CLIP backbone into memory."""

    def __init__(self, clip_embed_dim: int, output_dim: int, hidden_dim: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(clip_embed_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, clip_embeds: torch.Tensor) -> torch.Tensor:
        return self.net(clip_embeds)


# --------------------------------------------------------------------------- #
# Semantic Token Generator
# --------------------------------------------------------------------------- #
class SemanticTokenGenerator(nn.Module):
    def __init__(self, cfg: CLIPBranchConfig):
        super().__init__()
        self.cfg = cfg
        self.backbone, clip_embed_dim = self._build_backbone(cfg)

        if cfg.freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
            self.backbone.eval()

        self.clip_embed_dim = clip_embed_dim
        self.projection = SemanticProjectionHead(
            clip_embed_dim=clip_embed_dim,
            output_dim=cfg.output_dim,
            hidden_dim=cfg.projection_hidden_dim,
            dropout=cfg.projection_dropout,
        )

    @staticmethod
    def _build_backbone(cfg: CLIPBranchConfig):
        from transformers import CLIPVisionModelWithProjection

        model = CLIPVisionModelWithProjection.from_pretrained(cfg.clip_model_name)
        logger.info("Loaded pretrained CLIP backbone: %s", cfg.clip_model_name)
        embed_dim = model.config.projection_dim
        return model, embed_dim

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        if self.cfg.freeze_backbone:
            with torch.no_grad():
                clip_out = self.backbone(pixel_values=pixel_values)
        else:
            clip_out = self.backbone(pixel_values=pixel_values)

        image_embeds = clip_out.image_embeds  # [B, 768]
        semantic_token = self.projection(image_embeds)  # [B, 512]
        return semantic_token

    def project_cached(self, clip_embeds: torch.Tensor) -> torch.Tensor:
        return self.projection(clip_embeds)

    def trainable_parameters(self):
        if self.cfg.freeze_backbone:
            return self.projection.parameters()
        return self.parameters()


def build_projection_head_only(cfg: CLIPBranchConfig, clip_embed_dim: int = 768) -> SemanticProjectionHead:
    """Builds ONLY the trainable projection head, without loading CLIP's
    ~305M-parameter backbone -- for fast training directly on cached
    embeddings (see train_from_cache.py)."""
    return SemanticProjectionHead(
        clip_embed_dim=clip_embed_dim,
        output_dim=cfg.output_dim,
        hidden_dim=cfg.projection_hidden_dim,
        dropout=cfg.projection_dropout,
    )


# --------------------------------------------------------------------------- #
# Live Image Dataset (Hugging Face Defactify) -- normal, un-balanced pass
# --------------------------------------------------------------------------- #
class DefactifySemanticDataset(Dataset):
    """Standard pass over a Defactify split: one embedding per image, no
    class-count changes. Optionally applies MildAugmentation (train split
    only) to both classes, to avoid 'augmented-ness' correlating with the
    label once the balancing pass (below) adds real-only strong-augmented
    copies elsewhere in the cache.
    """

    def __init__(
        self,
        hf_dataset: HFDataset,
        transform: Optional[CLIPPreprocess] = None,
        mild_augment: Optional[MildAugmentation] = None,
    ):
        self.dataset = hf_dataset
        self.transform = transform or CLIPPreprocess()
        self.mild_augment = mild_augment

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Dict:
        record = self.dataset[idx]
        try:
            image = record["Image"]
            if self.mild_augment is not None:
                image = self.mild_augment(image)
            pixel_values = self.transform(image)
        except Exception as exc:
            logger.warning("Error loading image at index %d (%s); returning zeros.", idx, exc)
            pixel_values = torch.zeros(3, CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE)

        return {
            "pixel_values": pixel_values,
            "label_a": record.get("Label_A", 0),
            "label_b": record.get("Label_B", 0),
        }


# --------------------------------------------------------------------------- #
# Balancing Dataset: EXACT extra real-image copies via strong augmentation
# --------------------------------------------------------------------------- #
class BalancingAugmentedDataset(Dataset):
    """Generates EXACTLY `target_extra_count` additional real-image samples
    via strong AppearanceAugmentation, distributed as evenly as possible
    across all real images (some images contribute one more copy than
    others when the count doesn't divide evenly) -- this hits an EXACT
    1:1 class balance rather than an approximate multiplier.
    """

    def __init__(self, hf_dataset: HFDataset, target_extra_count: int):
        self.real_dataset = hf_dataset.filter(lambda r: r["Label_A"] == 0)
        n_real = len(self.real_dataset)
        if n_real == 0:
            raise ValueError("No real (Label_A == 0) images found -- cannot balance.")

        base_copies = target_extra_count // n_real
        remainder = target_extra_count % n_real

        self.index_map: List[int] = []
        for i in range(n_real):
            copies = base_copies + (1 if i < remainder else 0)
            self.index_map.extend([i] * copies)

        assert len(self.index_map) == target_extra_count, (
            f"Balancing index map length {len(self.index_map)} != target {target_extra_count}"
        )

        self.augment = AppearanceAugmentation()
        self.preprocess = CLIPPreprocess()
        logger.info(
            "BalancingAugmentedDataset: %d real source images -> %d extra augmented "
            "copies (%d base copies/image, %d images get +1 extra) for an EXACT balance.",
            n_real, target_extra_count, base_copies, remainder,
        )

    def __len__(self) -> int:
        return len(self.index_map)

    def __getitem__(self, idx: int) -> Dict:
        source_idx = self.index_map[idx]
        record = self.real_dataset[source_idx]
        try:
            augmented_image = self.augment(record["Image"])
            pixel_values = self.preprocess(augmented_image)
        except Exception as exc:
            logger.warning("Error augmenting real image at index %d (%s); returning zeros.", source_idx, exc)
            pixel_values = torch.zeros(3, CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE)

        return {"pixel_values": pixel_values, "label_a": 0, "label_b": 0}


# --------------------------------------------------------------------------- #
# Cached Embedding Dataset (Loads Pre-saved .npz Files) -- unchanged interface
# --------------------------------------------------------------------------- #
class CachedSemanticDataset(Dataset):
    """Fast Dataset reader that loads pre-computed 768-dim CLIP vectors
    directly from disk."""

    def __init__(self, npz_path: Path):
        if not npz_path.exists():
            raise FileNotFoundError(f"Cache file not found at {npz_path}. Run with --cache first!")

        logger.info("Loading cached embeddings from %s...", npz_path)
        data = np.load(npz_path)
        self.embeddings = torch.from_numpy(data["embeddings"]).float()
        self.labels_a = torch.from_numpy(data["label_a"]).long()
        self.labels_b = torch.from_numpy(data["label_b"]).long()

    def __len__(self) -> int:
        return len(self.embeddings)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "clip_embedding": self.embeddings[idx],
            "label_a": self.labels_a[idx],
            "label_b": self.labels_b[idx],
        }


def build_semantic_dataloader(
    cfg: CLIPBranchConfig,
    split: str = "train",
    subset_size: Optional[int] = None,
    batch_size: int = 32,
    num_workers: int = 2,
    shuffle: bool = True,
    mild_augment: Optional[MildAugmentation] = None,
) -> DataLoader:
    split_query = f"{split}[:{subset_size}]" if subset_size else split
    logger.info("Loading Defactify split: '%s'...", split_query)

    hf_dataset = load_dataset(cfg.dataset_name, split=split_query)
    dataset = DefactifySemanticDataset(hf_dataset, mild_augment=mild_augment)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


# --------------------------------------------------------------------------- #
# Offline Feature Extraction
# --------------------------------------------------------------------------- #
def _extract_embeddings_from_loader(model, loader, device) -> tuple:
    all_embeds, all_labels_a, all_labels_b = [], [], []
    with torch.no_grad():
        for batch in tqdm(loader):
            pixel_values = batch["pixel_values"].to(device)
            clip_out = model.backbone(pixel_values=pixel_values)
            embeds = clip_out.image_embeds.cpu().numpy()  # [B, 768]

            all_embeds.append(embeds)
            la = batch["label_a"]
            lb = batch["label_b"]
            all_labels_a.extend(la.numpy() if torch.is_tensor(la) else la)
            all_labels_b.extend(lb.numpy() if torch.is_tensor(lb) else lb)

    return np.vstack(all_embeds), np.array(all_labels_a), np.array(all_labels_b)


def extract_and_save_embeddings(
    cfg: CLIPBranchConfig,
    split: str,
    model: Optional[SemanticTokenGenerator] = None,
    device: Optional[torch.device] = None,
    balance_real_via_augmentation: bool = True,
    mild_augment_probability: float = 0.4,
    subset_size: Optional[int] = None,
) -> Path:
    """Extracts 768-dim CLIP embeddings for one split and saves them as a
    compressed .npz file.

    ONLY the 'train' split is ever balanced/augmented. 'validation' and
    'test' are always cached as a single clean pass with NO augmentation
    and NO balancing, so they reflect the dataset's true distribution.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    out_file = cfg.cache_dir / f"clip_{split}.npz"

    owns_model = model is None
    if owns_model:
        model = SemanticTokenGenerator(cfg).to(device)
        model.eval()

    is_train = split == "train"
    mild_augment = MildAugmentation(apply_probability=mild_augment_probability) if is_train else None

    loader = build_semantic_dataloader(
        cfg, split=split, subset_size=subset_size, batch_size=64, shuffle=False, mild_augment=mild_augment,
    )

    logger.info("Extracting raw CLIP features for split '%s' (balancing=%s)...", split, is_train and balance_real_via_augmentation)
    X, y_a, y_b = _extract_embeddings_from_loader(model, loader, device)

    n_real = int((y_a == 0).sum())
    n_ai = int((y_a == 1).sum())
    logger.info("Split '%s' original counts -> real: %d, AI: %d (ratio 1:%.2f)", split, n_real, n_ai, n_ai / max(n_real, 1))

    if is_train and balance_real_via_augmentation and n_real < n_ai:
        target_extra = n_ai - n_real  # exact deficit to close for a perfect 1:1 balance
        logger.info("Balancing train split via appearance augmentation: need %d extra real samples.", target_extra)

        hf_dataset = load_dataset(cfg.dataset_name, split=split if not subset_size else f"{split}[:{subset_size}]")
        balancing_dataset = BalancingAugmentedDataset(hf_dataset, target_extra_count=target_extra)
        balancing_loader = DataLoader(balancing_dataset, batch_size=64, shuffle=False, num_workers=2)

        X_extra, y_a_extra, y_b_extra = _extract_embeddings_from_loader(model, balancing_loader, device)

        X = np.vstack([X, X_extra])
        y_a = np.concatenate([y_a, y_a_extra])
        y_b = np.concatenate([y_b, y_b_extra])

        n_real_final = int((y_a == 0).sum())
        n_ai_final = int((y_a == 1).sum())
        logger.info(
            "After balancing: real=%d, AI=%d (ratio 1:%.3f -- target was exactly 1:1.00)",
            n_real_final, n_ai_final, n_ai_final / max(n_real_final, 1),
        )
    elif split != "train":
        logger.info("Split '%s' is never balanced/augmented -- kept at its natural distribution.", split)

    np.savez_compressed(out_file, embeddings=X, label_a=y_a, label_b=y_b)
    logger.info("✅ Saved %d embeddings to %s", len(X), out_file)

    if owns_model:
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return out_file


def cache_all_splits(
    cfg: CLIPBranchConfig,
    balance_train: bool = True,
    subset_size: Optional[int] = None,
) -> Dict[str, Path]:
    """Caches train, validation, AND test splits in one call, sharing a
    single loaded CLIP backbone instance (loading it three times would
    waste time and memory). Only 'train' is ever balanced/augmented --
    validation and test are always kept at their natural distribution so
    evaluation results are trustworthy.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Caching ALL splits (%s) on device: %s", ALL_SPLITS, device)

    model = SemanticTokenGenerator(cfg).to(device)
    model.eval()

    out_paths = {}
    for split in ALL_SPLITS:
        out_paths[split] = extract_and_save_embeddings(
            cfg, split=split, model=model, device=device,
            balance_real_via_augmentation=balance_train, subset_size=subset_size,
        )

    logger.info("=" * 60)
    logger.info("All splits cached: %s", {k: str(v) for k, v in out_paths.items()})
    logger.info("=" * 60)
    return out_paths


# --------------------------------------------------------------------------- #
# Entry Point
# --------------------------------------------------------------------------- #
def main() -> None:
    cfg = CLIPBranchConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SemanticTokenGenerator(cfg).to(device)
    logger.info("Model built cleanly. Running simple forward pass check...")

    loader = build_semantic_dataloader(cfg, split="train", subset_size=10, batch_size=2, num_workers=0)
    batch = next(iter(loader))
    pixel_values = batch["pixel_values"].to(device)

    model.eval()
    with torch.no_grad():
        tokens = model(pixel_values)

    logger.info("Input pixels shape : %s", tuple(pixel_values.shape))
    logger.info("Output tokens shape : %s", tuple(tokens.shape))
    logger.info("Sanity check passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", action="store_true", help="Extract and save CLIP embeddings for ONE split")
    parser.add_argument("--cache-all", action="store_true", help="Extract and save CLIP embeddings for train+validation+test in one run")
    parser.add_argument("--split", type=str, default="train", help="Split to cache (only used with --cache): train, validation, or test")
    parser.add_argument("--no-balance", action="store_true", help="Disable appearance-augmentation balancing of the train split")
    parser.add_argument("--mild-augment-prob", type=float, default=0.4, help="Probability of mild augmentation applied to BOTH classes during normal train-split caching")
    parser.add_argument("--subset-size", type=int, default=None, help="Optional: cache only the first N images per split (fast test run)")
    args = parser.parse_args()

    cfg = CLIPBranchConfig()

    if args.cache_all:
        cache_all_splits(cfg, balance_train=not args.no_balance, subset_size=args.subset_size)
    elif args.cache:
        extract_and_save_embeddings(
            cfg, split=args.split,
            balance_real_via_augmentation=not args.no_balance,
            mild_augment_probability=args.mild_augment_prob,
            subset_size=args.subset_size,
        )
    else:
        main()