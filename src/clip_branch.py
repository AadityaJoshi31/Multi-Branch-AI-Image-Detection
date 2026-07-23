"""
clip_branch.py
===============
Branch 1 (Semantic Token Generator) of the Multi-Branch AI-Generated Image Detector.

Provides:
1. SemanticTokenGenerator (Frozen CLIP ViT-L/14 + Trainable Adapter).
2. Direct Hugging Face DataLoader for online streaming/training.
3. CachedSemanticDataset for lightning-fast training from pre-saved embeddings.
4. `--cache` CLI flag to extract and save CLIP embeddings to disk (.npz).
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional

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
# CLIP Preprocessing Transform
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

        self.projection = nn.Sequential(
            nn.Linear(clip_embed_dim, cfg.projection_hidden_dim),
            nn.GELU(),
            nn.Dropout(cfg.projection_dropout),
            nn.Linear(cfg.projection_hidden_dim, cfg.output_dim),
            nn.LayerNorm(cfg.output_dim),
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

    def trainable_parameters(self):
        if self.cfg.freeze_backbone:
            return self.projection.parameters()
        return self.parameters()


# --------------------------------------------------------------------------- #
# Live Image Dataset (Hugging Face Defactify)
# --------------------------------------------------------------------------- #
class DefactifySemanticDataset(Dataset):
    def __init__(self, hf_dataset: HFDataset, transform: Optional[CLIPPreprocess] = None):
        self.dataset = hf_dataset
        self.transform = transform or CLIPPreprocess()

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Dict:
        record = self.dataset[idx]
        try:
            pixel_values = self.transform(record["Image"])
        except Exception as exc:
            logger.warning("Error loading image at index %d (%s); returning zeros.", idx, exc)
            pixel_values = torch.zeros(3, CLIP_IMAGE_SIZE, CLIP_IMAGE_SIZE)

        return {
            "pixel_values": pixel_values,
            "label_a": record.get("Label_A", 0),
            "label_b": record.get("Label_B", 0),
        }


# --------------------------------------------------------------------------- #
# Cached Embedding Dataset (Loads Pre-saved .npz Files)
# --------------------------------------------------------------------------- #
class CachedSemanticDataset(Dataset):
    """Fast Dataset reader that loads pre-computed 768-dim CLIP vectors directly from disk."""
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
            "clip_embedding": self.embeddings[idx], # [768]
            "label_a": self.labels_a[idx],
            "label_b": self.labels_b[idx]
        }


def build_semantic_dataloader(
    cfg: CLIPBranchConfig,
    split: str = "train",
    subset_size: Optional[int] = None,
    batch_size: int = 32,
    num_workers: int = 2,
    shuffle: bool = True,
) -> DataLoader:
    split_query = f"{split}[:{subset_size}]" if subset_size else split
    logger.info("Loading Defactify split: '%s'...", split_query)

    hf_dataset = load_dataset(cfg.dataset_name, split=split_query)
    dataset = DefactifySemanticDataset(hf_dataset)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


# --------------------------------------------------------------------------- #
# Offline Feature Extraction Function
# --------------------------------------------------------------------------- #
def extract_and_save_embeddings(cfg: CLIPBranchConfig, split: str = "train"):
    """Extracts 768-dim CLIP embeddings once and saves them as compressed .npz files."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg.cache_dir.mkdir(parents=True, exist_ok=True)
    out_file = cfg.cache_dir / f"clip_{split}.npz"

    model = SemanticTokenGenerator(cfg).to(device)
    model.eval()

    loader = build_semantic_dataloader(cfg, split=split, batch_size=64, shuffle=False)

    all_embeds = []
    all_labels_a = []
    all_labels_b = []

    logger.info("Extracting raw CLIP features for split '%s'...", split)
    with torch.no_grad():
        for batch in tqdm(loader):
            pixel_values = batch["pixel_values"].to(device)
            clip_out = model.backbone(pixel_values=pixel_values)
            embeds = clip_out.image_embeds.cpu().numpy()  # [B, 768]

            all_embeds.append(embeds)
            all_labels_a.extend(batch["label_a"].numpy())
            all_labels_b.extend(batch["label_b"].numpy())

    X = np.vstack(all_embeds)
    y_a = np.array(all_labels_a)
    y_b = np.array(all_labels_b)

    np.savez_compressed(out_file, embeddings=X, label_a=y_a, label_b=y_b)
    logger.info("✅ Successfully saved %d cached embeddings to %s", len(X), out_file)


# --------------------------------------------------------------------------- #
# Entry Point
# --------------------------------------------------------------------------- #
def main():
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
    parser.add_argument("--cache", action="store_true", help="Extract and save CLIP embeddings to disk")
    parser.add_argument("--split", type=str, default="train", help="Split to cache: train, validation, or test")
    args = parser.parse_args()

    if args.cache:
        extract_and_save_embeddings(CLIPBranchConfig(), split=args.split)
    else:
        main()