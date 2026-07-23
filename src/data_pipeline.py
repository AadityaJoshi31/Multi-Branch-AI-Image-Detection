"""
data_pipeline.py
=================
Production-ready data acquisition + dual-domain (spatial <-> frequency)
preprocessing pipeline for a Masked Spectral Autoencoder (MSAE) used in
synthetic media / deepfake detection research.

This script ONLY handles:
    1. Directory scaffolding
    2. Lightweight, sampled (20%) download of COCO 2017 train images via
       the official annotation index (no 18GB zip download)
    3. A PyTorch Dataset + Dataloader that emits BOTH the spatial (RGB)
       representation and the frequency-domain (log-magnitude FFT)
       representation of each image for downstream MSAE pretraining.

No model / training loop code is included by design.

Reference for official download endpoints:
    https://cocodataset.org/#download

Usage
-----
    python src/data_pipeline.py --sample-fraction 0.2 --workers 16
    python src/data_pipeline.py --skip-download   # just rebuild dataset/index

Author: Deep Learning Data Engineering
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import os
import random
import shutil
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import requests
import torch
import torch.nn.functional as F
from PIL import Image, ImageFile
try:
    from PIL import UnidentifiedImageError
except ImportError:  # pragma: no cover - older Pillow fallback
    class UnidentifiedImageError(Exception):  # type: ignore
        pass
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from tqdm import tqdm

# Pillow can choke on slightly-truncated JPEGs found in large scraped
# datasets like COCO; this lets us decode them instead of raising.
ImageFile.LOAD_TRUNCATED_IMAGES = True

# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("coco_data_pipeline")


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class PipelineConfig:
    """Central configuration object. Keeping this as a single dataclass
    makes the pipeline easy to unit test and reuse from notebooks."""

    # Root project layout
    project_root: Path = Path(__file__).resolve().parent.parent
    data_dir: Path = project_root / "data"
    raw_sample_dir: Path = data_dir / "raw_sample"
    temp_dir: Path = data_dir / "_tmp_annotations"

    # Official COCO 2017 endpoints (see https://cocodataset.org/#download)
    annotations_url: str = (
        "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
    )
    annotations_zip_name: str = "annotations_trainval2017.zip"
    instances_json_name: str = "annotations/instances_train2017.json"

    # Sampling
    sample_fraction: float = 0.20
    random_seed: int = 42

    # Networking
    download_workers: int = 16
    request_timeout: int = 20
    max_retries: int = 3

    # Preprocessing (dual-domain)
    image_size: int = 256  # spatial resolution fed to the MSAE
    normalize_mean: Tuple[float, float, float] = (0.485, 0.456, 0.406)
    normalize_std: Tuple[float, float, float] = (0.229, 0.224, 0.225)

    # Output index files
    manifest_path: Path = data_dir / "sample_manifest.json"


# --------------------------------------------------------------------------- #
# 1. Directory scaffolding
# --------------------------------------------------------------------------- #
def setup_directories(cfg: PipelineConfig) -> None:
    """Idempotently create the required project folder structure."""
    for path in (cfg.data_dir, cfg.raw_sample_dir, cfg.temp_dir):
        path.mkdir(parents=True, exist_ok=True)
        logger.info("Ensured directory exists: %s", path)


# --------------------------------------------------------------------------- #
# 2. Lightweight smart downloading
# --------------------------------------------------------------------------- #
def _stream_download(url: str, dest: Path, chunk_size: int = 1 << 20) -> None:
    """Stream a single URL to disk with a tqdm progress bar."""
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total,
            unit="B",
            unit_scale=True,
            unit_divisor=1024,
            desc=f"Downloading {dest.name}",
        ) as bar:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
                    bar.update(len(chunk))


def download_annotations(cfg: PipelineConfig) -> Path:
    """Download the compact (~241MB) COCO annotations zip and extract only
    the `instances_train2017.json` file we need for the image index.

    Returns the path to the extracted JSON file.
    """
    zip_path = cfg.temp_dir / cfg.annotations_zip_name
    json_path = cfg.temp_dir / Path(cfg.instances_json_name).name

    if json_path.exists():
        logger.info("Annotations JSON already present, skipping download.")
        return json_path

    if not zip_path.exists():
        logger.info("Downloading COCO annotations archive (~241MB)...")
        _stream_download(cfg.annotations_url, zip_path)
    else:
        logger.info("Annotations zip already downloaded, skipping.")

    logger.info("Extracting %s from archive...", cfg.instances_json_name)
    with zipfile.ZipFile(zip_path, "r") as zf:
        # Extract only the single JSON member we need, flattened into temp_dir
        with zf.open(cfg.instances_json_name) as src, open(json_path, "wb") as dst:
            shutil.copyfileobj(src, dst)

    return json_path


def sample_image_records(
    cfg: PipelineConfig, instances_json_path: Path
) -> List[Dict]:
    """Parse `instances_train2017.json`, and randomly sample
    `cfg.sample_fraction` of the image dictionary entries.

    Only the lightweight `images` list is loaded into memory (annotation
    polygons/segmentations are not needed for this task and are ignored).
    """
    logger.info("Parsing image index from %s ...", instances_json_path)
    with open(instances_json_path, "r") as f:
        coco_json = json.load(f)

    all_images: List[Dict] = coco_json["images"]
    total = len(all_images)
    sample_size = int(round(total * cfg.sample_fraction))

    rng = random.Random(cfg.random_seed)
    sampled = rng.sample(all_images, k=sample_size)

    logger.info(
        "Sampled %d / %d images (%.1f%%) using seed=%d",
        sample_size,
        total,
        cfg.sample_fraction * 100,
        cfg.random_seed,
    )
    return sampled


def _download_one_image(record: Dict, dest_dir: Path, max_retries: int) -> Optional[str]:
    """Worker function: download a single COCO image by its `coco_url`.
    Returns the local filename on success, or None on failure (after retries).
    """
    url = record.get("coco_url")
    file_name = record.get("file_name")
    if not url or not file_name:
        return None

    dest_path = dest_dir / file_name
    if dest_path.exists() and dest_path.stat().st_size > 0:
        return file_name  # already downloaded, treat as success (resumable)

    for attempt in range(1, max_retries + 1):
        try:
            resp = requests.get(url, timeout=20)
            resp.raise_for_status()
            with open(dest_path, "wb") as f:
                f.write(resp.content)
            return file_name
        except (requests.RequestException, OSError) as exc:
            if attempt == max_retries:
                logger.warning("Failed to download %s after %d attempts: %s",
                                url, max_retries, exc)
                return None
    return None


def download_sampled_images(
    cfg: PipelineConfig, sampled_records: List[Dict]
) -> List[Dict]:
    """Concurrently stream-download only the sampled subset of images
    directly from their `coco_url` fields into `data/raw_sample/`.

    Returns the subset of records that downloaded successfully, augmented
    with a `local_path` field for use by the manifest / Dataset.
    """
    successful: List[Dict] = []
    failed_count = 0

    with concurrent.futures.ThreadPoolExecutor(
        max_workers=cfg.download_workers
    ) as executor:
        future_to_record = {
            executor.submit(
                _download_one_image, rec, cfg.raw_sample_dir, cfg.max_retries
            ): rec
            for rec in sampled_records
        }

        with tqdm(
            total=len(future_to_record), desc="Downloading COCO image sample"
        ) as bar:
            for future in concurrent.futures.as_completed(future_to_record):
                rec = future_to_record[future]
                file_name = future.result()
                if file_name:
                    rec["local_path"] = str(cfg.raw_sample_dir / file_name)
                    successful.append(rec)
                else:
                    failed_count += 1
                bar.update(1)

    logger.info(
        "Download complete: %d succeeded, %d failed.",
        len(successful),
        failed_count,
    )
    return successful


def write_manifest(cfg: PipelineConfig, records: List[Dict]) -> None:
    """Persist a lightweight manifest (id, file_name, local_path, size) so
    the Dataset class below never has to re-touch the network or the huge
    original annotation file again."""
    manifest = [
        {
            "id": r["id"],
            "file_name": r["file_name"],
            "local_path": r["local_path"],
            "width": r.get("width"),
            "height": r.get("height"),
        }
        for r in records
    ]
    with open(cfg.manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    logger.info("Wrote manifest with %d entries to %s", len(manifest), cfg.manifest_path)


def cleanup_temp_files(cfg: PipelineConfig) -> None:
    """Delete the large temporary annotations zip/JSON now that we only
    need the small manifest file going forward."""
    if cfg.temp_dir.exists():
        shutil.rmtree(cfg.temp_dir)
        logger.info("Cleaned up temporary annotation files at %s", cfg.temp_dir)


def run_download_pipeline(cfg: PipelineConfig) -> None:
    """Orchestrates steps 1-2: directories -> annotations -> sample -> download -> cleanup."""
    setup_directories(cfg)
    json_path = download_annotations(cfg)
    sampled_records = sample_image_records(cfg, json_path)
    successful_records = download_sampled_images(cfg, sampled_records)
    write_manifest(cfg, successful_records)
    cleanup_temp_files(cfg)


# --------------------------------------------------------------------------- #
# 3. Dual-domain (spatial + frequency) preprocessing
# --------------------------------------------------------------------------- #
class DualDomainTransform:
    """Produces BOTH representations required by a Masked Spectral
    Autoencoder from a single PIL image:

        spatial   -> standard ImageNet-normalized RGB tensor [3, H, W]
        frequency -> per-channel log-magnitude 2D FFT spectrum,
                     zero-frequency-shifted and min-max normalized
                     to [0, 1], shape [3, H, W]

    Keeping both domains co-registered (same resize/crop) is essential so
    that spatial patches and their corresponding spectral patches refer to
    the same underlying image content during masked pretraining.
    """

    def __init__(self, cfg: PipelineConfig):
        self.image_size = cfg.image_size
        self.spatial_pipeline = T.Compose(
            [
                T.Resize(cfg.image_size),
                T.CenterCrop(cfg.image_size),
                T.ToTensor(),  # [0, 1], shape [3, H, W]
            ]
        )
        self.normalize = T.Normalize(mean=cfg.normalize_mean, std=cfg.normalize_std)

    def _to_frequency_domain(self, spatial_unnormalized: torch.Tensor) -> torch.Tensor:
        """Convert a [3, H, W] tensor in [0, 1] to a log-magnitude,
        FFT-shifted, per-channel-normalized frequency tensor of the same
        shape, ready to be fed as a second input stream to the MSAE.
        """
        # 2D FFT over the last two dims, per channel
        freq = torch.fft.fft2(spatial_unnormalized, dim=(-2, -1))
        freq = torch.fft.fftshift(freq, dim=(-2, -1))
        magnitude = torch.abs(freq)

        # log(1 + x) compresses the huge dynamic range typical of natural
        # image spectra (low frequencies dominate by orders of magnitude).
        log_magnitude = torch.log1p(magnitude)

        # Per-channel min-max normalization to [0, 1] keeps the frequency
        # stream on a comparable numeric scale to the spatial stream.
        c, h, w = log_magnitude.shape
        flat = log_magnitude.view(c, -1)
        min_v = flat.min(dim=1, keepdim=True).values
        max_v = flat.max(dim=1, keepdim=True).values
        denom = (max_v - min_v).clamp_min(1e-8)
        normalized = ((flat - min_v) / denom).view(c, h, w)

        return normalized

    def __call__(self, image: Image.Image) -> Dict[str, torch.Tensor]:
        image = image.convert("RGB")
        spatial_unnorm = self.spatial_pipeline(image)  # [0, 1] range, needed for FFT
        frequency_tensor = self._to_frequency_domain(spatial_unnorm)
        spatial_tensor = self.normalize(spatial_unnorm)
        return {"spatial": spatial_tensor, "frequency": frequency_tensor}


class COCOSpectralDataset(Dataset):
    """PyTorch Dataset over the locally-downloaded 20% COCO sample that
    yields co-registered spatial and frequency-domain tensors for each
    image, suitable for feeding a Masked Spectral Autoencoder.

    Corrupt / unreadable images are skipped gracefully and logged rather
    than crashing the whole training run.
    """

    def __init__(
        self,
        manifest_path: Path,
        transform: Optional[DualDomainTransform] = None,
        cfg: Optional[PipelineConfig] = None,
    ):
        with open(manifest_path, "r") as f:
            self.records: List[Dict] = json.load(f)

        self.cfg = cfg or PipelineConfig()
        self.transform = transform or DualDomainTransform(self.cfg)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        record = self.records[idx]
        local_path = record["local_path"]

        try:
            with Image.open(local_path) as img:
                sample = self.transform(img)
        except (OSError, UnidentifiedImageError) as exc:
            logger.warning("Skipping corrupt image %s (%s); returning zeros.", local_path, exc)
            zeros = torch.zeros(3, self.cfg.image_size, self.cfg.image_size)
            sample = {"spatial": zeros, "frequency": zeros.clone()}

        sample["image_id"] = record["id"]
        sample["file_name"] = record["file_name"]
        return sample



def build_dataloader(
    cfg: PipelineConfig,
    batch_size: int = 32,
    num_workers: int = 4,
    shuffle: bool = True,
) -> DataLoader:
    """Convenience factory: builds the Dataset + DataLoader pair from the
    manifest produced by `run_download_pipeline`."""
    dataset = COCOSpectralDataset(manifest_path=cfg.manifest_path, cfg=cfg)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    return loader


# --------------------------------------------------------------------------- #
# CLI entry point
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="COCO 2017 20%-sample download + dual-domain preprocessing pipeline."
    )
    parser.add_argument(
        "--sample-fraction", type=float, default=0.20,
        help="Fraction of the training image index to sample (default: 0.20)."
    )
    parser.add_argument(
        "--workers", type=int, default=16,
        help="Concurrent download threads (default: 16)."
    )
    parser.add_argument(
        "--seed", type=int, default=42, help="Random seed for reproducible sampling."
    )
    parser.add_argument(
        "--image-size", type=int, default=256,
        help="Spatial resolution the dual-domain transform resizes/crops to."
    )
    parser.add_argument(
        "--skip-download", action="store_true",
        help="Skip network steps; just validate an existing manifest/Dataset."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    cfg = PipelineConfig(
        sample_fraction=args.sample_fraction,
        download_workers=args.workers,
        random_seed=args.seed,
        image_size=args.image_size,
    )

    if not args.skip_download:
        run_download_pipeline(cfg)
    else:
        setup_directories(cfg)
        if not cfg.manifest_path.exists():
            logger.error(
                "No manifest found at %s. Run without --skip-download first.",
                cfg.manifest_path,
            )
            sys.exit(1)

    # Sanity-check the dual-domain Dataset / DataLoader wiring.
    loader = build_dataloader(cfg, batch_size=8, num_workers=2, shuffle=True)
    batch = next(iter(loader))
    logger.info(
        "Sanity check batch -> spatial: %s, frequency: %s",
        tuple(batch["spatial"].shape),
        tuple(batch["frequency"].shape),
    )
    logger.info("Data pipeline ready. Manifest: %s", cfg.manifest_path)


if __name__ == "__main__":
    main()