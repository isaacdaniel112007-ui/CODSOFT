"""
Flickr8k dataset discovery, parsing, splitting, feature caching, and PyTorch Datasets.
"""

from __future__ import annotations

import pickle
import random
from collections import defaultdict
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import torch
from PIL import Image
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset
from tqdm import tqdm

import config
from training.vocabulary import Vocabulary, clean_caption


def discover_flickr8k_paths(data_dir: Path = config.DATA_DIR) -> Tuple[Path, Path]:
    """
    Locate the Flickr8k images directory and captions annotation file.

    Supports both standard Kaggle layout (`Images/` + `captions.txt`) and the
    classic UIUC layout (`Flicker8k_Dataset/` + `Flickr8k.token.txt`).

    Raises:
        FileNotFoundError: With clear setup instructions when files are missing.
    """
    data_dir = Path(data_dir)
    image_dir_candidates = [
        data_dir / "Images",
        data_dir / "images",
        data_dir / "Flicker8k_Dataset",
        data_dir / "Flickr8k_Dataset",
    ]
    caption_file_candidates = [
        data_dir / "captions.txt",
        data_dir / "Flickr8k.token.txt",
    ]

    images_dir = next((p for p in image_dir_candidates if p.is_dir()), None)
    captions_file = next((p for p in caption_file_candidates if p.is_file()), None)

    if images_dir is None or captions_file is None:
        raise FileNotFoundError(
            "Flickr8k dataset was not found.\n"
            f"Expected dataset directory: {data_dir}\n"
            "Expected layout:\n"
            f"  - Images folder: {data_dir / 'Images'} (containing .jpg files)\n"
            f"  - Captions file: {data_dir / 'captions.txt'} (or Flickr8k.token.txt)\n\n"
            "Please download the Flickr8k dataset (e.g., from Kaggle: "
            "'adityajn105/flickr8k') and extract it into the directory above."
        )

    return images_dir, captions_file


def load_flickr8k_captions(
    captions_file: Path,
    images_dir: Path,
) -> Dict[str, List[str]]:
    """
    Parse Flickr8k captions and group cleaned captions by existing image filename.
    """
    captions_file = Path(captions_file)
    images_dir = Path(images_dir)
    if not captions_file.is_file():
        raise FileNotFoundError(f"Captions file not found: {captions_file}")
    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")

    available_images = {p.name for p in images_dir.iterdir() if p.is_file()}
    image_captions: Dict[str, List[str]] = defaultdict(list)

    if captions_file.suffix.lower() == ".csv" or captions_file.name == "captions.txt":
        df = pd.read_csv(captions_file)
        if "image" not in df.columns or "caption" not in df.columns:
            # Fallback if captions.txt is headerless or comma-separated without standard headers
            df = pd.read_csv(captions_file, header=None, names=["image", "caption"])

        for row in df.itertuples(index=False):
            img_name = str(row.image).strip()
            raw_caption = str(row.caption)
            if img_name in available_images:
                cleaned = clean_caption(raw_caption)
                if cleaned:
                    image_captions[img_name].append(cleaned)
    else:
        # Classic Flickr8k.token.txt format: `<image.jpg>#<idx>\t<caption>`
        with captions_file.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line or "\t" not in line:
                    continue
                img_tag, raw_caption = line.split("\t", 1)
                img_name = img_tag.split("#", 1)[0].strip()
                if img_name in available_images:
                    cleaned = clean_caption(raw_caption)
                    if cleaned:
                        image_captions[img_name].append(cleaned)

    if not image_captions:
        raise ValueError(
            f"No valid image-caption pairs were matched between {captions_file} and {images_dir}."
        )

    return dict(image_captions)


def split_dataset(
    image_names: Sequence[str],
    train_ratio: float = config.TRAIN_SPLIT_RATIO,
    val_ratio: float = config.VAL_SPLIT_RATIO,
    seed: int = config.RANDOM_SEED,
) -> Tuple[List[str], List[str], List[str]]:
    """
    Deterministically split unique image filenames into train, validation, and test sets.
    """
    names = sorted(list(image_names))
    rng = random.Random(seed)
    rng.shuffle(names)

    total = len(names)
    train_end = int(total * train_ratio)
    val_end = train_end + int(total * val_ratio)

    train_images = names[:train_end]
    val_images = names[train_end:val_end]
    test_images = names[val_end:]
    return train_images, val_images, test_images


class _RawImageBatchDataset(Dataset):
    """Helper dataset used during one-time ResNet50 feature extraction."""

    def __init__(
        self,
        image_names: Sequence[str],
        images_dir: Path,
        transform: Callable[[Image.Image], torch.Tensor],
    ) -> None:
        self.image_names = list(image_names)
        self.images_dir = Path(images_dir)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_names)

    def __getitem__(self, idx: int) -> Tuple[str, torch.Tensor]:
        img_name = self.image_names[idx]
        img_path = self.images_dir / img_name
        with Image.open(img_path) as img:
            rgb_img = img.convert("RGB")
            tensor = self.transform(rgb_img)
        return img_name, tensor


@torch.no_grad()
def extract_and_cache_features(
    image_names: Sequence[str],
    images_dir: Path,
    encoder: torch.nn.Module,
    transform: Callable[[Image.Image], torch.Tensor],
    device: torch.device,
    cache_path: Optional[Path] = config.FEATURES_CACHE_PATH,
    batch_size: int = 64,
    num_workers: int = config.NUM_WORKERS,
) -> Dict[str, torch.Tensor]:
    """
    Extract 2048-D ResNet50 feature vectors for all dataset images and cache them.

    If a valid cache file already contains all requested images, it is reused.
    """
    requested = set(image_names)
    features_dict: Dict[str, torch.Tensor] = {}

    if cache_path is not None and Path(cache_path).is_file():
        with Path(cache_path).open("rb") as f:
            cached = pickle.load(f)
        if isinstance(cached, dict) and requested.issubset(cached.keys()):
            return {name: cached[name] for name in image_names}
        if isinstance(cached, dict):
            features_dict.update(cached)

    missing_names = [name for name in image_names if name not in features_dict]
    if missing_names:
        encoder.eval()
        encoder.to(device)
        raw_ds = _RawImageBatchDataset(missing_names, images_dir, transform)
        loader = torch.utils.data.DataLoader(
            raw_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )

        for batch_names, batch_imgs in tqdm(
            loader, desc="Extracting ResNet50 features", unit="batch"
        ):
            batch_imgs = batch_imgs.to(device)
            feats = encoder(batch_imgs).cpu()
            for name, feat in zip(batch_names, feats):
                features_dict[str(name)] = feat.clone()

        if cache_path is not None:
            cache_file = Path(cache_path)
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            with cache_file.open("wb") as f:
                pickle.dump(features_dict, f)

    return {name: features_dict[name] for name in image_names}


class Flickr8kFeatureDataset(Dataset):
    """
    Dataset yielding `(image_feature_2048d, numericalized_caption)` pairs.
    """

    def __init__(
        self,
        image_names: Sequence[str],
        image_captions: Dict[str, List[str]],
        features_dict: Dict[str, torch.Tensor],
        vocab: Vocabulary,
        max_length: int = config.MAX_CAPTION_LENGTH,
    ) -> None:
        self.vocab = vocab
        self.features_dict = features_dict
        self.samples: List[Tuple[str, torch.Tensor]] = []

        for img_name in image_names:
            if img_name not in features_dict:
                continue
            for caption in image_captions.get(img_name, []):
                token_ids = vocab.numericalize(
                    caption,
                    add_special_tokens=True,
                    max_length=max_length,
                )
                if len(token_ids) >= 2:
                    self.samples.append(
                        (img_name, torch.tensor(token_ids, dtype=torch.long))
                    )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_name, caption_tensor = self.samples[idx]
        feature_tensor = self.features_dict[img_name]
        return feature_tensor, caption_tensor


class Flickr8kImageDataset(Dataset):
    """
    Direct-image dataset yielding `(image_tensor, numericalized_caption)` pairs
    when running without pre-extracted feature caching.
    """

    def __init__(
        self,
        image_names: Sequence[str],
        images_dir: Path,
        image_captions: Dict[str, List[str]],
        vocab: Vocabulary,
        transform: Callable[[Image.Image], torch.Tensor],
        max_length: int = config.MAX_CAPTION_LENGTH,
    ) -> None:
        self.images_dir = Path(images_dir)
        self.transform = transform
        self.samples: List[Tuple[str, torch.Tensor]] = []

        for img_name in image_names:
            for caption in image_captions.get(img_name, []):
                token_ids = vocab.numericalize(
                    caption,
                    add_special_tokens=True,
                    max_length=max_length,
                )
                if len(token_ids) >= 2:
                    self.samples.append(
                        (img_name, torch.tensor(token_ids, dtype=torch.long))
                    )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        img_name, caption_tensor = self.samples[idx]
        img_path = self.images_dir / img_name
        with Image.open(img_path) as img:
            image_tensor = self.transform(img.convert("RGB"))
        return image_tensor, caption_tensor


class CaptionCollate:
    """Collate function that pads variable-length captions within a batch."""

    def __init__(self, pad_idx: int = config.PAD_IDX) -> None:
        self.pad_idx = pad_idx

    def __call__(
        self, batch: Sequence[Tuple[torch.Tensor, torch.Tensor]]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        inputs = torch.stack([item[0] for item in batch], dim=0)
        captions = [item[1] for item in batch]
        padded_captions = pad_sequence(
            captions,
            batch_first=True,
            padding_value=self.pad_idx,
        )
        return inputs, padded_captions
