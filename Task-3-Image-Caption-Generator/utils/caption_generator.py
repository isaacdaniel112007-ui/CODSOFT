"""
Inference service that loads the trained ResNet50 + LSTM model and generates captions.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
from PIL import Image

import config
from models.caption_model import ImageCaptionModel
from training.vocabulary import Vocabulary
from utils.image_processing import preprocess_image


@dataclass
class CaptionPrediction:
    """Container for a single caption inference result."""

    caption: str
    token_ids: List[int]
    inference_time_ms: float
    strategy: str
    device: str
    timestamp: str


def check_artifacts_status(
    checkpoint_path: Path = config.MODEL_CHECKPOINT_PATH,
    vocab_path: Path = config.VOCAB_PATH,
) -> Tuple[bool, str]:
    """
    Check whether both the trained model checkpoint and vocabulary exist on disk.
    """
    missing: List[str] = []
    if not Path(checkpoint_path).is_file():
        missing.append(f"Model checkpoint missing: `{checkpoint_path}`")
    if not Path(vocab_path).is_file():
        missing.append(f"Vocabulary file missing: `{vocab_path}`")

    if missing:
        message = (
            "Trained model artifacts are not available yet. "
            + " | ".join(missing)
            + ". Download the Flickr8k dataset and run `python -m training.train` first."
        )
        return False, message

    return True, "Trained model checkpoint and vocabulary loaded successfully."


class CaptionGeneratorService:
    """
    Stateful inference wrapper for generating image captions from a trained checkpoint.
    """

    def __init__(
        self,
        checkpoint_path: Path = config.MODEL_CHECKPOINT_PATH,
        vocab_path: Path = config.VOCAB_PATH,
        device: Optional[torch.device] = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path)
        self.vocab_path = Path(vocab_path)
        self.device = device or config.DEVICE

        available, status_msg = check_artifacts_status(
            self.checkpoint_path, self.vocab_path
        )
        if not available:
            raise FileNotFoundError(status_msg)

        self.vocab = Vocabulary.load(self.vocab_path)
        self.model, self.metadata = ImageCaptionModel.from_checkpoint(
            self.checkpoint_path,
            device=self.device,
            pretrained_encoder=True,
        )

        # Verify vocabulary size matches checkpoint decoder embedding dimensions.
        ckpt_vocab_size = int(self.metadata["model_config"]["vocab_size"])
        if len(self.vocab) != ckpt_vocab_size:
            raise ValueError(
                f"Vocabulary size mismatch: vocab.pkl has {len(self.vocab)} tokens, "
                f"but checkpoint expects {ckpt_vocab_size}."
            )

    def predict(
        self,
        pil_image: Image.Image,
        strategy: str = "greedy",
        temperature: float = 0.8,
        top_k: int = 10,
        max_length: int = config.MAX_CAPTION_LENGTH,
    ) -> CaptionPrediction:
        """
        Preprocess an image and generate a natural-language caption via ResNet50 + LSTM.
        """
        start_time = time.perf_counter()
        image_tensor = preprocess_image(pil_image).to(self.device)

        caption, token_ids = self.model.generate_caption(
            image_tensor=image_tensor,
            vocab=self.vocab,
            max_length=max_length,
            strategy=strategy,
            temperature=temperature,
            top_k=top_k,
        )
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0

        if not caption:
            caption = "Unable to decode a non-empty caption for this image."

        return CaptionPrediction(
            caption=caption,
            token_ids=token_ids,
            inference_time_ms=round(elapsed_ms, 1),
            strategy=strategy,
            device=str(self.device),
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )


def format_caption_download_text(
    filename: str,
    prediction: CaptionPrediction,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> str:
    """Format a generated caption and metadata into a clean downloadable `.txt` report."""
    lines = [
        "AI Image Caption Generator - Result",
        "===================================",
        f"Image File      : {filename}",
        f"Generated At    : {prediction.timestamp}",
        f"Decoding Mode   : {prediction.strategy}",
        f"Compute Device  : {prediction.device}",
        f"Inference Time  : {prediction.inference_time_ms:.1f} ms",
    ]
    if diagnostics:
        lines.append(
            f"Resolution      : {diagnostics.get('width', '?')} x {diagnostics.get('height', '?')} px"
        )
    lines.extend(["", "Generated Caption:", prediction.caption, ""])
    return "\n".join(lines)
