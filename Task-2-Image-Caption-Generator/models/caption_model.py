"""
End-to-end Image Captioning model combining the ResNet50 encoder and LSTM decoder.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn

import config
from models.decoder import LSTMDecoder
from models.encoder import ResNetEncoder


class ImageCaptionModel(nn.Module):
    """
    Unified Vision-to-Language model pairing a ResNet50 visual encoder with
    an LSTM sequence decoder.
    """

    def __init__(
        self,
        vocab_size: int,
        embed_size: int = config.EMBED_SIZE,
        hidden_size: int = config.HIDDEN_SIZE,
        feature_dim: int = config.ENCODER_OUTPUT_DIM,
        num_layers: int = config.NUM_LSTM_LAYERS,
        dropout: float = config.DROPOUT_RATE,
        pad_idx: int = config.PAD_IDX,
        pretrained_encoder: bool = True,
        trainable_encoder: bool = False,
    ) -> None:
        super().__init__()
        self.encoder = ResNetEncoder(
            pretrained=pretrained_encoder,
            trainable=trainable_encoder,
        )
        self.decoder = LSTMDecoder(
            vocab_size=vocab_size,
            embed_size=embed_size,
            hidden_size=hidden_size,
            feature_dim=feature_dim,
            num_layers=num_layers,
            dropout=dropout,
            pad_idx=pad_idx,
        )
        self.model_config: Dict[str, Any] = {
            "vocab_size": vocab_size,
            "embed_size": embed_size,
            "hidden_size": hidden_size,
            "feature_dim": feature_dim,
            "num_layers": num_layers,
            "dropout": dropout,
            "pad_idx": pad_idx,
        }

    def forward(
        self,
        images: torch.Tensor,
        captions: torch.Tensor,
    ) -> torch.Tensor:
        """Run full image-to-logits forward pass."""
        features = self.encoder(images)
        return self.decoder(features, captions)

    def forward_features(
        self,
        features: torch.Tensor,
        captions: torch.Tensor,
    ) -> torch.Tensor:
        """Run decoder forward pass using pre-extracted 2048-D ResNet50 features."""
        return self.decoder(features, captions)

    @torch.no_grad()
    def generate_caption(
        self,
        image_tensor: torch.Tensor,
        vocab: Any,
        max_length: int = config.MAX_CAPTION_LENGTH,
        strategy: str = "greedy",
        temperature: float = 1.0,
        top_k: int = 0,
    ) -> Tuple[str, List[int]]:
        """
        Generate a natural-language caption for a single preprocessed image tensor.

        Args:
            image_tensor: Tensor of shape (1, 3, 224, 224) or (3, 224, 224).
            vocab: Vocabulary instance providing `decode(...)`.
            max_length: Maximum number of generated tokens.
            strategy: `"greedy"` or `"sample"`.
            temperature: Sampling temperature when `strategy == "sample"`.
            top_k: Optional top-k cutoff when `strategy == "sample"`.

        Returns:
            Tuple of `(formatted_caption, token_ids)`.
        """
        self.eval()
        if image_tensor.dim() == 3:
            image_tensor = image_tensor.unsqueeze(0)

        device = next(self.decoder.parameters()).device
        image_tensor = image_tensor.to(device)

        features = self.encoder(image_tensor)
        token_ids = self.decoder.generate(
            features=features,
            max_length=max_length,
            start_idx=vocab.start_idx,
            end_idx=vocab.end_idx,
            strategy=strategy,
            temperature=temperature,
            top_k=top_k,
        )
        caption = vocab.decode(token_ids, skip_special_tokens=True)
        return caption, token_ids

    def save_checkpoint(
        self,
        checkpoint_path: Union[str, Path],
        epoch: int,
        optimizer_state: Optional[Dict[str, Any]] = None,
        metrics: Optional[Dict[str, Any]] = None,
    ) -> Path:
        """
        Save decoder weights and model hyperparameters to disk.

        ResNet50 backbone weights are standard ImageNet weights and are not
        duplicated in the checkpoint unless fine-tuned.
        """
        path = Path(checkpoint_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload: Dict[str, Any] = {
            "epoch": epoch,
            "model_config": self.model_config,
            "decoder_state_dict": self.decoder.state_dict(),
            "metrics": metrics or {},
        }
        if self.encoder.trainable:
            payload["encoder_state_dict"] = self.encoder.state_dict()
        if optimizer_state is not None:
            payload["optimizer_state_dict"] = optimizer_state

        torch.save(payload, path)
        return path

    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_path: Union[str, Path],
        device: Optional[torch.device] = None,
        pretrained_encoder: bool = True,
    ) -> Tuple["ImageCaptionModel", Dict[str, Any]]:
        """
        Reconstruct an `ImageCaptionModel` from a saved training checkpoint.

        Returns:
            Tuple of `(model, checkpoint_metadata)`.
        """
        path = Path(checkpoint_path)
        if not path.is_file():
            raise FileNotFoundError(f"Model checkpoint not found at: {path}")

        target_device = device or config.DEVICE
        checkpoint = torch.load(path, map_location=target_device, weights_only=False)

        if "model_config" not in checkpoint or "decoder_state_dict" not in checkpoint:
            raise ValueError(
                f"Invalid checkpoint format at {path}. Expected 'model_config' and 'decoder_state_dict'."
            )

        cfg = checkpoint["model_config"]
        has_custom_encoder = "encoder_state_dict" in checkpoint
        model = cls(
            vocab_size=int(cfg["vocab_size"]),
            embed_size=int(cfg["embed_size"]),
            hidden_size=int(cfg["hidden_size"]),
            feature_dim=int(cfg.get("feature_dim", config.ENCODER_OUTPUT_DIM)),
            num_layers=int(cfg.get("num_layers", config.NUM_LSTM_LAYERS)),
            dropout=float(cfg.get("dropout", config.DROPOUT_RATE)),
            pad_idx=int(cfg.get("pad_idx", config.PAD_IDX)),
            pretrained_encoder=pretrained_encoder,
            trainable_encoder=has_custom_encoder,
        )
        model.decoder.load_state_dict(checkpoint["decoder_state_dict"])
        if has_custom_encoder:
            model.encoder.load_state_dict(checkpoint["encoder_state_dict"])

        model.to(target_device)
        model.eval()
        metadata = {
            "epoch": checkpoint.get("epoch"),
            "metrics": checkpoint.get("metrics", {}),
            "model_config": cfg,
        }
        return model, metadata
