"""
ResNet50-based visual feature extractor for image captioning.

Removes the final ImageNet classification head from a pretrained ResNet50
network and outputs a 2048-dimensional feature vector per image.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet50_Weights

import config


class ResNetEncoder(nn.Module):
    """
    Convolutional feature extractor backed by ResNet50.

    The final linear classification layer (`fc`) is removed so the network
    outputs the 2048-dimensional global average pooled feature representation.
    Parameters are frozen by default for stable transfer learning and fast
    feature caching.
    """

    def __init__(
        self,
        pretrained: bool = True,
        trainable: bool = False,
    ) -> None:
        """
        Initialize the ResNet50 encoder.

        Args:
            pretrained: Whether to load ImageNet pretrained weights.
            trainable: Whether to fine-tune ResNet50 backbone weights.
        """
        super().__init__()
        weights = ResNet50_Weights.DEFAULT if pretrained else None
        try:
            resnet = models.resnet50(weights=weights)
        except Exception as exc:
            raise RuntimeError(
                "Failed to load pretrained ResNet50 weights from torchvision. "
                "Ensure an internet connection is available on first run or that "
                "the torchvision weight cache is populated."
            ) from exc

        # Remove the final classification layer (fc); keep up to AdaptiveAvgPool2d.
        modules = list(resnet.children())[:-1]
        self.backbone = nn.Sequential(*modules)
        self.output_dim: int = config.ENCODER_OUTPUT_DIM
        self.trainable: bool = trainable

        if not trainable:
            for param in self.backbone.parameters():
                param.requires_grad = False
            self.backbone.eval()

    def train(self, mode: bool = True) -> "ResNetEncoder":
        """Keep frozen backbone in eval mode so BatchNorm running stats stay intact."""
        super().train(mode)
        if not self.trainable:
            self.backbone.eval()
        return self

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        """
        Extract 2048-dimensional feature vectors from a batch of preprocessed images.

        Args:
            images: Tensor of shape (batch_size, 3, 224, 224).

        Returns:
            Tensor of shape (batch_size, 2048).
        """
        if self.trainable:
            features = self.backbone(images)
        else:
            with torch.no_grad():
                features = self.backbone(images)

        # Flatten (batch_size, 2048, 1, 1) -> (batch_size, 2048)
        return features.reshape(features.size(0), -1)
