"""
Image validation, OpenCV diagnostics, and ResNet50 tensor preprocessing.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, BinaryIO, Dict, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from torchvision import transforms

import config


class ImageValidationError(ValueError):
    """Raised when an uploaded or selected image fails format, size, or integrity checks."""


def get_inference_transform() -> transforms.Compose:
    """Return the standard ImageNet/ResNet50 preprocessing pipeline."""
    return transforms.Compose(
        [
            transforms.Resize(config.IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=config.IMAGENET_MEAN,
                std=config.IMAGENET_STD,
            ),
        ]
    )


def _read_raw_bytes(source: Union[bytes, bytearray, str, Path, BinaryIO]) -> Tuple[bytes, str]:
    """Read image payload bytes and resolve a display filename."""
    if isinstance(source, (bytes, bytearray)):
        return bytes(source), "uploaded_image"
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise ImageValidationError(f"Image file not found: {path}")
        return path.read_bytes(), path.name
    if hasattr(source, "read"):
        name = getattr(source, "name", "uploaded_image")
        if hasattr(source, "seek"):
            source.seek(0)
        data = source.read()
        if hasattr(source, "seek"):
            source.seek(0)
        return data, str(name)
    raise ImageValidationError("Unsupported image input type.")


def validate_and_load_image(
    source: Union[bytes, bytearray, str, Path, BinaryIO],
    filename: Optional[str] = None,
    max_size_mb: int = config.MAX_UPLOAD_SIZE_MB,
    max_dimension: int = config.MAX_IMAGE_DIMENSION,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """
    Validate an uploaded or local image and return an RGB Pillow Image plus metadata.

    Performs extension validation, byte-size bounds checks, Pillow corruption
    verification, EXIF orientation normalization, and OpenCV visual diagnostics.
    """
    raw_bytes, detected_name = _read_raw_bytes(source)
    resolved_name = filename or detected_name

    if not raw_bytes:
        raise ImageValidationError("The uploaded file is empty.")

    size_bytes = len(raw_bytes)
    size_mb = size_bytes / (1024 * 1024)
    if size_mb > max_size_mb:
        raise ImageValidationError(
            f"Image size ({size_mb:.2f} MB) exceeds the {max_size_mb} MB limit."
        )

    ext = Path(resolved_name).suffix.lower().lstrip(".")
    if ext and ext not in config.ALLOWED_IMAGE_EXTENSIONS:
        allowed = ", ".join(e.upper() for e in config.ALLOWED_IMAGE_EXTENSIONS)
        raise ImageValidationError(
            f"Unsupported file extension '.{ext}'. Please upload {allowed} images only."
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as probe_img:
            detected_format = (probe_img.format or "").upper()
            probe_img.verify()
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ImageValidationError(
            "The file appears to be corrupted or is not a valid image."
        ) from exc

    if detected_format not in {"JPEG", "JPG", "PNG"}:
        raise ImageValidationError(
            f"Unsupported image format '{detected_format or 'unknown'}'. "
            "Allowed formats: JPG, JPEG, PNG."
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            transposed = ImageOps.exif_transpose(img)
            width, height = transposed.size
            if width <= 0 or height <= 0:
                raise ImageValidationError("Image has invalid zero dimensions.")
            if width > max_dimension or height > max_dimension:
                raise ImageValidationError(
                    f"Image dimensions ({width}x{height}) exceed the maximum supported "
                    f"resolution of {max_dimension}x{max_dimension} pixels."
                )
            rgb_image = transposed.convert("RGB")
    except ImageValidationError:
        raise
    except Exception as exc:
        raise ImageValidationError("Failed to decode the image pixels.") from exc

    diagnostics = extract_image_diagnostics(rgb_image)
    diagnostics.update(
        {
            "filename": Path(resolved_name).name,
            "format": detected_format,
            "file_size_kb": round(size_bytes / 1024.0, 1),
        }
    )
    return rgb_image, diagnostics


def extract_image_diagnostics(pil_image: Image.Image) -> Dict[str, Any]:
    """
    Use OpenCV to compute image dimensions, brightness, and sharpness metrics.
    """
    rgb_array = np.array(pil_image)
    bgr_array = cv2.cvtColor(rgb_array, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr_array, cv2.COLOR_BGR2GRAY)

    height, width = gray.shape
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))

    return {
        "width": int(width),
        "height": int(height),
        "aspect_ratio": round(width / max(height, 1), 2),
        "mean_brightness": round(brightness, 1),
        "sharpness_score": round(sharpness, 1),
    }


def preprocess_image(pil_image: Image.Image) -> torch.Tensor:
    """
    Resize with OpenCV/Pillow pipeline and normalize into a (1, 3, 224, 224) tensor.
    """
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")

    # Resize smoothly using OpenCV INTER_AREA/INTER_LINEAR before tensor normalization
    rgb_np = np.array(pil_image)
    resized_np = cv2.resize(
        rgb_np,
        config.IMAGE_SIZE,
        interpolation=cv2.INTER_AREA
        if (rgb_np.shape[0] > config.IMAGE_SIZE[0] or rgb_np.shape[1] > config.IMAGE_SIZE[1])
        else cv2.INTER_LINEAR,
    )
    resized_pil = Image.fromarray(resized_np)

    tensor = transforms.ToTensor()(resized_pil)
    normalized = transforms.Normalize(
        mean=config.IMAGENET_MEAN,
        std=config.IMAGENET_STD,
    )(tensor)
    return normalized.unsqueeze(0)
