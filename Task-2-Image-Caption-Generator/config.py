"""
Central configuration for the AI Image Caption Generator project.

All filesystem paths, model hyperparameters, training settings, and inference
defaults live here so training, evaluation, and the Streamlit app share one
consistent source of truth.
"""

from pathlib import Path
import torch

# ---------------------------------------------------------------------------
# Project Directories & Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent

DATA_DIR: Path = BASE_DIR / "data" / "flickr8k"
FLICKR_IMAGES_DIR: Path = DATA_DIR / "Images"
FLICKR_CAPTIONS_FILE: Path = DATA_DIR / "captions.txt"
# Alternative classic Flickr8k annotation filename
FLICKR_TOKEN_FILE: Path = DATA_DIR / "Flickr8k.token.txt"

CHECKPOINTS_DIR: Path = BASE_DIR / "checkpoints"
MODEL_CHECKPOINT_PATH: Path = CHECKPOINTS_DIR / "caption_model.pth"
VOCAB_PATH: Path = CHECKPOINTS_DIR / "vocab.pkl"
FEATURES_CACHE_PATH: Path = CHECKPOINTS_DIR / "flickr8k_features.pkl"

SAMPLE_IMAGES_DIR: Path = BASE_DIR / "sample_images"
OUTPUTS_DIR: Path = BASE_DIR / "outputs"

# ---------------------------------------------------------------------------
# Device Configuration
# ---------------------------------------------------------------------------
DEVICE: torch.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------------------------------------------------------
# Image Preprocessing Constants (ImageNet / ResNet50 standard)
# ---------------------------------------------------------------------------
IMAGE_SIZE: tuple[int, int] = (224, 224)
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)

ALLOWED_IMAGE_EXTENSIONS: tuple[str, ...] = ("jpg", "jpeg", "png")
MAX_UPLOAD_SIZE_MB: int = 15
MAX_IMAGE_DIMENSION: int = 8000

# ---------------------------------------------------------------------------
# Vocabulary & Sequence Hyperparameters
# ---------------------------------------------------------------------------
PAD_TOKEN: str = "<pad>"
START_TOKEN: str = "<start>"
END_TOKEN: str = "<end>"
UNK_TOKEN: str = "<unk>"

PAD_IDX: int = 0
START_IDX: int = 1
END_IDX: int = 2
UNK_IDX: int = 3

VOCAB_FREQ_THRESHOLD: int = 5
MAX_CAPTION_LENGTH: int = 40

# ---------------------------------------------------------------------------
# Model Architecture Hyperparameters
# ---------------------------------------------------------------------------
ENCODER_OUTPUT_DIM: int = 2048  # ResNet50 pooled feature dimension
EMBED_SIZE: int = 256
HIDDEN_SIZE: int = 512
NUM_LSTM_LAYERS: int = 1
DROPOUT_RATE: float = 0.3

# ---------------------------------------------------------------------------
# Training & Evaluation Hyperparameters
# ---------------------------------------------------------------------------
BATCH_SIZE: int = 64
NUM_EPOCHS: int = 20
LEARNING_RATE: float = 3e-4
WEIGHT_DECAY: float = 1e-5
GRAD_CLIP_NORM: float = 5.0
TRAIN_SPLIT_RATIO: float = 0.8
VAL_SPLIT_RATIO: float = 0.1
TEST_SPLIT_RATIO: float = 0.1
RANDOM_SEED: int = 42
NUM_WORKERS: int = 0  # Windows-safe default for PyTorch DataLoader
SAVE_EVERY_EPOCHS: int = 1
