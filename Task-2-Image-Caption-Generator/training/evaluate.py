"""
BLEU-1 through BLEU-4 evaluation for the trained Image Caption Generator.

Can be imported during training for validation checks or executed directly:
    python -m training.evaluate
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from PIL import Image
from tqdm import tqdm

import config
from models.caption_model import ImageCaptionModel
from training.dataset import (
    discover_flickr8k_paths,
    load_flickr8k_captions,
    split_dataset,
)
from training.vocabulary import Vocabulary, tokenize_caption
from utils.image_processing import get_inference_transform


@torch.no_grad()
def evaluate_bleu(
    model: ImageCaptionModel,
    image_names: Sequence[str],
    image_captions: Dict[str, List[str]],
    vocab: Vocabulary,
    device: torch.device = config.DEVICE,
    features_dict: Optional[Dict[str, torch.Tensor]] = None,
    images_dir: Optional[Path] = None,
    max_length: int = config.MAX_CAPTION_LENGTH,
    show_progress: bool = True,
) -> Dict[str, float]:
    """
    Compute corpus-level BLEU-1, BLEU-2, BLEU-3, and BLEU-4 scores on a dataset split.

    Args:
        model: Trained `ImageCaptionModel`.
        image_names: List of image filenames in the evaluation split.
        image_captions: Mapping from filename to reference caption strings.
        vocab: Loaded `Vocabulary`.
        device: Torch device for inference.
        features_dict: Optional pre-extracted 2048-D feature vectors.
        images_dir: Directory containing raw images if `features_dict` is None.
        max_length: Maximum caption decoding length.
        show_progress: Whether to display a tqdm progress bar.

    Returns:
        Dictionary with keys `bleu_1`, `bleu_2`, `bleu_3`, `bleu_4`, and `num_images`.
    """
    if features_dict is None and images_dir is None:
        raise ValueError("Provide either `features_dict` or `images_dir` for evaluation.")

    model.eval()
    model.to(device)
    transform = get_inference_transform()

    references: List[List[List[str]]] = []
    hypotheses: List[List[str]] = []

    iterator = tqdm(image_names, desc="Evaluating BLEU", unit="img") if show_progress else image_names
    for img_name in iterator:
        refs = [tokenize_caption(c) for c in image_captions.get(img_name, [])]
        refs = [r for r in refs if r]
        if not refs:
            continue

        if features_dict is not None and img_name in features_dict:
            feat = features_dict[img_name].unsqueeze(0).to(device)
            token_ids = model.decoder.generate(
                features=feat,
                max_length=max_length,
                start_idx=vocab.start_idx,
                end_idx=vocab.end_idx,
                strategy="greedy",
            )
            predicted_caption = vocab.decode(token_ids, skip_special_tokens=True)
        else:
            img_path = Path(images_dir) / img_name  # type: ignore[arg-type]
            with Image.open(img_path) as img:
                img_tensor = transform(img.convert("RGB")).unsqueeze(0).to(device)
            predicted_caption, _ = model.generate_caption(
                img_tensor,
                vocab=vocab,
                max_length=max_length,
                strategy="greedy",
            )

        hyp_tokens = tokenize_caption(predicted_caption)
        references.append(refs)
        hypotheses.append(hyp_tokens)

    if not hypotheses:
        raise ValueError("No valid evaluation samples were available for BLEU scoring.")

    smoothing = SmoothingFunction().method1
    bleu_1 = float(
        corpus_bleu(references, hypotheses, weights=(1.0, 0.0, 0.0, 0.0), smoothing_function=smoothing)
    )
    bleu_2 = float(
        corpus_bleu(references, hypotheses, weights=(0.5, 0.5, 0.0, 0.0), smoothing_function=smoothing)
    )
    bleu_3 = float(
        corpus_bleu(
            references,
            hypotheses,
            weights=(1 / 3, 1 / 3, 1 / 3, 0.0),
            smoothing_function=smoothing,
        )
    )
    bleu_4 = float(
        corpus_bleu(
            references,
            hypotheses,
            weights=(0.25, 0.25, 0.25, 0.25),
            smoothing_function=smoothing,
        )
    )

    return {
        "bleu_1": round(bleu_1, 4),
        "bleu_2": round(bleu_2, 4),
        "bleu_3": round(bleu_3, 4),
        "bleu_4": round(bleu_4, 4),
        "num_images": len(hypotheses),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained caption model using BLEU scores.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=config.MODEL_CHECKPOINT_PATH,
        help="Path to the saved model checkpoint (.pth).",
    )
    parser.add_argument(
        "--vocab",
        type=Path,
        default=config.VOCAB_PATH,
        help="Path to the saved vocabulary file (.pkl).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=config.DATA_DIR,
        help="Path to the Flickr8k dataset directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=config.OUTPUTS_DIR / "evaluation_results.json",
        help="Where to write BLEU evaluation metrics JSON.",
    )
    args = parser.parse_args()

    vocab = Vocabulary.load(args.vocab)
    model, metadata = ImageCaptionModel.from_checkpoint(args.checkpoint, device=config.DEVICE)
    images_dir, captions_file = discover_flickr8k_paths(args.data_dir)
    image_captions = load_flickr8k_captions(captions_file, images_dir)
    _, _, test_images = split_dataset(list(image_captions.keys()))

    scores = evaluate_bleu(
        model=model,
        image_names=test_images,
        image_captions=image_captions,
        vocab=vocab,
        device=config.DEVICE,
        images_dir=images_dir,
    )

    results = {
        "checkpoint": str(args.checkpoint),
        "epoch": metadata.get("epoch"),
        "split": "test",
        **scores,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("BLEU Evaluation Results (Test Split):")
    print(f"  Images evaluated : {results['num_images']}")
    print(f"  BLEU-1           : {results['bleu_1']:.4f}")
    print(f"  BLEU-2           : {results['bleu_2']:.4f}")
    print(f"  BLEU-3           : {results['bleu_3']:.4f}")
    print(f"  BLEU-4           : {results['bleu_4']:.4f}")
    print(f"Saved results to   : {args.output}")


if __name__ == "__main__":
    main()
