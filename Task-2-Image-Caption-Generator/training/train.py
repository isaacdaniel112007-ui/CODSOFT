"""
Training pipeline for the ResNet50 + LSTM Image Caption Generator on Flickr8k.

Run from the project root directory:
    python -m training.train
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from models.caption_model import ImageCaptionModel
from training.dataset import (
    CaptionCollate,
    Flickr8kFeatureDataset,
    Flickr8kImageDataset,
    discover_flickr8k_paths,
    extract_and_cache_features,
    load_flickr8k_captions,
    split_dataset,
)
from training.evaluate import evaluate_bleu
from training.vocabulary import Vocabulary
from utils.image_processing import get_inference_transform


def set_seed(seed: int = config.RANDOM_SEED) -> None:
    """Set random seeds for reproducible training splits and weight initialization."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(
    model: ImageCaptionModel,
    dataloader: DataLoader,
    criterion: nn.Module,
    optimizer: Optional[torch.optim.Optimizer],
    device: torch.device,
    use_cached_features: bool,
    is_train: bool,
    grad_clip: float = config.GRAD_CLIP_NORM,
) -> float:
    """Run one training or validation epoch and return average token cross-entropy loss."""
    if is_train:
        model.train()
    else:
        model.eval()

    total_loss = 0.0
    total_batches = 0

    context = torch.enable_grad() if is_train else torch.no_grad()
    desc = "Train" if is_train else "Val"

    with context:
        for inputs, captions in tqdm(dataloader, desc=desc, leave=False, unit="batch"):
            inputs = inputs.to(device)
            captions = captions.to(device)

            if use_cached_features:
                logits = model.forward_features(inputs, captions)
            else:
                logits = model(inputs, captions)

            targets = captions[:, 1:]  # Align with teacher-forced predictions
            loss = criterion(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
            )

            if is_train and optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.decoder.parameters(), max_norm=grad_clip)
                optimizer.step()

            total_loss += float(loss.item())
            total_batches += 1

    return total_loss / max(total_batches, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the ResNet50 + LSTM Image Caption Generator on Flickr8k."
    )
    parser.add_argument("--data-dir", type=Path, default=config.DATA_DIR)
    parser.add_argument("--epochs", type=int, default=config.NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=config.BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=config.LEARNING_RATE)
    parser.add_argument("--embed-size", type=int, default=config.EMBED_SIZE)
    parser.add_argument("--hidden-size", type=int, default=config.HIDDEN_SIZE)
    parser.add_argument("--num-layers", type=int, default=config.NUM_LSTM_LAYERS)
    parser.add_argument("--dropout", type=float, default=config.DROPOUT_RATE)
    parser.add_argument("--freq-threshold", type=int, default=config.VOCAB_FREQ_THRESHOLD)
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="Disable ResNet50 feature caching and run images through ResNet50 every epoch.",
    )
    parser.add_argument(
        "--checkpoint-path",
        type=Path,
        default=config.MODEL_CHECKPOINT_PATH,
    )
    parser.add_argument("--vocab-path", type=Path, default=config.VOCAB_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(config.RANDOM_SEED)
    device = config.DEVICE
    print(f"Using compute device: {device}")

    try:
        images_dir, captions_file = discover_flickr8k_paths(args.data_dir)
    except FileNotFoundError as exc:
        print(f"\n[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading Flickr8k captions from: {captions_file}")
    image_captions = load_flickr8k_captions(captions_file, images_dir)
    all_images = list(image_captions.keys())
    train_images, val_images, test_images = split_dataset(all_images)
    print(
        f"Dataset split -> Train: {len(train_images)} | "
        f"Val: {len(val_images)} | Test: {len(test_images)} images"
    )

    # Build vocabulary strictly from training captions to avoid test leakage.
    train_captions_flat = [
        caption for img in train_images for caption in image_captions[img]
    ]
    vocab = Vocabulary(freq_threshold=args.freq_threshold)
    vocab.build_vocabulary(train_captions_flat)
    vocab.save(args.vocab_path)
    print(f"Vocabulary built ({len(vocab)} tokens) and saved to: {args.vocab_path}")

    model = ImageCaptionModel(
        vocab_size=len(vocab),
        embed_size=args.embed_size,
        hidden_size=args.hidden_size,
        feature_dim=config.ENCODER_OUTPUT_DIM,
        num_layers=args.num_layers,
        dropout=args.dropout,
        pad_idx=vocab.pad_idx,
        pretrained_encoder=True,
        trainable_encoder=False,
    ).to(device)

    use_cached_features = not args.no_cache
    features_dict: Optional[Dict[str, torch.Tensor]] = None
    transform = get_inference_transform()

    if use_cached_features:
        print("Preparing 2048-D ResNet50 visual features...")
        features_dict = extract_and_cache_features(
            image_names=all_images,
            images_dir=images_dir,
            encoder=model.encoder,
            transform=transform,
            device=device,
            cache_path=config.FEATURES_CACHE_PATH,
            batch_size=args.batch_size,
        )
        train_dataset = Flickr8kFeatureDataset(
            train_images, image_captions, features_dict, vocab
        )
        val_dataset = Flickr8kFeatureDataset(
            val_images, image_captions, features_dict, vocab
        )
    else:
        train_dataset = Flickr8kImageDataset(
            train_images, images_dir, image_captions, vocab, transform
        )
        val_dataset = Flickr8kImageDataset(
            val_images, images_dir, image_captions, vocab, transform
        )

    collate_fn = CaptionCollate(pad_idx=vocab.pad_idx)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        collate_fn=collate_fn,
    )

    criterion = nn.CrossEntropyLoss(ignore_index=vocab.pad_idx)
    optimizer = torch.optim.AdamW(
        model.decoder.parameters(),
        lr=args.lr,
        weight_decay=config.WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    best_val_loss = float("inf")
    history: List[Dict[str, float]] = []

    config.OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    history_path = config.OUTPUTS_DIR / "training_history.csv"

    print("\nStarting LSTM decoder training...")
    for epoch in range(1, args.epochs + 1):
        train_loss = run_epoch(
            model=model,
            dataloader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            use_cached_features=use_cached_features,
            is_train=True,
        )
        val_loss = run_epoch(
            model=model,
            dataloader=val_loader,
            criterion=criterion,
            optimizer=None,
            device=device,
            use_cached_features=use_cached_features,
            is_train=False,
        )
        scheduler.step(val_loss)

        val_bleu = evaluate_bleu(
            model=model,
            image_names=val_images,
            image_captions=image_captions,
            vocab=vocab,
            device=device,
            features_dict=features_dict,
            images_dir=None if use_cached_features else images_dir,
            show_progress=False,
        )

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "val_loss": round(val_loss, 4),
            "val_bleu_1": val_bleu["bleu_1"],
            "val_bleu_2": val_bleu["bleu_2"],
            "val_bleu_3": val_bleu["bleu_3"],
            "val_bleu_4": val_bleu["bleu_4"],
        }
        history.append(epoch_record)

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} | "
            f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
            f"BLEU-1: {val_bleu['bleu_1']:.4f} | BLEU-4: {val_bleu['bleu_4']:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_checkpoint(
                checkpoint_path=args.checkpoint_path,
                epoch=epoch,
                optimizer_state=optimizer.state_dict(),
                metrics=epoch_record,
            )
            print(f"  -> Saved new best checkpoint to {args.checkpoint_path}")

        model.save_checkpoint(
            checkpoint_path=config.CHECKPOINTS_DIR / "last_caption_model.pth",
            epoch=epoch,
            optimizer_state=optimizer.state_dict(),
            metrics=epoch_record,
        )

    # Save training curve metrics
    if history:
        with history_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
            writer.writeheader()
            writer.writerows(history)
        print(f"\nTraining history saved to: {history_path}")

    # Final evaluation on held-out test split using the best saved checkpoint
    best_model, best_meta = ImageCaptionModel.from_checkpoint(
        args.checkpoint_path, device=device
    )
    test_scores = evaluate_bleu(
        model=best_model,
        image_names=test_images,
        image_captions=image_captions,
        vocab=vocab,
        device=device,
        features_dict=features_dict,
        images_dir=None if use_cached_features else images_dir,
        show_progress=True,
    )
    eval_path = config.OUTPUTS_DIR / "evaluation_results.json"
    eval_payload = {
        "checkpoint": str(args.checkpoint_path),
        "best_epoch": best_meta.get("epoch"),
        "split": "test",
        **test_scores,
    }
    with eval_path.open("w", encoding="utf-8") as f:
        json.dump(eval_payload, f, indent=2)

    print("\nTraining complete! Held-out Test Split BLEU Scores:")
    print(
        f"  BLEU-1: {test_scores['bleu_1']:.4f} | BLEU-2: {test_scores['bleu_2']:.4f} | "
        f"BLEU-3: {test_scores['bleu_3']:.4f} | BLEU-4: {test_scores['bleu_4']:.4f}"
    )
    print(f"Evaluation report saved to: {eval_path}")


if __name__ == "__main__":
    main()
