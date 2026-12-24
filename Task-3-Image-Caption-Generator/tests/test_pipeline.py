"""
Offline-safe unit and integration tests for the AI Image Caption Generator.
"""

from __future__ import annotations

import ast
import io
import tempfile
import unittest
from pathlib import Path

import torch
from PIL import Image

import config
from models.caption_model import ImageCaptionModel
from training.dataset import CaptionCollate, Flickr8kFeatureDataset, split_dataset
from training.evaluate import evaluate_bleu
from training.vocabulary import Vocabulary, clean_caption, tokenize_caption
from utils.caption_generator import (
    CaptionGeneratorService,
    check_artifacts_status,
    format_caption_download_text,
)
from utils.image_processing import (
    ImageValidationError,
    preprocess_image,
    validate_and_load_image,
)


class TestVocabulary(unittest.TestCase):
    def test_clean_and_tokenize(self) -> None:
        raw = "  A brown dog's running, across the field! 2 "
        cleaned = clean_caption(raw)
        self.assertEqual(cleaned, "a brown dog running across the field")
        self.assertEqual(
            tokenize_caption(raw),
            ["a", "brown", "dog", "running", "across", "the", "field"],
        )

    def test_build_numericalize_decode_and_persistence(self) -> None:
        captions = [
            "a dog runs on grass",
            "a dog jumps on grass",
            "a cat sleeps on sofa",
        ]
        vocab = Vocabulary(freq_threshold=2)
        vocab.build_vocabulary(captions)

        self.assertIn("dog", vocab.stoi)
        self.assertIn("grass", vocab.stoi)
        self.assertNotIn("sleeps", vocab.stoi)  # freq=1 -> <unk>

        ids = vocab.numericalize("a dog sleeps", add_special_tokens=True)
        self.assertEqual(ids[0], config.START_IDX)
        self.assertEqual(ids[-1], config.END_IDX)
        self.assertEqual(ids[2], vocab.stoi["dog"])
        self.assertEqual(ids[3], config.UNK_IDX)

        decoded = vocab.decode(ids, skip_special_tokens=True)
        self.assertEqual(decoded, "A dog.")

        with tempfile.TemporaryDirectory() as tmpdir:
            vocab_file = Path(tmpdir) / "vocab.pkl"
            vocab.save(vocab_file)
            loaded = Vocabulary.load(vocab_file)
            self.assertEqual(len(loaded), len(vocab))
            self.assertEqual(loaded.stoi, vocab.stoi)


class TestModelAndDataset(unittest.TestCase):
    def setUp(self) -> None:
        self.vocab = Vocabulary(freq_threshold=1)
        self.vocab.build_vocabulary(
            [
                "a dog runs on grass",
                "two kids play soccer",
            ]
        )

    def test_model_forward_and_checkpoint_roundtrip(self) -> None:
        model = ImageCaptionModel(
            vocab_size=len(self.vocab),
            embed_size=32,
            hidden_size=64,
            num_layers=1,
            dropout=0.1,
            pretrained_encoder=False,
        )

        batch_images = torch.randn(2, 3, 224, 224)
        captions = torch.tensor(
            [
                self.vocab.numericalize("a dog runs on grass"),
                self.vocab.numericalize("two kids play soccer") + [config.PAD_IDX],
            ],
            dtype=torch.long,
        )
        logits = model(batch_images, captions)
        self.assertEqual(logits.shape, (2, captions.size(1) - 1, len(self.vocab)))

        # Test greedy & sample generation
        caption_greedy, ids_greedy = model.generate_caption(
            batch_images[0], vocab=self.vocab, max_length=10, strategy="greedy"
        )
        self.assertIsInstance(caption_greedy, str)
        self.assertGreaterEqual(len(ids_greedy), 2)

        caption_sample, ids_sample = model.generate_caption(
            batch_images[0],
            vocab=self.vocab,
            max_length=10,
            strategy="sample",
            temperature=0.8,
            top_k=5,
        )
        self.assertIsInstance(caption_sample, str)
        self.assertGreaterEqual(len(ids_sample), 2)

        # Save & reload checkpoint
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "caption_model.pth"
            vocab_path = Path(tmpdir) / "vocab.pkl"
            self.vocab.save(vocab_path)
            model.save_checkpoint(
                ckpt_path,
                epoch=3,
                metrics={"val_loss": 1.23, "val_bleu_4": 0.15},
            )

            reloaded, meta = ImageCaptionModel.from_checkpoint(
                ckpt_path, device=torch.device("cpu"), pretrained_encoder=False
            )
            # When testing with an un-pretrained random encoder, copy its weights
            # so both forward passes see identical visual features.
            reloaded.encoder.load_state_dict(model.encoder.state_dict())
            self.assertEqual(meta["epoch"], 3)
            self.assertEqual(meta["metrics"]["val_bleu_4"], 0.15)
            reloaded_caption, _ = reloaded.generate_caption(
                batch_images[0], vocab=self.vocab, max_length=10
            )
            self.assertEqual(reloaded_caption, caption_greedy)

    def test_dataset_collate_and_bleu(self) -> None:
        image_names = ["img1.jpg", "img2.jpg", "img3.jpg", "img4.jpg", "img5.jpg"]
        train, val, test = split_dataset(image_names, train_ratio=0.6, val_ratio=0.2, seed=42)
        self.assertEqual(len(train) + len(val) + len(test), 5)

        features = {name: torch.randn(config.ENCODER_OUTPUT_DIM) for name in image_names}
        captions_map = {
            "img1.jpg": ["a dog runs on grass"],
            "img2.jpg": ["two kids play soccer"],
        }
        ds = Flickr8kFeatureDataset(["img1.jpg", "img2.jpg"], captions_map, features, self.vocab)
        collate = CaptionCollate(pad_idx=self.vocab.pad_idx)
        feats_batch, caps_batch = collate([ds[0], ds[1]])
        self.assertEqual(feats_batch.shape, (2, config.ENCODER_OUTPUT_DIM))
        self.assertEqual(caps_batch.size(0), 2)

        model = ImageCaptionModel(
            vocab_size=len(self.vocab),
            embed_size=32,
            hidden_size=64,
            pretrained_encoder=False,
        )
        scores = evaluate_bleu(
            model=model,
            image_names=["img1.jpg", "img2.jpg"],
            image_captions=captions_map,
            vocab=self.vocab,
            device=torch.device("cpu"),
            features_dict=features,
            show_progress=False,
        )
        self.assertIn("bleu_1", scores)
        self.assertIn("bleu_4", scores)
        self.assertEqual(scores["num_images"], 2)


class TestImageProcessingAndService(unittest.TestCase):
    def test_validate_preprocess_and_errors(self) -> None:
        img = Image.new("RGB", (320, 240), color=(40, 120, 200))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        valid_bytes = buf.getvalue()

        loaded, diagnostics = validate_and_load_image(valid_bytes, filename="test.png")
        self.assertEqual(loaded.size, (320, 240))
        self.assertEqual(diagnostics["format"], "PNG")
        tensor = preprocess_image(loaded)
        self.assertEqual(tensor.shape, (1, 3, 224, 224))

        with self.assertRaises(ImageValidationError):
            validate_and_load_image(valid_bytes, filename="bad.gif")

        with self.assertRaises(ImageValidationError):
            validate_and_load_image(b"not-an-image", filename="corrupt.jpg")

    def test_missing_checkpoint_status_and_download_text(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            missing_ckpt = Path(tmpdir) / "missing.pth"
            missing_vocab = Path(tmpdir) / "missing.pkl"
            ok, msg = check_artifacts_status(missing_ckpt, missing_vocab)
            self.assertFalse(ok)
            self.assertIn("training.train", msg)

            with self.assertRaises(FileNotFoundError):
                CaptionGeneratorService(missing_ckpt, missing_vocab)

        from utils.caption_generator import CaptionPrediction

        pred = CaptionPrediction(
            caption="A brown dog runs on grass.",
            token_ids=[1, 4, 5, 2],
            inference_time_ms=18.4,
            strategy="greedy",
            device="cpu",
            timestamp="2026-12-17 14:00:00",
        )
        txt = format_caption_download_text("dog.jpg", pred, {"width": 640, "height": 480})
        self.assertIn("A brown dog runs on grass.", txt)
        self.assertIn("640 x 480 px", txt)

    def test_app_syntax_valid(self) -> None:
        app_path = Path(__file__).resolve().parent.parent / "app.py"
        source = app_path.read_text(encoding="utf-8")
        ast.parse(source)


if __name__ == "__main__":
    unittest.main()
