"""
Text cleaning, tokenization, and vocabulary management for image captioning.
"""

from __future__ import annotations

import pickle
import re
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Union

import config


_NON_ALPHANUMERIC_RE = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_RE = re.compile(r"\s+")


def clean_caption(text: str) -> str:
    """
    Normalize a raw caption string for vocabulary construction and training.

    Converts to lowercase, removes punctuation, drops isolated single-letter
    noise tokens (keeping `'a'`), and collapses repeated whitespace.
    """
    cleaned = text.lower().strip()
    cleaned = _NON_ALPHANUMERIC_RE.sub(" ", cleaned)
    tokens = [tok for tok in _WHITESPACE_RE.split(cleaned) if tok and (len(tok) > 1 or tok == "a")]
    return " ".join(tokens)


def tokenize_caption(text: str) -> List[str]:
    """Clean and split a caption string into word tokens."""
    cleaned = clean_caption(text)
    return cleaned.split() if cleaned else []


class Vocabulary:
    """
    Bidirectional token-to-index vocabulary with special sequence tokens:
    `<pad>`, `<start>`, `<end>`, and `<unk>`.
    """

    def __init__(self, freq_threshold: int = config.VOCAB_FREQ_THRESHOLD) -> None:
        self.freq_threshold: int = freq_threshold
        self.pad_token: str = config.PAD_TOKEN
        self.start_token: str = config.START_TOKEN
        self.end_token: str = config.END_TOKEN
        self.unk_token: str = config.UNK_TOKEN

        self.pad_idx: int = config.PAD_IDX
        self.start_idx: int = config.START_IDX
        self.end_idx: int = config.END_IDX
        self.unk_idx: int = config.UNK_IDX

        self.itos: Dict[int, str] = {
            self.pad_idx: self.pad_token,
            self.start_idx: self.start_token,
            self.end_idx: self.end_token,
            self.unk_idx: self.unk_token,
        }
        self.stoi: Dict[str, int] = {tok: idx for idx, tok in self.itos.items()}

    def __len__(self) -> int:
        return len(self.itos)

    def build_vocabulary(self, captions: Iterable[str]) -> None:
        """
        Populate the vocabulary from an iterable of caption strings.

        Only tokens occurring at least `freq_threshold` times are retained;
        rarer words map to `<unk>`.
        """
        frequencies: Counter[str] = Counter()
        for caption in captions:
            frequencies.update(tokenize_caption(caption))

        next_idx = len(self.itos)
        for word, count in sorted(frequencies.items()):
            if count >= self.freq_threshold and word not in self.stoi:
                self.stoi[word] = next_idx
                self.itos[next_idx] = word
                next_idx += 1

    def numericalize(
        self,
        text: str,
        add_special_tokens: bool = True,
        max_length: Optional[int] = config.MAX_CAPTION_LENGTH,
    ) -> List[int]:
        """
        Convert a caption string into a sequence of vocabulary token IDs.
        """
        tokens = tokenize_caption(text)
        if max_length is not None and add_special_tokens:
            # Reserve 2 slots for <start> and <end>
            tokens = tokens[: max(0, max_length - 2)]
        elif max_length is not None:
            tokens = tokens[:max_length]

        ids = [self.stoi.get(tok, self.unk_idx) for tok in tokens]
        if add_special_tokens:
            return [self.start_idx] + ids + [self.end_idx]
        return ids

    def decode(
        self,
        token_ids: Sequence[int],
        skip_special_tokens: bool = True,
    ) -> str:
        """
        Convert token IDs back into a readable natural-language caption.
        """
        special_indices = {self.pad_idx, self.start_idx, self.end_idx}
        words: List[str] = []

        for raw_idx in token_ids:
            idx = int(raw_idx)
            if idx == self.end_idx and skip_special_tokens:
                break
            if skip_special_tokens and idx in special_indices:
                continue
            word = self.itos.get(idx, self.unk_token)
            if skip_special_tokens and word == self.unk_token:
                continue
            words.append(word)

        if not words:
            return ""

        sentence = " ".join(words).strip()
        sentence = sentence[0].upper() + sentence[1:]
        if not sentence.endswith("."):
            sentence += "."
        return sentence

    def save(self, path: Union[str, Path]) -> Path:
        """Persist vocabulary mappings to disk using pickle."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("wb") as f:
            pickle.dump(
                {
                    "freq_threshold": self.freq_threshold,
                    "itos": self.itos,
                    "stoi": self.stoi,
                },
                f,
            )
        return target

    @classmethod
    def load(cls, path: Union[str, Path]) -> "Vocabulary":
        """Load a saved vocabulary file from disk."""
        target = Path(path)
        if not target.is_file():
            raise FileNotFoundError(f"Vocabulary file not found at: {target}")

        with target.open("rb") as f:
            data = pickle.load(f)

        vocab = cls(freq_threshold=int(data.get("freq_threshold", config.VOCAB_FREQ_THRESHOLD)))
        vocab.itos = {int(k): str(v) for k, v in data["itos"].items()}
        vocab.stoi = {str(k): int(v) for k, v in data["stoi"].items()}
        return vocab
