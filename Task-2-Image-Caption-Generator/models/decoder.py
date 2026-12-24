"""
LSTM-based sequence decoder for generating image captions from visual features.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch
import torch.nn as nn

import config


class LSTMDecoder(nn.Module):
    """
    Recurrent neural network decoder that maps a 2048-D visual feature vector
    and token history into word probability distributions over the vocabulary.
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
    ) -> None:
        """
        Initialize the LSTM caption decoder.

        Args:
            vocab_size: Total number of tokens in the vocabulary.
            embed_size: Dimensionality of word and projected image embeddings.
            hidden_size: Number of hidden units in the LSTM.
            feature_dim: Input visual feature dimension (2048 for ResNet50).
            num_layers: Number of stacked LSTM layers.
            dropout: Dropout probability applied to embeddings and projected features.
            pad_idx: Vocabulary index used for sequence padding.
        """
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_size = embed_size
        self.hidden_size = hidden_size
        self.feature_dim = feature_dim
        self.num_layers = num_layers
        self.pad_idx = pad_idx

        # Project 2048-D ResNet50 vector into the embedding space.
        # LayerNorm avoids BatchNorm batch_size=1 issues during inference.
        self.feature_projection = nn.Sequential(
            nn.Linear(feature_dim, embed_size),
            nn.LayerNorm(embed_size),
            nn.ReLU(),
            nn.Dropout(dropout),
        )

        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=pad_idx)
        self.embed_dropout = nn.Dropout(dropout)

        lstm_dropout = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=embed_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_dropout,
        )

        self.output_dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(hidden_size, vocab_size)

    def forward(
        self,
        features: torch.Tensor,
        captions: torch.Tensor,
    ) -> torch.Tensor:
        """
        Perform teacher-forced forward pass for training and validation.

        The projected image feature vector is fed at timestep 0 to prime the
        LSTM hidden state, followed by the caption tokens excluding `<end>`
        (i.e. `<start>, w1, w2, ..., wn`). The outputs aligned with those
        caption tokens (`outputs[:, 1:, :]`) predict `w1, w2, ..., <end>`.

        Args:
            features: Image feature tensor of shape (batch_size, feature_dim).
            captions: Token ID tensor of shape (batch_size, seq_len), starting
                with `<start>` and ending with `<end>` / `<pad>`.

        Returns:
            Logits tensor of shape (batch_size, seq_len - 1, vocab_size) aligned
            with `captions[:, 1:]`.
        """
        if captions.size(1) < 2:
            raise ValueError(
                "Caption sequences must have length >= 2 (<start> and at least one target token)."
            )

        # (batch_size, 1, embed_size)
        projected_features = self.feature_projection(features).unsqueeze(1)

        # Exclude the final token so we never feed <end> as an input step.
        input_tokens = captions[:, :-1]
        embeddings = self.embed_dropout(self.embedding(input_tokens))

        # Concatenate visual context at timestep 0: shape (batch_size, seq_len, embed_size)
        lstm_inputs = torch.cat((projected_features, embeddings), dim=1)
        lstm_outputs, _ = self.lstm(lstm_inputs)

        # Slice timesteps 1..seq_len-1 so logits align directly with captions[:, 1:]
        word_outputs = lstm_outputs[:, 1:, :]
        logits = self.fc_out(self.output_dropout(word_outputs))
        return logits

    @torch.no_grad()
    def generate(
        self,
        features: torch.Tensor,
        max_length: int = config.MAX_CAPTION_LENGTH,
        start_idx: int = config.START_IDX,
        end_idx: int = config.END_IDX,
        strategy: str = "greedy",
        temperature: float = 1.0,
        top_k: int = 0,
    ) -> List[int]:
        """
        Generate a sequence of token IDs from a single image feature vector.

        Args:
            features: Feature tensor of shape (1, feature_dim) or (feature_dim,).
            max_length: Maximum number of tokens to generate.
            start_idx: Start-of-sequence token index (`<start>`).
            end_idx: End-of-sequence token index (`<end>`).
            strategy: Decoding strategy, either `"greedy"` (default) or `"sample"`.
            temperature: Softmax temperature used when `strategy == "sample"`.
            top_k: Optional top-k filtering when `strategy == "sample"`.

        Returns:
            List of generated token IDs starting with `start_idx`.
        """
        if features.dim() == 1:
            features = features.unsqueeze(0)
        if features.size(0) != 1:
            raise ValueError(
                f"Expected a single image feature vector (batch=1), got batch={features.size(0)}."
            )

        was_training = self.training
        self.eval()

        try:
            device = features.device
            # Prime LSTM hidden and cell states with the visual feature embedding.
            projected_features = self.feature_projection(features).unsqueeze(1)
            states: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
            _, states = self.lstm(projected_features, states)

            generated_ids: List[int] = [start_idx]
            current_token = torch.tensor([[start_idx]], dtype=torch.long, device=device)

            for _ in range(max_length):
                token_embed = self.embedding(current_token)
                lstm_out, states = self.lstm(token_embed, states)
                logits = self.fc_out(lstm_out.squeeze(1))  # (1, vocab_size)

                # Prevent emitting <pad> as a predicted word.
                logits[:, self.pad_idx] = float("-inf")

                if strategy == "greedy":
                    next_token = logits.argmax(dim=-1)
                elif strategy == "sample":
                    safe_temp = max(float(temperature), 1e-4)
                    scaled_logits = logits / safe_temp
                    if top_k > 0:
                        k = min(int(top_k), scaled_logits.size(-1))
                        top_vals, _ = torch.topk(scaled_logits, k, dim=-1)
                        threshold = top_vals[:, -1].unsqueeze(-1)
                        scaled_logits = scaled_logits.masked_fill(
                            scaled_logits < threshold, float("-inf")
                        )
                    probs = torch.softmax(scaled_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1).squeeze(-1)
                else:
                    raise ValueError(
                        f"Unsupported decoding strategy '{strategy}'. Use 'greedy' or 'sample'."
                    )

                next_id = int(next_token.item())
                generated_ids.append(next_id)

                if next_id == end_idx:
                    break

                current_token = next_token.unsqueeze(0)

            return generated_ids
        finally:
            if was_training:
                self.train()
