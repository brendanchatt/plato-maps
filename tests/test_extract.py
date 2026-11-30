"""Tests for plato_maps.extract.extract_keys."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from plato_maps import extract_keys


class DummyTokenizer:
    """Lightweight HuggingFace-compatible tokenizer mock supporting left/right padding."""

    def __init__(
        self,
        *,
        padding_side: str = "right",
        has_pad_token: bool = True,
    ) -> None:
        self.padding_side = padding_side
        self.eos_token = "<eos>"
        self.pad_token = "<pad>" if has_pad_token else None

    @property
    def pad_token_id(self) -> int | None:
        return 0 if self.pad_token is not None else None

    def __call__(
        self,
        texts: list[str],
        *,
        return_tensors: str = "pt",
        padding: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
    ) -> dict[str, torch.Tensor]:
        assert return_tensors == "pt"
        # Encode each whitespace-delimited word as a deterministic positive token ID.
        seqs = [[(abs(hash(tok)) % 97) + 1 for tok in t.split()] for t in texts]
        if truncation and max_length is not None:
            seqs = [s[:max_length] for s in seqs]

        max_len = max(len(s) for s in seqs)
        input_ids: list[list[int]] = []
        attention_mask: list[list[int]] = []

        for s in seqs:
            pad_n = max_len - len(s) if padding else 0
            if self.padding_side == "right":
                input_ids.append(s + [0] * pad_n)
                attention_mask.append([1] * len(s) + [0] * pad_n)
            else:
                input_ids.append([0] * pad_n + s)
                attention_mask.append([0] * pad_n + [1] * len(s))

        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        }


class DummyModel(torch.nn.Module):
    """Lightweight causal LM mock whose hidden states are deterministic functions of tokens."""

    def __init__(self, hidden_size: int = 16, num_layers: int = 3) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding(100, hidden_size)
        self.num_layers = num_layers

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool = False,
        **_: Any,
    ) -> SimpleNamespace:
        base = self.embed(input_ids)
        if not output_hidden_states:
            return SimpleNamespace(hidden_states=None)
        # Distinct deterministic representation per layer index 0..num_layers
        hidden_states = tuple(base * (layer_idx + 1) for layer_idx in range(self.num_layers + 1))
        return SimpleNamespace(hidden_states=hidden_states)


class TestExtractKeys:
    def test_right_and_left_padding_produce_identical_last_keys(self) -> None:
        torch.manual_seed(0)
        model = DummyModel(hidden_size=12, num_layers=3)
        texts = [
            "France",
            "The capital of Germany",
            "A much longer sentence about Tokyo Japan",
            "Spain",
        ]

        tok_right = DummyTokenizer(padding_side="right")
        tok_left = DummyTokenizer(padding_side="left")

        keys_right = extract_keys(model, tok_right, texts, layer=2, position="last", batch_size=2)
        keys_left = extract_keys(model, tok_left, texts, layer=2, position="last", batch_size=2)
        keys_single = extract_keys(model, tok_right, texts, layer=2, position="last", batch_size=1)

        assert keys_right.shape == (4, 12)
        assert not keys_right.requires_grad
        assert torch.allclose(keys_right, keys_left, atol=1e-6)
        assert torch.allclose(keys_right, keys_single, atol=1e-6)

    def test_positions_first_mean_and_int(self) -> None:
        torch.manual_seed(1)
        model = DummyModel(hidden_size=8, num_layers=2)
        tok = DummyTokenizer(padding_side="right")
        texts = ["alpha beta gamma", "delta"]

        k_last = extract_keys(model, tok, texts, layer=-1, position="last")
        k_neg1 = extract_keys(model, tok, texts, layer=-1, position=-1)
        assert torch.allclose(k_last, k_neg1)

        k_first = extract_keys(model, tok, texts, layer=1, position="first")
        k_zero = extract_keys(model, tok, texts, layer=1, position=0)
        assert torch.allclose(k_first, k_zero)

        k_mean = extract_keys(model, tok, texts, layer=1, position="mean")
        # For single-token "delta", mean == first == last
        assert torch.allclose(k_mean[1], k_first[1])

    def test_missing_pad_token_restored_cleanly(self) -> None:
        model = DummyModel(hidden_size=8, num_layers=2)
        model.train()
        tok = DummyTokenizer(has_pad_token=False)
        assert tok.pad_token is None

        keys = extract_keys(model, tok, ["hello world", "hi"], layer=1, batch_size=2)
        assert keys.shape == (2, 8)
        assert tok.pad_token is None
        assert model.training is True

    def test_error_conditions(self) -> None:
        model = DummyModel(hidden_size=8, num_layers=2)
        tok = DummyTokenizer()

        with pytest.raises(ValueError, match="non-empty"):
            extract_keys(model, tok, [], layer=1)

        with pytest.raises(IndexError, match="out of range"):
            extract_keys(model, tok, ["hello"], layer=10)

        with pytest.raises(ValueError, match="position must be"):
            extract_keys(model, tok, ["hello"], layer=1, position="middle")  # type: ignore[arg-type]
