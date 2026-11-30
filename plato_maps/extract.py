"""Hidden-state key extraction helper for Hugging Face Transformers models."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal

import torch
from torch import Tensor

Position = int | Literal["last", "first", "mean"]


@torch.no_grad()
def extract_keys(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    layer: int,
    position: Position = "last",
    *,
    batch_size: int = 8,
    max_length: int | None = None,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = torch.float32,
) -> Tensor:
    """Extract hidden-state key vectors from a Transformers model.

    Runs forward passes with gradients disabled and extracts one hidden vector per
    input text from ``outputs.hidden_states[layer]``.

    Args:
        model: A Hugging Face causal/encoder model supporting ``output_hidden_states=True``.
        tokenizer: Matching Hugging Face tokenizer.
        texts: Sequence of prompt strings to extract keys for.
        layer: Index into ``outputs.hidden_states`` (Hugging Face convention: ``0`` is
            embeddings, ``1`` is block 0 output, ..., ``-1`` is the final layer).
        position: Token position to extract from each unpadded sequence:
            ``"last"`` (default, final non-padding token), ``"first"``, ``"mean"``
            (mean pool over non-padding tokens), or an integer index (supports negative
            indexing relative to unpadded sequence length, e.g. ``-1`` == ``"last"``).
        batch_size: Number of texts per forward pass (default: ``8``).
        max_length: Optional maximum token length for truncation.
        device: Device to place inputs on. Defaults to the model's parameter device.
        dtype: Output tensor dtype on CPU (default: ``torch.float32``). Pass ``None``
            to preserve the model's hidden-state dtype.

    Returns:
        A 2D tensor of shape ``(len(texts), hidden_size)`` on CPU.
    """
    if not texts:
        raise ValueError("texts must be a non-empty sequence of strings.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if isinstance(position, bool) or (
        isinstance(position, str) and position not in {"last", "first", "mean"}
    ):
        raise ValueError(
            f"position must be 'last', 'first', 'mean', or an int, got {position!r}"
        )

    target_device = _resolve_model_device(model, device)
    was_training = bool(getattr(model, "training", False))
    if was_training and hasattr(model, "eval"):
        model.eval()

    # Handle causal LM tokenizers that lack a pad_token without mutating permanently.
    orig_pad_token = getattr(tokenizer, "pad_token", None)
    orig_pad_token_id = getattr(tokenizer, "pad_token_id", None)
    patched_pad = False
    effective_batch_size = batch_size

    if effective_batch_size > 1 and len(texts) > 1 and orig_pad_token_id is None:
        eos_token = getattr(tokenizer, "eos_token", None)
        if eos_token is not None:
            tokenizer.pad_token = eos_token
            patched_pad = True
        else:
            effective_batch_size = 1

    collected: list[Tensor] = []
    try:
        text_list = list(texts)
        for start in range(0, len(text_list), effective_batch_size):
            batch_texts = text_list[start : start + effective_batch_size]
            tok_kwargs: dict[str, Any] = {
                "return_tensors": "pt",
                "padding": len(batch_texts) > 1,
            }
            if max_length is not None:
                tok_kwargs["truncation"] = True
                tok_kwargs["max_length"] = max_length

            encoded = tokenizer(batch_texts, **tok_kwargs)
            model_inputs = {
                k: v.to(target_device) if isinstance(v, Tensor) else v
                for k, v in encoded.items()
            }

            outputs = model(**model_inputs, output_hidden_states=True)
            hidden_states = getattr(outputs, "hidden_states", None)
            if hidden_states is None:
                raise RuntimeError(
                    "Model output did not include `hidden_states`. "
                    "Ensure the model supports `output_hidden_states=True`."
                )

            num_states = len(hidden_states)
            if layer < -num_states or layer >= num_states:
                raise IndexError(
                    f"layer={layer} is out of range for model with {num_states} hidden states "
                    f"(valid range: [{-num_states}, {num_states - 1}])."
                )

            layer_hidden: Tensor = hidden_states[layer]  # (B, T, D)
            attention_mask = model_inputs.get("attention_mask")
            if attention_mask is None:
                attention_mask = torch.ones(
                    layer_hidden.shape[:2],
                    dtype=torch.long,
                    device=layer_hidden.device,
                )

            batch_vecs = _pool_positions(layer_hidden, attention_mask, position)
            batch_vecs = batch_vecs.detach().cpu()
            if dtype is not None:
                batch_vecs = batch_vecs.to(dtype=dtype)
            collected.append(batch_vecs)
    finally:
        if patched_pad:
            tokenizer.pad_token = orig_pad_token
        if was_training and hasattr(model, "train"):
            model.train()

    return torch.cat(collected, dim=0)


def _resolve_model_device(model: Any, device: str | torch.device | None) -> torch.device:
    """Determine target device from explicit argument or model parameters."""
    if device is not None:
        return torch.device(device)
    model_device = getattr(model, "device", None)
    if model_device is not None:
        return torch.device(model_device)
    params = getattr(model, "parameters", None)
    if callable(params):
        try:
            first_param = next(params())
            return first_param.device
        except StopIteration:
            pass
    return torch.device("cpu")


def _pool_positions(
    hidden: Tensor,
    attention_mask: Tensor,
    position: Position,
) -> Tensor:
    """Extract one vector per batch item, robust to left- and right-padding."""
    batch_size = hidden.shape[0]
    vecs: list[Tensor] = []

    for i in range(batch_size):
        valid_indices = torch.nonzero(attention_mask[i] > 0, as_tuple=False).squeeze(-1)
        if valid_indices.numel() == 0:
            raise ValueError(f"Sequence at batch index {i} has zero active tokens in attention_mask.")

        if position == "last":
            idx = int(valid_indices[-1].item())
            vecs.append(hidden[i, idx])
        elif position == "first":
            idx = int(valid_indices[0].item())
            vecs.append(hidden[i, idx])
        elif position == "mean":
            vecs.append(hidden[i, valid_indices].mean(dim=0))
        else:
            seq_len = int(valid_indices.numel())
            if position < -seq_len or position >= seq_len:
                raise IndexError(
                    f"position={position} out of range for sequence of length {seq_len}"
                )
            idx = int(valid_indices[position].item())
            vecs.append(hidden[i, idx])

    return torch.stack(vecs, dim=0)
