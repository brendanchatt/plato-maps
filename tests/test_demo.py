"""End-to-end verification of examples/germany_paris_demo.py swap pipeline."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch

from plato_maps import Map, extract_keys

DEMO_PATH = Path(__file__).resolve().parent.parent / "examples" / "germany_paris_demo.py"


def _load_demo_module() -> Any:
    spec = importlib.util.spec_from_file_location("germany_paris_demo", DEMO_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class ToyTokenizer:
    """Word-level tokenizer compatible with germany_paris_demo.py helpers."""

    def __init__(self, vocab: list[str]) -> None:
        self.eos_token = "<eos>"
        self.pad_token = "<pad>"
        self.pad_token_id = 0
        self._tok2id: dict[str, int] = {"<pad>": 0, "<eos>": 1}
        self._id2tok: dict[int, str] = {0: "<pad>", 1: "<eos>"}
        for word in vocab:
            self._add(word)

    def _add(self, word: str) -> int:
        if word not in self._tok2id:
            idx = len(self._tok2id)
            self._tok2id[word] = idx
            self._id2tok[idx] = word
        return self._tok2id[word]

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        del add_special_tokens
        return [self._add(w) for w in text.strip().split()]

    def decode(self, ids: list[int]) -> str:
        return " ".join(self._id2tok[i] for i in ids)

    def __call__(
        self,
        texts: str | list[str],
        *,
        return_tensors: str = "pt",
        padding: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
    ) -> dict[str, torch.Tensor]:
        assert return_tensors == "pt"
        items = [texts] if isinstance(texts, str) else list(texts)
        seqs = [self.encode(t) for t in items]
        if truncation and max_length is not None:
            seqs = [s[:max_length] for s in seqs]
        max_len = max(len(s) for s in seqs)
        ids = [s + [0] * (max_len - len(s)) if padding else s for s in seqs]
        mask = [[1] * len(s) + [0] * (max_len - len(s)) if padding else [1] * len(s) for s in seqs]
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
        }


class IdentityBlock(torch.nn.Module):
    def __init__(self, *, return_tuple: bool = True) -> None:
        super().__init__()
        self.return_tuple = return_tuple
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, hidden: torch.Tensor) -> Any:
        out = hidden + 0.0 * self.dummy
        return (out,) if self.return_tuple else out


class ToyCausalLM(torch.nn.Module):
    """Minimal HF-style causal LM whose layer-1 representations live in a rotated latent space.

    The recipient model's LM head reads the hidden state at the subject position
    (token -2 in "The capital of <Country> is") so swapping the hidden state at
    "Germany" with a mapped donor key for "France" deterministically flips the
    top next-token prediction from "Berlin" to "Paris".
    """

    def __init__(
        self,
        embeddings: torch.Tensor,
        lm_head: torch.Tensor,
        *,
        return_tuple: bool = True,
    ) -> None:
        super().__init__()
        self.embed = torch.nn.Embedding.from_pretrained(embeddings, freeze=True)
        self.lm_head = torch.nn.Parameter(lm_head, requires_grad=False)  # (V, D)
        self.model = SimpleNamespace(
            layers=torch.nn.ModuleList(
                [IdentityBlock(return_tuple=return_tuple), IdentityBlock(return_tuple=return_tuple)]
            )
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        output_hidden_states: bool = False,
    ) -> SimpleNamespace:
        del attention_mask
        h0 = self.embed(input_ids)
        out1 = self.model.layers[0](h0)
        h1 = out1[0] if isinstance(out1, tuple) else out1
        out2 = self.model.layers[1](h1)
        h2 = out2[0] if isinstance(out2, tuple) else out2

        # Final-position logits attend to the subject token at index -2 (when seq_len >= 2).
        subject_idx = -2 if h2.shape[1] >= 2 else -1
        subject_vec = h2[:, subject_idx, :]  # (B, D)
        logits = torch.zeros(h2.shape[0], h2.shape[1], self.lm_head.shape[0], device=h2.device)
        logits[:, -1, :] = subject_vec @ self.lm_head.T
        return SimpleNamespace(
            logits=logits,
            hidden_states=(h0, h1, h2) if output_hidden_states else None,
        )


@pytest.mark.parametrize("return_tuple", [True, False])
def test_germany_paris_demo_end_to_end_swap(tmp_path: Path, return_tuple: bool) -> None:
    demo = _load_demo_module()

    # Verify calibration prompts strictly exclude Germany/Berlin/France/Paris.
    prompts = demo.build_calibration_prompts()
    joined = " ".join(prompts).lower()
    for forbidden in ("germany", "berlin", "france", "paris"):
        assert forbidden not in joined

    # Build shared vocabulary across calibration prompts + target prompts + capitals.
    tok = ToyTokenizer(["The", "capital", "of", "Germany", "France", "is", "Berlin", "Paris"])
    for p in prompts:
        tok.encode(p)

    vocab_size = len(tok._tok2id)
    d_donor, d_recip = 24, 32
    gen = torch.Generator().manual_seed(1234)

    # Shared latent concept table mapped into distinct rotated + scaled model spaces.
    latent = torch.randn(vocab_size, d_donor, generator=gen, dtype=torch.float64)
    u_a, _, vh_a = torch.linalg.svd(
        torch.randn(d_donor, d_donor, generator=gen, dtype=torch.float64), full_matrices=False
    )
    rot_a = u_a @ vh_a
    u_b, _, vh_b = torch.linalg.svd(
        torch.randn(d_recip, d_donor, generator=gen, dtype=torch.float64), full_matrices=False
    )
    rot_b = u_b @ vh_b  # (32, 24), semi-orthogonal

    shift_a = torch.randn(d_donor, generator=gen, dtype=torch.float64)
    shift_b = torch.randn(d_recip, generator=gen, dtype=torch.float64)
    emb_donor = (shift_a + 1.4 * (latent @ rot_a.T)).float()
    emb_recip = (shift_b + 2.7 * (latent @ rot_b.T)).float()

    # Configure recipient LM head: Germany key -> "Berlin", France key -> "Paris".
    lm_head = torch.zeros(vocab_size, d_recip, dtype=torch.float32)
    germany_id = tok.encode("Germany")[0]
    france_id = tok.encode("France")[0]
    berlin_id = tok.encode("Berlin")[0]
    paris_id = tok.encode("Paris")[0]
    lm_head[berlin_id] = emb_recip[germany_id] * 10.0
    lm_head[paris_id] = emb_recip[france_id] * 10.0

    donor_model = ToyCausalLM(emb_donor, torch.zeros(vocab_size, d_donor), return_tuple=return_tuple)
    recip_model = ToyCausalLM(emb_recip, lm_head, return_tuple=return_tuple)

    # 1. Extract paired calibration keys & fit closed-form map.
    keys_a = extract_keys(donor_model, tok, prompts, layer=1, position="last", batch_size=16)
    keys_b = extract_keys(recip_model, tok, prompts, layer=1, position="last", batch_size=16)
    key_map = Map.fit(
        keys_a,
        keys_b,
        source_model="toy-donor",
        target_model="toy-recip",
        source_layer=1,
        target_layer=1,
        extraction="hidden_states[layer], position=last",
    )

    # 2. Save & reload via safetensors to mirror real precomputed map usage.
    map_path = key_map.save(tmp_path / "toy_map.safetensors")
    loaded_map = Map.load(map_path)

    # 3. Extract held-out donor key at "France" and translate to recipient space.
    z_france = extract_keys(
        donor_model, tok, ["The capital of France"], layer=1, position="last"
    )[0]
    z_mapped = loaded_map(z_france)

    # 4. Run baseline vs. swapped recipient forward passes using the demo's actual helpers.
    recip_prompt = "The capital of Germany is"
    baseline = demo.top_next_tokens(recip_model, tok, recip_prompt, top_k=3)
    assert baseline[0][0] == "Berlin"

    recip_ids = tok.encode(recip_prompt)
    swap_idx = demo.find_subsequence_last_index(tok, recip_ids, "Germany")
    recip_blocks = demo.get_transformer_blocks(recip_model)
    swapped = demo.top_next_tokens(
        recip_model,
        tok,
        recip_prompt,
        top_k=3,
        hook_block=recip_blocks[0],
        swap_index=swap_idx,
        replacement_vec=z_mapped,
    )
    assert swapped[0][0] == "Paris"
    assert swapped[0][1] > 0.9
