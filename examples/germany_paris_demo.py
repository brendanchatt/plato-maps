"""Classic Germany -> Paris cross-model fact-swap demo using Plato's Key maps.

Reproduces the core intervention from Hazy Research's "Plato's Key" blog post:
1. Extract paired middle-layer hidden states ("keys") from a frozen donor LLM
   and a frozen recipient LLM on a small set of calibration prompts (excluding
   Germany and France).
2. Fit a closed-form orthogonal Procrustes + global scale map (`Map.fit`), or
   load a precomputed `.safetensors` map from disk / Hugging Face Hub.
3. Take the donor model's hidden state at "France", map it into the recipient's
   representation space, and swap it into the recipient model at the "Germany"
   token while prompting "The capital of Germany is".
4. Watch the recipient's top next-token prediction flip from "Berlin" to "Paris".

Requires:
    pip install "plato-maps[transformers]"

Examples:
    # Fit a map on the fly and run the swap:
    python examples/germany_paris_demo.py \\
        --donor Qwen/Qwen2.5-1.5B \\
        --recipient HuggingFaceTB/SmolLM2-1.7B

    # Save the fitted map for reuse or upload to Hugging Face Hub:
    python examples/germany_paris_demo.py \\
        --donor Qwen/Qwen2.5-1.5B \\
        --recipient HuggingFaceTB/SmolLM2-1.7B \\
        --save-map maps/qwen1.5b_to_smollm1.7b.safetensors

    # Load a precomputed local map (skipping calibration):
    python examples/germany_paris_demo.py \\
        --donor Qwen/Qwen2.5-1.5B \\
        --recipient HuggingFaceTB/SmolLM2-1.7B \\
        --map maps/qwen1.5b_to_smollm1.7b.safetensors
"""

from __future__ import annotations

import argparse
from typing import Any

import torch

from plato_maps import Map, extract_keys

# Held-out calibration prompts (deliberately excludes Germany, Berlin, France, Paris).
CALIBRATION_COUNTRIES = [
    "Japan", "Italy", "Spain", "Brazil", "Canada", "Australia", "India", "China",
    "Mexico", "Egypt", "Greece", "Turkey", "Sweden", "Norway", "Poland", "Portugal",
    "Argentina", "Chile", "Peru", "Colombia", "Thailand", "Vietnam", "Indonesia",
    "South Korea", "Kenya", "Nigeria", "Morocco", "Ireland", "Austria", "Belgium",
    "Switzerland", "Netherlands", "Denmark", "Finland", "Hungary", "Romania",
    "Ukraine", "Russia", "Israel", "Saudi Arabia", "Pakistan", "Bangladesh",
    "Philippines", "Malaysia", "Singapore", "New Zealand", "Cuba", "Iceland",
    "Croatia", "Serbia", "Bulgaria", "Slovakia", "Czech Republic", "Ethiopia",
    "Ghana", "Tanzania", "Algeria", "Tunisia", "Jordan", "Iraq", "Iran", "Nepal",
    "Sri Lanka", "Cambodia", "Laos", "Mongolia", "Kazakhstan", "Uzbekistan",
    "Ecuador", "Bolivia", "Uruguay", "Paraguay", "Venezuela", "Panama",
    "Costa Rica", "Guatemala", "Jamaica", "Haiti", "Lebanon", "Oman",
]

CALIBRATION_TOPICS = [
    "Albert Einstein", "Isaac Newton", "Marie Curie", "Charles Darwin",
    "Nikola Tesla", "Alan Turing", "Ada Lovelace", "Galileo Galilei",
    "William Shakespeare", "Jane Austen", "Leo Tolstoy", "Charles Dickens",
    "Pablo Picasso", "Vincent van Gogh", "Leonardo da Vinci", "Michelangelo",
    "Wolfgang Amadeus Mozart", "Ludwig van Beethoven", "Johann Sebastian Bach",
    "Mercury", "Venus", "Mars", "Jupiter", "Saturn", "Uranus", "Neptune",
    "Hydrogen", "Helium", "Carbon", "Nitrogen", "Oxygen", "Iron", "Gold", "Silver",
    "Amazon River", "Nile River", "Danube River", "Mount Everest", "Sahara Desert",
    "Pacific Ocean", "Atlantic Ocean", "Indian Ocean", "Mediterranean Sea",
    "Apple", "Microsoft", "Google", "Toyota", "Samsung", "Boeing", "Sony",
]


def build_calibration_prompts() -> list[str]:
    """Build diverse entity prompts for fitting a cross-model key map."""
    prompts: list[str] = []
    for country in CALIBRATION_COUNTRIES:
        prompts.append(f"The capital of {country}")
        prompts.append(f"The country of {country}")
    for topic in CALIBRATION_TOPICS:
        prompts.append(f"Facts about {topic}")
    return prompts


def get_transformer_blocks(model: Any) -> torch.nn.ModuleList:
    """Locate the main transformer layer list across common HF architectures."""
    for attr_path in (
        ("model", "layers"),       # Llama, Qwen2, Mistral, Gemma, SmolLM, Phi
        ("transformer", "h"),      # GPT-2, GPT-J, Falcon
        ("gpt_neox", "layers"),    # Pythia, GPT-NeoX
        ("model", "decoder", "layers"),  # OPT
    ):
        obj: Any = model
        for attr in attr_path:
            obj = getattr(obj, attr, None)
            if obj is None:
                break
        if obj is not None:
            return obj
    raise ValueError(
        f"Unsupported model architecture {type(model).__name__}: could not locate "
        "transformer blocks automatically."
    )


def find_subsequence_last_index(
    tokenizer: Any,
    full_ids: list[int],
    target_text: str,
) -> int:
    """Find the final token index corresponding to `target_text` inside `full_ids`."""
    for candidate in (f" {target_text}", target_text):
        sub_ids: list[int] = tokenizer.encode(candidate, add_special_tokens=False)
        if not sub_ids:
            continue
        for start in range(len(full_ids) - len(sub_ids), -1, -1):
            if full_ids[start : start + len(sub_ids)] == sub_ids:
                return start + len(sub_ids) - 1
    raise ValueError(
        f"Could not locate token(s) for {target_text!r} in tokenized prompt: "
        f"{[tokenizer.decode([i]) for i in full_ids]}"
    )


@torch.no_grad()
def top_next_tokens(
    model: Any,
    tokenizer: Any,
    prompt: str,
    *,
    top_k: int = 5,
    hook_block: torch.nn.Module | None = None,
    swap_index: int | None = None,
    replacement_vec: torch.Tensor | None = None,
) -> list[tuple[str, float]]:
    """Run a single forward pass (optionally swapping one hidden state) and return top-k tokens."""
    device = next(model.parameters()).device
    encoded = tokenizer(prompt, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in encoded.items()}

    handle = None
    if hook_block is not None and swap_index is not None and replacement_vec is not None:

        def _swap_hook(
            _module: torch.nn.Module,
            _inputs: tuple[Any, ...],
            output: Any,
        ) -> Any:
            if isinstance(output, tuple):
                hidden = output[0].clone()
                hidden[:, swap_index, :] = replacement_vec.to(
                    device=hidden.device, dtype=hidden.dtype
                )
                return (hidden, *output[1:])
            hidden = output.clone()
            hidden[:, swap_index, :] = replacement_vec.to(
                device=hidden.device, dtype=hidden.dtype
            )
            return hidden

        handle = hook_block.register_forward_hook(_swap_hook)

    try:
        logits = model(**inputs).logits[0, -1, :].float()
    finally:
        if handle is not None:
            handle.remove()

    probs = torch.softmax(logits, dim=-1)
    top_probs, top_ids = torch.topk(probs, k=top_k)
    return [
        (tokenizer.decode([int(tid.item())]), float(prob.item()))
        for tid, prob in zip(top_ids, top_probs)
    ]


def select_device(explicit: str | None) -> str:
    if explicit is not None:
        return explicit
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_causal_lm(model_name: str, device: str, dtype: torch.dtype) -> tuple[Any, Any]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    model.to(device)
    model.eval()
    return model, tokenizer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Reproduce the Plato's Key Germany -> Paris cross-model fact swap."
    )
    parser.add_argument("--donor", default="Qwen/Qwen2.5-1.5B", help="Donor HF model ID")
    parser.add_argument(
        "--recipient", default="Qwen/Qwen2.5-0.5B", help="Recipient HF model ID"
    )
    parser.add_argument(
        "--donor-layer",
        type=int,
        default=None,
        help="Hidden-state layer index in donor (default: ~50%% depth)",
    )
    parser.add_argument(
        "--recipient-layer",
        type=int,
        default=None,
        help="Hidden-state layer index in recipient (default: ~50%% depth)",
    )
    parser.add_argument(
        "--map",
        dest="map_path",
        default=None,
        help="Path to a precomputed local .safetensors map (skips fitting)",
    )
    parser.add_argument(
        "--hub-repo",
        default=None,
        help="Hugging Face Hub repo ID to load a precomputed map from",
    )
    parser.add_argument(
        "--hub-filename",
        default=None,
        help="Optional filename inside --hub-repo",
    )
    parser.add_argument(
        "--save-map",
        default=None,
        help="Optional path to save the fitted .safetensors map",
    )
    parser.add_argument(
        "--compress-k",
        type=int,
        default=None,
        help="Optional low-rank compression dimension k",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default=None, help="cuda, mps, or cpu (auto-detected)")
    parser.add_argument(
        "--donor-prompt",
        default="The capital of France",
        help="Prompt whose last token supplies the donor key",
    )
    parser.add_argument(
        "--recipient-prompt",
        default="The capital of Germany is",
        help="Prompt evaluated on the recipient model",
    )
    parser.add_argument(
        "--swap-token",
        default="Germany",
        help="Token inside --recipient-prompt whose hidden state is replaced",
    )
    args = parser.parse_args()

    device = select_device(args.device)
    load_dtype = torch.float16 if device in {"cuda", "mps"} else torch.float32
    print(f"Using device={device}, dtype={load_dtype}")

    print(f"Loading donor model:     {args.donor}")
    donor_model, donor_tok = load_causal_lm(args.donor, device, load_dtype)
    print(f"Loading recipient model: {args.recipient}")
    recip_model, recip_tok = load_causal_lm(args.recipient, device, load_dtype)

    donor_blocks = get_transformer_blocks(donor_model)
    recip_blocks = get_transformer_blocks(recip_model)

    # hidden_states[L] is the output of transformer block L - 1 (1-indexed).
    donor_layer = args.donor_layer if args.donor_layer is not None else len(donor_blocks) // 2
    recip_layer = args.recipient_layer if args.recipient_layer is not None else len(recip_blocks) // 2
    if recip_layer < 0:
        recip_layer = len(recip_blocks) + 1 + recip_layer
    if not (1 <= recip_layer <= len(recip_blocks)):
        raise ValueError(
            f"--recipient-layer must refer to a transformer block output in "
            f"[1, {len(recip_blocks)}], got {args.recipient_layer}"
        )
    print(
        f"Selected layers: donor={donor_layer}/{len(donor_blocks)}, "
        f"recipient={recip_layer}/{len(recip_blocks)}"
    )

    if args.map_path:
        print(f"Loading precomputed map from {args.map_path} ...")
        key_map = Map.load(args.map_path)
    elif args.hub_repo:
        print(f"Loading precomputed map from Hub: {args.hub_repo} ...")
        key_map = Map.from_hub(args.hub_repo, filename=args.hub_filename)
    else:
        prompts = build_calibration_prompts()
        print(f"Extracting {len(prompts)} paired calibration keys (no gradients)...")
        keys_a = extract_keys(
            donor_model, donor_tok, prompts, layer=donor_layer, position="last", batch_size=args.batch_size
        )
        keys_b = extract_keys(
            recip_model, recip_tok, prompts, layer=recip_layer, position="last", batch_size=args.batch_size
        )
        print("Fitting closed-form Plato's Key map via thin SVD...")
        key_map = Map.fit(
            keys_a,
            keys_b,
            source_model=args.donor,
            target_model=args.recipient,
            source_layer=donor_layer,
            target_layer=recip_layer,
            extraction="hidden_states[layer], position=last",
            metadata={"calibration_set": "germany_paris_demo_builtin"},
        )
        if args.compress_k is not None:
            key_map = key_map.compress(args.compress_k)
        print(
            f"Fitted {key_map} | "
            f"R^2={key_map.metadata.get('r2', float('nan')):.4f} | "
            f"cos={key_map.metadata.get('cosine_similarity', float('nan')):.4f}"
        )
        if args.save_map:
            key_map.save(args.save_map)
            print(f"Saved map to {args.save_map}")

    # 1. Extract donor key at the final token of --donor-prompt ("France").
    z_donor = extract_keys(
        donor_model, donor_tok, [args.donor_prompt], layer=donor_layer, position="last"
    )[0]
    z_mapped = key_map(z_donor)

    # 2. Baseline recipient predictions (no intervention).
    baseline = top_next_tokens(recip_model, recip_tok, args.recipient_prompt, top_k=5)

    # 3. Intervened recipient predictions (swap hidden state at "Germany" with mapped "France").
    recip_ids: list[int] = recip_tok.encode(args.recipient_prompt)
    swap_idx = find_subsequence_last_index(recip_tok, recip_ids, args.swap_token)
    hook_block = recip_blocks[recip_layer - 1]
    swapped = top_next_tokens(
        recip_model,
        recip_tok,
        args.recipient_prompt,
        top_k=5,
        hook_block=hook_block,
        swap_index=swap_idx,
        replacement_vec=z_mapped,
    )

    print("\n" + "=" * 64)
    print(f"Donor key prompt:   {args.donor_prompt!r}")
    print(f"Recipient prompt:   {args.recipient_prompt!r} (swap token={args.swap_token!r} @ idx {swap_idx})")
    print("=" * 64)
    print("Baseline recipient top-5 next tokens:")
    for tok, prob in baseline:
        print(f"  {tok!r:16s}  {prob:6.2%}")
    print("\nAfter Plato's Key swap (donor -> recipient):")
    for tok, prob in swapped:
        print(f"  {tok!r:16s}  {prob:6.2%}")
    print("=" * 64)


if __name__ == "__main__":
    main()
