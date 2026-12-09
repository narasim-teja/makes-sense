"""Pack a trained student for the firmware: every tensor as one step and signed bytes (8 bits a weight).

    python -m makes_sense.student.export --model <checkpoint> --out student.bin --dequantized <folder>

Each tensor is rounded on its own scale, with the clip (the largest value kept) chosen from CLIPS to make the
squared rounding error smallest. `--dequantized` also writes the checkpoint with every weight replaced by its
8-bit value, so the benchmark can score exactly what the firmware runs before any C is involved.

Layout ("MKS1"): magic; symbols, width, layers, heads, hidden, context as one byte each; two zero bytes; RoPE theta
as a float; then step + bytes for the symbol table, for each layer its attention norm, q, k, v, o, MLP norm,
gate, up and down (rows of a linear layer are its outputs), and the final norm. Read by firmware/engine/model.c.
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from makes_sense.student.symbols import CONTEXT, SYMBOLS

CLIPS = [i / 20 for i in range(10, 21)]  # fractions of a tensor's largest size tried as its clip


def quantize(tensor: torch.Tensor) -> tuple[float, torch.Tensor]:
    """(step, signed bytes) for `tensor`, with the clip that rounds it with the least squared error."""
    largest = float(tensor.abs().max()) or 1e-12
    best = None
    for clip in CLIPS:
        step = clip * largest / 127
        numbers = torch.clamp(torch.round(tensor / step), -127, 127)
        error = float(((numbers * step - tensor) ** 2).sum())
        if best is None or error < best[0]:
            best = (error, step, numbers.to(torch.int8))
    return best[1], best[2]


def tensors(model) -> list[tuple[str, torch.Tensor]]:
    """The model's tensors in the packed order."""
    out = [("model.embed_tokens.weight", model.model.embed_tokens.weight)]
    for i, layer in enumerate(model.model.layers):
        p = f"model.layers.{i}."
        out.append((p + "input_layernorm.weight", layer.input_layernorm.weight))
        for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
            out.append((p + f"self_attn.{name}.weight", getattr(layer.self_attn, name).weight))
        out.append((p + "post_attention_layernorm.weight", layer.post_attention_layernorm.weight))
        for name in ("gate_proj", "up_proj", "down_proj"):
            out.append((p + f"mlp.{name}.weight", getattr(layer.mlp, name).weight))
    out.append(("model.norm.weight", model.model.norm.weight))
    return out


def theta(config) -> float:
    return float(getattr(config, "rope_theta", None) or config.rope_parameters["rope_theta"])


def pack(model) -> tuple[bytes, dict[str, torch.Tensor]]:
    """The packed bytes, and each tensor as the firmware sees it (for a dequantized copy)."""
    c = model.config
    if c.vocab_size != len(SYMBOLS) or not c.tie_word_embeddings:
        raise ValueError("the firmware runs the 43-symbol student with a tied output layer")
    header = b"MKS1" + bytes(
        [c.vocab_size, c.hidden_size, c.num_hidden_layers, c.num_attention_heads, c.intermediate_size, CONTEXT, 0, 0]
    )
    parts, seen = [header + struct.pack("<f", theta(c))], {}
    for name, tensor in tensors(model):
        step, numbers = quantize(tensor.detach().float())
        parts.append(struct.pack("<f", step) + numbers.numpy().tobytes())
        seen[name] = numbers.float() * step
    return b"".join(parts), seen


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dequantized", type=Path, help="also write the checkpoint as the firmware runs it")
    args = parser.parse_args(argv)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32).eval()
    packed, seen = pack(model)
    args.out.write_bytes(packed)
    if args.dequantized:
        with torch.no_grad():
            for name, value in seen.items():
                model.get_parameter(name).copy_(value)
        model.save_pretrained(args.dequantized)
        AutoTokenizer.from_pretrained(args.model).save_pretrained(args.dequantized)
    sys.stdout.write(f"{len(packed):,} bytes -> {args.out}\n")


if __name__ == "__main__":
    main()
