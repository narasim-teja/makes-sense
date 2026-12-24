"""The student's shape and alphabet, written as a model folder Halo trains from scratch (`init_from_scratch`).

    python -m makes_sense.student.arch --out student-arch
    python -m makes_sense.student.arch --size S2 --out student-arch-S2   # a bigger student, for the size curve

The folder holds `config.json` (a Llama model: bias-free, RMSNorm, RoPE, SwiGLU, tied embeddings) and a
character tokenizer of 43 symbols. Five layers of width 24 give 34,560 weights in the linear layers, about
36 KB at 8 bits. Letters are lower case (the firmware sees Shift and puts capitals back), every digit is one
symbol, and any character outside the alphabet is `<unk>`, the class for other marks.

The alphabet and the control symbols are in symbols.py; rows.py shows how each job uses them.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, normalizers, pre_tokenizers
from tokenizers.models import WordLevel
from transformers import LlamaConfig, PreTrainedTokenizerFast

from makes_sense.student.symbols import BOS, CONTEXT, CONTROLS, EOS, PAD, SYMBOLS, UNK

CONFIG = {
    "vocab_size": len(SYMBOLS),
    "hidden_size": 24,
    "num_hidden_layers": 5,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "intermediate_size": 64,
    "hidden_act": "silu",
    "rms_norm_eps": 1e-6,
    "rope_theta": 100.0,  # head size 6 has three frequencies; at 100 their wavelengths span 6 to 136 characters
    "max_position_embeddings": CONTEXT,
    "tie_word_embeddings": True,
    "attention_bias": False,
    "mlp_bias": False,
    "pad_token_id": SYMBOLS.index(PAD),
    "bos_token_id": SYMBOLS.index(BOS),
    "eos_token_id": SYMBOLS.index(EOS),
}

# The size curve: (width, layers, heads, MLP width). S0 is CONFIG, the student the keyboard runs.
SIZES = {
    "S0": (24, 5, 4, 64),
    "S1": (48, 6, 4, 128),
    "S2": (96, 6, 6, 256),
    "S3": (144, 8, 6, 384),
    "S4": (192, 8, 8, 512),
}


def config(size: str) -> dict:
    """CONFIG with the shape of `size` from SIZES."""
    width, layers, heads, hidden = SIZES[size]
    return CONFIG | {
        "hidden_size": width,
        "num_hidden_layers": layers,
        "num_attention_heads": heads,
        "num_key_value_heads": heads,
        "intermediate_size": hidden,
    }


def tokenizer() -> PreTrainedTokenizerFast:
    """One token per character after lower-casing; digits fold to "0"; controls are single tokens."""
    core = Tokenizer(WordLevel({symbol: i for i, symbol in enumerate(SYMBOLS)}, unk_token=UNK))
    core.normalizer = normalizers.Sequence(
        [
            normalizers.NFKD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex("[0-9]"), "0"),
            normalizers.Replace(Regex(r"\s+"), " "),
        ]
    )
    core.pre_tokenizer = pre_tokenizers.Split(Regex("."), behavior="isolated")
    core.decoder = decoders.Fuse()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=core,
        pad_token=PAD,
        bos_token=BOS,
        eos_token=EOS,
        unk_token=UNK,
        additional_special_tokens=list(CONTROLS),
        model_max_length=CONTEXT,
    )
    fast.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"  # rows are plain text
    return fast


def write(out: Path, size: str = "S0") -> None:
    out.mkdir(parents=True, exist_ok=True)
    LlamaConfig(**config(size)).save_pretrained(out)
    tokenizer().save_pretrained(out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--size", choices=tuple(SIZES), default="S0")
    args = parser.parse_args(argv)
    write(args.out, args.size)
    sys.stdout.write(f"student {args.size} architecture and tokenizer -> {args.out}\n")


if __name__ == "__main__":
    main()
