"""The student's shape and alphabet, written as a model folder Halo trains from scratch (`init_from_scratch`).

    python -m makes_sense.student.arch --out student-arch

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


def write(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    LlamaConfig(**CONFIG).save_pretrained(out)
    tokenizer().save_pretrained(out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    write(args.out)
    sys.stdout.write(f"student architecture and tokenizer -> {args.out}\n")


if __name__ == "__main__":
    main()
