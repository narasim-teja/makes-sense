"""The firmware engine in C agrees with the Python model it was exported from, weight for weight.

Builds a student with large random weights (so its outputs are far from uniform), packs it, compiles the engine
for this computer, and compares the engine's log-probabilities with the dequantized model's at every step.
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from makes_sense.student.export import apply_quantized, pack, quantized  # noqa: E402
from makes_sense.student.symbols import CONTEXT, SYMBOLS  # noqa: E402

FIRMWARE = Path(__file__).parents[1] / "firmware"


@pytest.fixture(scope="module")
def engine(tmp_path_factory) -> Path:
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("no C compiler")
    out = tmp_path_factory.mktemp("engine") / "model_check"
    sources = [str(FIRMWARE / "engine" / "model.c"), str(FIRMWARE / "desk" / "model_check.c")]
    flags = ["-O2", "-Wall", "-Werror", f"-I{FIRMWARE / 'engine'}"]
    subprocess.run([compiler, *flags, "-o", str(out), *sources, "-lm"], check=True)
    return out


def _student():
    from makes_sense.student.arch import CONFIG  # noqa: PLC0415  (needs tokenizers, imported only here)

    torch.manual_seed(0)
    model = transformers.LlamaForCausalLM(transformers.LlamaConfig(**CONFIG)).eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(torch.rand_like(p) + 0.5 if name.endswith("norm.weight") else torch.randn_like(p) * 0.4)
    return model


def test_engine_matches_the_dequantized_model(engine, tmp_path):
    model = _student()
    parts = quantized(model)
    packed = pack(model, parts)
    apply_quantized(model, parts)
    (tmp_path / "model.bin").write_bytes(packed)
    ids = torch.randint(0, len(SYMBOLS), (CONTEXT,), generator=torch.Generator().manual_seed(1)).tolist()
    run = subprocess.run(
        [str(engine), str(tmp_path / "model.bin"), *map(str, ids)], check=True, capture_output=True, text=True
    )
    c = torch.tensor([[float(v) for v in line.split()] for line in run.stdout.splitlines()])
    with torch.no_grad():
        python = torch.log_softmax(model(torch.tensor([ids])).logits[0], -1)
    assert c.shape == python.shape
    # The engine keeps keys and values as 16-bit numbers, which moves these deliberately sharp random outputs by
    # a few thousandths of a nat over 64 steps; the keyboard's decisions turn on margins of whole nats.
    assert float((c - python).abs().max()) < 1e-2
    assert bool((c.argmax(-1) == python.argmax(-1)).all())


def test_packed_size_is_about_36_kb():
    model = _student()
    packed = pack(model, quantized(model))
    assert 35_000 < len(packed) < 37_000


def test_a_student_too_wide_for_the_firmware_format_is_refused():
    from makes_sense.student.arch import config  # noqa: PLC0415  (needs tokenizers, imported only here)

    model = transformers.LlamaForCausalLM(transformers.LlamaConfig(**config("S2")))
    with pytest.raises(ValueError, match="MKS1"):
        pack(model, quantized(model))
