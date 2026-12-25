"""A chat checkpoint answering benchmark items in-process with transformers: greedy, batched, on one GPU.

What run.py scores a model with, since Halo's training image holds no inference server. It sends the same chat
messages as the `openai` backend of predict.py and reads P(HOLD) the same way, from the top log-probs of the first
reply token that is not blank.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from makes_sense.chat import MAX_TOKENS
from makes_sense.eval.items import Item
from makes_sense.eval.predict import TOP_LOGPROBS, hold_probability
from makes_sense.tasks import GUARD, messages

BATCH = 64


class LocalModel:
    def __init__(self, model: str, revision: str | None = None) -> None:
        self.tok = AutoTokenizer.from_pretrained(model, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(model, revision=revision, dtype=torch.bfloat16)
        self.model.to("cuda" if torch.cuda.is_available() else "cpu").eval()

    def _prompt(self, item: Item) -> str:
        return self.tok.apply_chat_template(
            messages(item.task, item.context), add_generation_prompt=True, tokenize=False
        )

    def _first_word_hold(self, tokens: Sequence[int], steps: Sequence[torch.Tensor]) -> float:
        """P(HOLD) at the first generated token that is not blank, from that step's top log-probs."""
        for token, logits in zip(tokens, steps, strict=False):
            if self.tok.decode([token]).strip():
                logp = torch.log_softmax(logits.float(), -1)
                top = torch.topk(logp, TOP_LOGPROBS)
                return hold_probability(
                    [
                        {"token": self.tok.decode([int(i)]), "logprob": float(v)}
                        for v, i in zip(top.values, top.indices, strict=True)
                    ]
                )
        return 0.5

    @torch.no_grad()
    def answer(self, items: Sequence[Item], batch_size: int = BATCH) -> list[tuple[str, float | None]]:
        """(reply, P(HOLD) on guard items, else None) for each item, in order.

        A batch holds only prompts of one token length, so no row is padded: Gemma 4 under transformers answers a
        left-padded row differently from the same row alone.
        """
        prompts = [self.tok(self._prompt(i), add_special_tokens=False)["input_ids"] for i in items]
        by_length: dict[int, list[int]] = defaultdict(list)
        for n, ids in enumerate(prompts):
            by_length[len(ids)].append(n)
        out: list[tuple[str, float | None] | None] = [None] * len(items)
        for group in by_length.values():
            for start in range(0, len(group), batch_size):
                chosen = group[start : start + batch_size]
                ids = torch.tensor([prompts[n] for n in chosen], device=self.model.device)
                gen = self.model.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    max_new_tokens=MAX_TOKENS,
                    do_sample=False,
                    output_scores=True,
                    return_dict_in_generate=True,
                    pad_token_id=self.tok.pad_token_id,
                )
                new = gen.sequences[:, ids.shape[1] :]
                for row, n in enumerate(chosen):
                    tokens = [int(t) for t in new[row] if int(t) != self.tok.pad_token_id]
                    reply = self.tok.decode(tokens, skip_special_tokens=True)
                    guard = items[n].task == GUARD
                    out[n] = (reply, self._first_word_hold(tokens, [s[row] for s in gen.scores]) if guard else None)
        missing = [n for n, answer in enumerate(out) if answer is None]
        if missing:
            raise RuntimeError(f"{len(missing)} items were never answered, first {items[missing[0]].id}")
        return out
