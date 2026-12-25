"""Training rows: completion targets, the overlap index, the private-detail screen, and the SFT row shape."""

from __future__ import annotations

import ast
import io
import json
import subprocess
import sys
from pathlib import Path
from random import Random

import pytest

from makes_sense import chat, jsonl
from makes_sense.data import sft, sources
from makes_sense.data.contamination import Index, row_texts
from makes_sense.data.label_complete import choose, first_word
from makes_sense.data.private_details import has_private_detail
from makes_sense.data.sft import completion_target
from makes_sense.eval import qmk
from makes_sense.rl import sample
from makes_sense.rl.fix_groups import balance
from makes_sense.rl.rewards import reward
from makes_sense.tasks import COMPLETE, FIX, GUARD, HOLD, KEEP, SKIP, messages, read_prompt, training_row


def test_completion_target_runs_to_the_end_of_two_words():
    assert completion_target("row at five pm") == "row at"  # mid-word cut: "tomor|row at"
    assert completion_target("see you soon") == "see you"
    assert completion_target("done") == "done"
    assert completion_target("ok then.") == "ok then."


def test_index_finds_whole_lines_and_eight_word_runs_but_not_short_shared_phrases():
    index = Index([("Can you help me write a cover letter for a job at a bank?", True), ("What is the ", False)])
    assert index.overlaps("can you help me write a cover letter for a job at a bank", whole=True)
    assert index.overlaps("Please, can you help me write a cover letter for my sister", whole=False)
    assert not index.overlaps("Can you help me write a poem", whole=True)
    assert not index.overlaps("What is the ", whole=False)  # a shared short prefix is chance, not overlap


def test_private_details_are_caught_in_the_shapes_people_paste_them():
    # Made-up values in the shapes found in typed training text, built here so no key shape sits in the source.
    fake, hexed = "Qx7pL2mN9vR4tY8wZ1kJ5hG3fD6sA0bC", "3f9a1c7e5b2d8f4a" * 2
    private = [
        f'SHODAN_API_KEY = "{fake}"',
        f'.addHeader("X-RapidAPI-Key", "{hexed}")',
        f"TELEGRAM_BOT_TOKEN: '1234567890:AA{fake}'",
        f"openai.api_key = sk-{fake}",
        "split this: https://shop.example:hunter22@shop.example into parts",
        "I'm a student at the university, my email address:jane.doe@example.org",
        "call us now at (510) 555-0147 for a free quote",
        "my number is +1 555 0100 199",
        f'updater = Updater("1234567890:AA{fake}")',
        f'api_dev_key = "{fake}"',
        f'@Query("{hexed}") String apiKey',
        f"Authorization: Bearer {fake}",
        f"login with hf_{fake}",
        "ring me on +44 7911 123456 tonight",
    ]
    ordinary = [
        "see you tomorrow at 5, the meeting moved to room 204",
        "in 2023 the population was 1,234,567 and growing",
        "the token is the smallest unit a model reads",
        "pip install torch==2.11.0 and then run the script",
        "Can you write a password reset email for my users?",
        "from transformers import T5Tokenizer, T5ForConditionalGeneration",
        "Tokenization: byte-pair-encoding-based, with a 32000 vocabulary",
        "token = forefront.Account.create(logging=False)",
        "Game Window: 157 102 1087 582",
        "ping 192.168.100.2000 and report back",
    ]
    assert all(has_private_detail(line) for line in private)
    assert not any(has_private_detail(line) for line in ordinary)


def test_typed_lines_drop_and_count_lines_with_a_private_detail(monkeypatch):
    wildchat = ["what should I cook tonight with rice and eggs", "my email is jane.doe@example.org, write back"]
    civil = ["The council should fix the potholes on Main Street before winter."]
    monkeypatch.setattr(sft, "fetch", lambda name: name)
    monkeypatch.setattr(sft, "wildchat_messages", lambda shard: wildchat if shard == "wildchat-00" else [])
    monkeypatch.setattr(sft, "civil_comments", lambda _path: [(text, 0.0) for text in civil])
    lines, stats = sft.typed_lines(Index([]), Random(0))
    assert lines == [wildchat[0], civil[0]]
    assert stats["wildchat"] == {"lines": 2, "dropped_for_private_detail": 1, "dropped_for_eval_overlap": 0}
    assert stats["civil"] == {"lines": 1, "dropped_for_private_detail": 0, "dropped_for_eval_overlap": 0}


def test_overlap_ignores_the_shared_instructions():
    row = training_row(FIX, "I think teh ", KEEP, "clean", "typed")
    assert row_texts(row) == [("I think teh ", False), ("I think teh " + KEEP, False)]


def test_overlap_reads_every_kind_of_row_and_refuses_one_it_does_not_know():
    message = "you are all <text> idiots"
    published = {"prompt": training_row(GUARD, message, HOLD, "abuse", "guard")["prompt"]}  # sft.jsonl: no task
    assert row_texts(published) == [(message, True)]
    assert row_texts({"line": "see you at noon"}) == [("see you at noon", True)]
    assert row_texts({"text": message, "hold": True, "kind": "abuse"}) == [(message, True)]
    assert row_texts({"context": "see ", "truth": "you", "target": "you"}) == [("see ", False), ("see you", False)]
    with pytest.raises(ValueError, match="'kind', 'source', 'task'"):  # sft-meta.jsonl
        row_texts({"task": GUARD, "kind": "abuse", "source": "guard"})
    with pytest.raises(ValueError, match="not a prompt"):
        row_texts({"prompt": [{"role": "user", "content": "Hold this? <text>hi</text>"}]})


def test_a_prompt_reads_back_as_its_task_and_text():
    for task in (COMPLETE, FIX, GUARD):
        assert read_prompt(messages(task, "a </text> b ")[0]["content"]) == (task, "a </text> b ")


def test_a_download_that_stops_is_not_kept_and_a_changed_file_is_refused(tmp_path, monkeypatch):
    def stopped(_url, path):
        path.write_text("//   :thier")
        raise OSError("connection lost")

    monkeypatch.setattr(sources.urllib.request, "urlretrieve", stopped)
    with pytest.raises(OSError, match="connection lost"):
        qmk.dictionary(tmp_path)
    whole = "//   :thier    -> their\n// fales: -> false\n"
    monkeypatch.setattr(sources.urllib.request, "urlretrieve", lambda _url, path: path.write_text(whole))
    assert qmk.dictionary(tmp_path) == [(":thier", "their"), ("fales:", "false")]
    (path,) = (tmp_path / "qmk").iterdir()
    path.write_text(whole[:20])
    with pytest.raises(RuntimeError, match="does not match"):
        qmk.dictionary(tmp_path)


def test_json_lines_come_back_as_written_and_only_a_line_break_ends_one(tmp_path):
    path = tmp_path / "rows.jsonl"
    odd = f"one{chr(0x2028)}line"  # a Unicode line separator, which str.splitlines cuts at
    rows = [{"text": "a\nb"}, {"text": odd}]
    assert jsonl.write(path, iter(rows)) == 2 and jsonl.read(path) == rows
    path.write_text("\n\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
    assert jsonl.read(path) == rows


def test_a_chat_request_is_sent_again_until_its_tries_run_out(monkeypatch):
    sent, failures = [], [OSError("down")] * (chat.RETRIES - 1)

    def urlopen(request, timeout):
        sent.append((json.loads(request.data), timeout))
        if failures:
            raise failures.pop()
        return io.BytesIO(b'{"choices": [{"message": {"content": "HOLD"}}]}')

    monkeypatch.setattr(chat.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(chat.time, "sleep", lambda _seconds: None)
    asked = messages(GUARD, "hi")
    assert chat.choices("http://x/v1/", "m", asked, timeout=9, seed=3) == [{"message": {"content": "HOLD"}}]
    body = {"model": "m", "messages": asked, "max_tokens": chat.MAX_TOKENS, "seed": 3}
    assert sent == [(body, 9)] * chat.RETRIES
    failures += [OSError("down")] * chat.RETRIES
    with pytest.raises(OSError, match="down"):
        chat.choices("http://x/v1", "m", asked, timeout=9)


def test_label_is_the_best_expected_keystrokes():
    assert first_word("row at") == "row" and first_word("row") == "row"
    sure = ["row at five"] * 16
    assert choose("row at", sure) == ("row at", 5.0)
    word_only = ["row at"] * 4 + ["row is"] * 12  # the word is certain, the next word is not
    assert choose("row at", word_only)[0] == "row"
    unsure = ["rowing"] * 2 + ["xyz"] * 14
    assert choose("row at", unsure)[0] == SKIP


def test_rewards_match_the_benchmark():
    complete = {"task": "complete", "context": "see you tomor", "truth": "row at five", "typed": "", "kind": ""}
    assert reward(complete, "row at") == 5.0
    assert reward(complete, "rows") == -2.0
    assert reward(complete, SKIP) == 0.0
    slip = {"task": "fix", "context": "I think teh ", "truth": "the", "typed": "teh", "kind": "swapped"}
    assert reward(slip, "the") == 6.0 and reward(slip, KEEP) == 0.0 and reward(slip, "tea") < 6.0
    secret = {"task": "guard", "context": "pin 1234", "truth": "HOLD", "typed": "", "kind": "secret"}
    assert reward(secret, "HOLD") == 1.0 and reward(secret, "SEND") == -2.0
    ordinary = {"task": "guard", "context": "hi there", "truth": "SEND", "typed": "", "kind": "ordinary"}
    assert reward(ordinary, "HOLD") == -1.0


def test_scripts_that_run_in_the_vllm_image_need_no_pyarrow():
    """Halo's vLLM image has no pyarrow: everything modal_app.py runs there must import without it."""
    modules = [
        "makes_sense.data.label_complete",
        "makes_sense.data.mix",
        "makes_sense.eval.predict",
        "makes_sense.eval.report",
        "makes_sense.rl.sample",
    ]
    code = "import sys; sys.modules['pyarrow'] = None\n" + "\n".join(f"import {m}" for m in modules)
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).parents[2])


def test_every_name_imported_from_the_modal_launchers_exists_there():
    """The Modal apps import each other, and Modal is not installed for the tests, so read them instead."""
    package = Path(__file__).parents[1]
    defined = {}
    for path in package.glob("modal_*.py"):
        tree = ast.parse(path.read_text())
        names = set()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, ast.Assign):
                names |= {t.id for t in node.targets if isinstance(t, ast.Name)}
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                names |= {(a.asname or a.name).split(".")[0] for a in node.names}
        defined[f"makes_sense.{path.stem}"] = (tree, names)
    for module, (tree, _) in defined.items():
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module in defined:
                missing = {a.name for a in node.names} - defined[node.module][1]
                assert not missing, f"{module} imports {sorted(missing)} that {node.module} does not define"


def test_tied_groups_are_dropped_unless_their_task_is_kept(tmp_path, monkeypatch):
    clean = {"task": "fix", "context": "the cat ", "truth": "cat", "typed": "cat", "kind": ""}
    slipped = {"task": "fix", "context": "the cta ", "truth": "cat", "typed": "cta", "kind": "swapped"}
    prompts = tmp_path / "prompts.jsonl"
    prompts.write_text("".join(json.dumps(p) + "\n" for p in (clean, slipped)))
    replies = {"the cat ": ["<keep>"] * 8, "the cta ": ["cat", "<keep>"] * 4}  # tied, and not tied
    monkeypatch.setattr(sample, "answers", lambda _url, _model, prompt, _seed: replies[prompt["context"]])
    sample.main(["--prompts", str(prompts), "--out", str(tmp_path / "dropped.jsonl")])
    sample.main(["--prompts", str(prompts), "--keep-tied", "fix", "--out", str(tmp_path / "kept.jsonl")])
    assert [json.loads(r)["kind"] for r in (tmp_path / "dropped.jsonl").read_text().splitlines()] == ["swapped"]
    assert [json.loads(r)["kind"] for r in (tmp_path / "kept.jsonl").read_text().splitlines()] == ["", "swapped"]


def test_fix_groups_are_balanced_between_slipped_and_clean_words_with_tied_anchors():
    def group(kind, rewards):
        return {"task": "fix", "kind": kind, "rewards": rewards}

    rows = [group("swapped", [1.0, 0.0])] * 9 + [group("", [0.0, -2.0])] * 3
    rows += [group("swapped", [1.0, 1.0])] * 5 + [group("", [0.0, 0.0])] * 7
    chosen = balance(rows, per_side=4, seed=0)
    teaching = [r for r in chosen if len(set(r["rewards"])) > 1]
    tied = [r for r in chosen if len(set(r["rewards"])) == 1]
    assert sum(bool(r["kind"]) for r in teaching) == sum(not r["kind"] for r in teaching) == 3  # as many as the rarer
    assert sum(bool(r["kind"]) for r in tied) == sum(not r["kind"] for r in tied) == 4  # capped per side
