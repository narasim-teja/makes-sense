"""Training rows: completion targets, the overlap index, and the SFT row shape."""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

from makes_sense.data.contamination import Index, row_texts
from makes_sense.data.label_complete import choose, first_word
from makes_sense.data.sft import completion_target
from makes_sense.rl.rewards import reward
from makes_sense.tasks import FIX, KEEP, SKIP, training_row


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


def test_overlap_ignores_the_shared_instructions():
    row = training_row(FIX, "I think teh ", KEEP, "clean", "typed")
    assert row_texts(row) == [("I think teh ", False), ("I think teh " + KEEP, False)]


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
