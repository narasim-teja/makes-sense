"""The student's alphabet and context length, with no dependencies, shared by the row builder and the model folder.

Control symbols tell the one model which job it is doing:
  <c> complete here, <f> fix the word just typed, <g> judge the message, <n> do nothing, <h> hold.
"""

from __future__ import annotations

PAD, BOS, EOS, UNK = "<pad>", "<s>", "</s>", "<unk>"
COMPLETE, FIX, GUARD, NOTHING, HOLD = "<c>", "<f>", "<g>", "<n>", "<h>"
CONTROLS = (COMPLETE, FIX, GUARD, NOTHING, HOLD)
MARKS = " '.,?!-"
SYMBOLS = (PAD, BOS, EOS, *CONTROLS, UNK, *MARKS, "0", *"abcdefghijklmnopqrstuvwxyz")
CONTEXT = 64
