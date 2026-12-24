"""What host.py's Desk shows after each action of some scripts, for the page's tests to hold the WebAssembly build to.

    python3 -m makes_sense.web.tests.transcripts < request.json > transcripts.json   # from the repository's root

The request names the packed model, word list and guard, and the scripts: lists of ["type", text], ["key", name]
and ["settle", ms]. The answer is one list per script of [text, selection] after each action.
"""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from makes_sense.firmware.host import Desk, library


def main() -> None:
    request = json.load(sys.stdin)
    inputs = [Path(request[name]).read_bytes() for name in ("model", "words", "guard")]
    with tempfile.TemporaryDirectory() as folder:
        lib = library(Path(folder), "model")
        answers = []
        for script in request["scripts"]:
            desk, seen = Desk(lib, *inputs), []
            for action, argument in script:
                if action == "type":
                    desk.type(argument)
                elif action == "key":
                    desk.key(argument)
                else:
                    desk.settle(argument)
                seen.append([desk.text, desk.selection])
            answers.append(seen)
    json.dump(answers, sys.stdout)


if __name__ == "__main__":
    main()
