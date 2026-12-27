"""The firmware's stack: every frame is followed, and what recursion is left."""

import pytest
from aeon.stack import StackAnalysis

START = 0x47C19  # where reset jumps, with r1 set
MENU_INTERPRETER = {0x2E97B, 0x2F884, 0x2F8AB, 0x304DE}  # draw commands, nested pages


@pytest.fixture(scope="module")
def stack(image) -> StackAnalysis:
    return StackAnalysis(image.program)


def test_r1_is_known_everywhere_start_and_the_vectors_reach(stack, image):
    for entry in [START, *sorted(image.vectors)[1:]]:  # reset itself sets r1, so skip it
        assert not stack.depth(entry).unknown, hex(entry)


def test_the_only_direct_recursion_is_the_menu_interpreter(stack):
    (cycle,) = stack.cycles
    assert cycle.functions == MENU_INTERPRETER
    assert cycle.trip == 96  # bytes per extra level of nested pages, at most


def test_other_recursion_goes_through_an_indirect_call(stack):
    # 0x48366 is reached again only if some `jalr` can reach it: every
    # indirect call is counted as reaching every pointed-at function.
    assert stack.depth(START).recursive - MENU_INTERPRETER == {0x48366}
