"""The AEON R2 calling convention, as the vendor gcc (-march=aeonR2) uses it.

Source: AEONR2CONS `data/languages/aeonR2.cspec`, whose comment says it was
verified against the vendor gcc. Summary: arguments in r3..r8, then the
stack; the result in r3 (r3:r4 for 64 bits); r9 is the link register; r1 is
the stack pointer; r10..r22 are callee-saved (contiguous, unlike OpenRISC's
even-only set). r2 is in neither list, so it is treated as clobbered.
"""

STACK_POINTER = 1
LINK = 9
ARGUMENTS = tuple(range(3, 9))
CALLEE_SAVED = frozenset({0, 1, *range(10, 23)})
