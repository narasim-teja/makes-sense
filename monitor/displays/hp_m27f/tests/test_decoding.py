"""aeon's decoder against this firmware's own code: the correctness check.

A decoding is right only if every pc-relative target in the code region
lands on an instruction boundary. The other readings of the displacement
must fail, which shows the check can tell right from wrong; chance is about
one in three. The round-trip at the end is consistency only (aeon.roundtrip).
"""

import pytest
from aeon.roundtrip import check_region
from aeon.targets import Reading, check_image

from hp_m27f.image import CODE

START, NBYTES = CODE[0], CODE[1] - CODE[0]


def test_every_branch_target_lands_on_an_instruction(image):
    r = check_image(image.bytes, START, NBYTES)
    assert r.checked > 20_000, "expected tens of thousands of branches in the code region"
    assert r.misses == [], f"{len(r.misses)} targets miss, e.g. {r.misses[:3]}"


@pytest.mark.parametrize(
    "reading", [Reading(unit=2), Reading(from_next=True)], ids=["halfwords", "from-next"]
)
def test_wrong_displacement_readings_fail(image, reading):
    assert check_image(image.bytes, START, NBYTES, reading=reading).rate < 0.5


def test_round_trip_is_consistent(image):
    r = check_region(image.bytes, START, nbytes=NBYTES)
    assert r.checked > 90_000 and r.unknown == 0
    assert r.mismatches == [], f"{len(r.mismatches)} mismatches, e.g. {r.mismatches[:3]}"
