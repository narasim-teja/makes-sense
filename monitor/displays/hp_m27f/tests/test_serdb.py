"""The lines `serdb run` reads, letter by letter: probes/serdb.swift parses them, and nothing else checks the two against each other."""

from hp_m27f.serdb import Read, Wait, Write, script


def test_steps_are_the_lines_serdb_reads():
    steps = [
        Write(0x101D10, 0x1E),
        Write(0x101C68, 3, 0x1F),
        Wait(0x101D10, 50),
        Read(0x101D10, 12),
    ]
    assert script(steps) == "w 101d10 1e\nm 101c68 03 1f\nz 101d10 50\nr 101d10 12\n"
