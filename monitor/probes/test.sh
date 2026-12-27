#!/bin/sh
# Test the tools' logic against a pretended monitor. shared/display.swift is left out, so this
# cannot reach a real one.
set -e
cd "$(dirname "$0")"
mkdir -p bin
swiftc logic/*.swift tests/*.swift -o bin/tests
bin/tests
