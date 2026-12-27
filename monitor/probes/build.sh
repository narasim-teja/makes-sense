#!/bin/sh
# Build every probe into bin/: each Swift file here is one tool, compiled with shared/ and logic/.
# Building runs none of them.
set -e
cd "$(dirname "$0")"
mkdir -p bin
for src in *.swift; do
  swiftc -O "$src" shared/*.swift logic/*.swift -o "bin/${src%.swift}"
  echo "built bin/${src%.swift}"
done
