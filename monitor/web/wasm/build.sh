#!/bin/sh
# Build the monitor's worlds as WebAssembly: ../public/world.wasm.
#
#   bun run wasm
#
# Needs the wasi-sdk compiler the keyboard's page fetches (keyboard/makes_sense/web/setup.sh) and chip.h, which
# tiles.chip.page writes beside this file. The PATH is cut to the system's own: clang runs a wasm-opt it finds there, and the bytes would then
# depend on the computer.
cd "$(dirname "$0")" || exit 1
C=../../tiles/c
CC=../../../keyboard/makes_sense/web/wasi-sdk/bin/clang
[ -x $CC ] || { echo "run keyboard/makes_sense/web/setup.sh first"; exit 1; }
[ -f chip.h ] || { echo "run tiles.chip.page first (see ../README.md)"; exit 1; }
PATH=/usr/bin:/bin $CC --target=wasm32-wasi -O2 -Wall -mexec-model=reactor -I. -I$C -I$C/host \
  web.c display.c back.c front.c $C/program.c $C/eco_net.c $C/gait.c $C/worlds_tables.c $C/host/memory.c \
  -o ../public/world.wasm || exit 1
echo "world.wasm: $(($(wc -c < ../public/world.wasm))) bytes"
