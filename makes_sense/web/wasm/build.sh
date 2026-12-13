#!/bin/zsh
# Build the keyboard as WebAssembly: ../public/keyboard.wasm, with the engine sized for ../public/model.bin (its
# width, layers and MLP width at bytes 5, 6 and 8, as the firmware build sizes it), so write the inputs first.
# Needs the wasi-sdk compiler in ../wasi-sdk (../setup.sh fetches it).
cd "$(dirname "$0")" || exit 1
FIRMWARE=../../firmware
CC=../wasi-sdk/bin/clang
[[ -x $CC ]] || { echo "run ../setup.sh first"; exit 1; }
[[ -f ../public/model.bin ]] || { echo "write the inputs first: python -m makes_sense.firmware.web_inputs"; exit 1; }
SHAPE=($(od -An -tu1 -j5 -N4 ../public/model.bin))
$CC --target=wasm32-wasi -std=c11 -O2 -Wall -Wextra -Werror -mexec-model=reactor -DMS_SCOPE \
  -DMS_MAX_WIDTH=${SHAPE[1]} -DMS_MAX_LAYERS=${SHAPE[2]} -DMS_MAX_HIDDEN=${SHAPE[4]} \
  -I$FIRMWARE/engine -I$FIRMWARE/keyboard \
  web.c $FIRMWARE/keyboard/{keyboard,words,guard,secrets,desk}.c \
  -o ../public/keyboard.wasm || exit 1
echo "keyboard.wasm: $(stat -f %z ../public/keyboard.wasm 2>/dev/null || stat -c %s ../public/keyboard.wasm) bytes"
