#!/bin/zsh
# Fetch the compiler that builds the keyboard for the browser (wasi-sdk) into ./wasi-sdk, once, and the page's
# packages.
cd "$(dirname "$0")" || exit 1
VERSION=25
if [[ ! -d wasi-sdk ]]; then
  case "$(uname -s)-$(uname -m)" in
    Darwin-arm64) HOST=arm64-macos ;;
    Darwin-x86_64) HOST=x86_64-macos ;;
    Linux-x86_64) HOST=x86_64-linux ;;
    Linux-aarch64) HOST=arm64-linux ;;
    *) echo "no wasi-sdk download known for $(uname -s) $(uname -m)"; exit 1 ;;
  esac
  FILE=wasi-sdk-$VERSION.0-$HOST.tar.gz
  curl -L --fail -o "$FILE" "https://github.com/WebAssembly/wasi-sdk/releases/download/wasi-sdk-$VERSION/$FILE" || exit 1
  mkdir wasi-sdk && tar xf "$FILE" -C wasi-sdk --strip-components 1 && rm "$FILE" || exit 1
fi
bun install || exit 1
echo "ready: write the inputs (python -m makes_sense.firmware.web_inputs), then bun run wasm"
