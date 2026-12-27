#!/bin/bash
# Fetch the pinned llama.cpp release and build it as static libraries for
# macOS 14, into build/llama-install/. The Swift package links against those.
# The Metal shaders are embedded as source and compiled by the OS at run time,
# so the Command Line Tools are enough (no Xcode). Needs cmake.
#
# usage: scripts/build_llama.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
LLAMA_TAG="v1.2.0"
LLAMA_COMMIT="7b923e60af99239b876f33c192b736623ab573cf"

command -v cmake >/dev/null || { echo "cmake is missing: brew install cmake" >&2; exit 1; }

source_dir="$ROOT/build/llama.cpp"
if [[ ! -d "$source_dir/.git" ]]; then
    git clone --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$source_dir"
fi
actual="$(git -C "$source_dir" rev-parse HEAD)"
if [[ "$actual" != "$LLAMA_COMMIT" ]]; then
    echo "llama.cpp is at $actual, expected $LLAMA_COMMIT ($LLAMA_TAG); remove $source_dir and retry" >&2
    exit 1
fi

cmake -S "$source_dir" -B "$ROOT/build/llama-build" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0 \
    -DCMAKE_OSX_ARCHITECTURES=arm64 \
    -DCMAKE_INSTALL_PREFIX="$ROOT/build/llama-install" \
    -DBUILD_SHARED_LIBS=OFF \
    -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON \
    -DGGML_OPENMP=OFF -DGGML_NATIVE=OFF \
    -DLLAMA_BUILD_MTMD=ON -DMTMD_VIDEO=OFF \
    -DLLAMA_BUILD_COMMON=OFF -DLLAMA_BUILD_TOOLS=OFF -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF \
    -DLLAMA_OPENSSL=OFF
cmake --build "$ROOT/build/llama-build" --parallel
cmake --install "$ROOT/build/llama-build" >/dev/null
# The vision library needs these two, which llama.cpp does not install.
cp "$ROOT/build/llama-build/vendor/hash/libvendor-hash.a" \
    "$ROOT/build/llama-build/vendor/wuffs/libvendor-wuffs.a" "$ROOT/build/llama-install/lib/"
echo "llama.cpp $LLAMA_TAG installed in $ROOT/build/llama-install"
