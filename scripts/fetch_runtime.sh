#!/usr/bin/env bash
# Fetch the speech runtime: the two sherpa-onnx dylibs the app bundle ships,
# into build/runtime/lib/, verified against config/runtime.lock (written from
# the fetched files when absent). The language model runs on llama.cpp, which
# scripts/build_llama.sh builds.
#
# scripts/fetch_runtime.sh
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
source "$root/config/app.env"
runtime="$root/build/runtime"
lock="$root/config/runtime.lock"
rm -rf "$runtime/lib"
mkdir -p "$runtime/lib"

echo "==> extracting the sherpa-onnx dylibs"
# The voice stack dlopen's libsherpa-onnx-c-api.dylib, which links
# @rpath/libonnxruntime.dylib; both ship in Contents/Frameworks. The tarball
# is the same file config/models.lock pins for onboarding.
sherpa_version="$SHERPA_ONNX_VERSION"
sherpa_url="https://github.com/k2-fsa/sherpa-onnx/releases/download/v${sherpa_version}/sherpa-onnx-v${sherpa_version}-osx-arm64-shared.tar.bz2"
sherpa_tar="$runtime/sherpa-onnx-v${sherpa_version}-osx-arm64-shared.tar.bz2"
if [[ ! -f "$sherpa_tar" ]]; then
	echo "    sherpa-onnx: $sherpa_url"
	curl -fL -o "$sherpa_tar" "$sherpa_url"
fi
rm -rf "$runtime/sherpa"
mkdir -p "$runtime/sherpa"
tar -xjf "$sherpa_tar" -C "$runtime/sherpa" \
	"sherpa-onnx-v${sherpa_version}-osx-arm64-shared/lib/libsherpa-onnx-c-api.dylib" \
	"sherpa-onnx-v${sherpa_version}-osx-arm64-shared/lib/libonnxruntime.dylib"
cp "$runtime/sherpa/sherpa-onnx-v${sherpa_version}-osx-arm64-shared/lib/libsherpa-onnx-c-api.dylib" \
	"$runtime/lib/libsherpa-onnx-c-api.dylib"
cp "$runtime/sherpa/sherpa-onnx-v${sherpa_version}-osx-arm64-shared/lib/libonnxruntime.dylib" \
	"$runtime/lib/libonnxruntime.dylib"

echo "==> verifying against config/runtime.lock"
if [[ ! -s "$lock" ]]; then
  {
    echo "# SHA-256 of the speech dylibs scripts/build_app.sh copies into"
    echo "# Contents/Frameworks/. Written by scripts/fetch_runtime.sh; verified on"
    echo "# every fetch and build."
    echo "SHERPA_ONNX_VERSION=$SHERPA_ONNX_VERSION"
    echo "LIBSHERPA_SHA256=$(shasum -a 256 "$runtime/lib/libsherpa-onnx-c-api.dylib" | awk '{print $1}')"
    echo "LIBONNXRUNTIME_SHA256=$(shasum -a 256 "$runtime/lib/libonnxruntime.dylib" | awk '{print $1}')"
  } > "$lock"
fi
verify_pair() {
  local key="$1" file="$2"
  local want got
  want="$(grep "^$key=" "$lock" | cut -d= -f2)"
  got="$(shasum -a 256 "$file" | awk '{print $1}')"
  [[ -n "$want" && "$want" == "$got" ]] || {
    echo "$file does not match config/runtime.lock ($key)" >&2
    echo "  locked: ${want:-<none>}  fetched: $got" >&2
    exit 1
  }
  echo "  $(basename "$file") OK ($got)"
}
verify_pair LIBSHERPA_SHA256 "$runtime/lib/libsherpa-onnx-c-api.dylib"
verify_pair LIBONNXRUNTIME_SHA256 "$runtime/lib/libonnxruntime.dylib"
echo "==> build/runtime ready"