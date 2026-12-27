#!/bin/bash
# `swift <command> ...`, working around two leftovers that an in-place upgrade
# of the Command Line Tools can leave behind. Each workaround is applied only
# when its leftover is present, and nothing outside build/ is written.
#
#   * usr/include/swift/module.modulemap next to bridging.modulemap: both
#     define SwiftBridging, so `import Foundation` fails. A VFS overlay hides
#     the old one.
#   * *.private.swiftinterface older than the public one in SwiftPM's manifest
#     libraries: no Package.swift links. SwiftPM is pointed at a cleaned copy.
#
# Reinstalling the Command Line Tools fixes both for good.
#
# usage: scripts/swiftw.sh build|run|test [swift arguments]
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
CLT="$(xcode-select -p)"
command_name="${1:?usage: scripts/swiftw.sh build|run|test [arguments]}"
shift

flags=()

include="$CLT/usr/include/swift"
if [[ -f "$include/module.modulemap" && -f "$include/bridging.modulemap" ]]; then
    mkdir -p "$ROOT/build/clt-fix"
    : > "$ROOT/build/clt-fix/empty.modulemap"
    overlay="$ROOT/build/clt-fix/overlay.yaml"
    cat > "$overlay" <<EOF
{ "version": 0, "case-sensitive": "false",
  "roots": [ { "type": "file", "name": "$include/module.modulemap",
               "external-contents": "$ROOT/build/clt-fix/empty.modulemap" } ] }
EOF
    flags+=(-Xswiftc -vfsoverlay -Xswiftc "$overlay"
        -Xswiftc -Xcc -Xswiftc -ivfsoverlay -Xswiftc -Xcc -Xswiftc "$overlay"
        -Xcc -ivfsoverlay -Xcc "$overlay")
    # SwiftPM compiles a dependency's plugin with flags of its own.
    flags+=(-Xbuild-tools-swiftc -vfsoverlay -Xbuild-tools-swiftc "$overlay"
        -Xbuild-tools-swiftc -Xcc -Xbuild-tools-swiftc -ivfsoverlay
        -Xbuild-tools-swiftc -Xcc -Xbuild-tools-swiftc "$overlay")
fi

manifest="$CLT/usr/lib/swift/pm/ManifestAPI"
private="$manifest/PackageDescription.swiftmodule/arm64-apple-macos.private.swiftinterface"
public="$manifest/PackageDescription.swiftmodule/arm64-apple-macos.swiftinterface"
if [[ -f "$private" && "$private" -ot "$public" ]]; then
    libs="$ROOT/build/swiftpm-libs"
    if [[ ! -d "$libs/ManifestAPI" ]]; then
        mkdir -p "$libs"
        cp -R "$manifest" "$CLT/usr/lib/swift/pm/PluginAPI" "$libs/"
        find "$libs" -name '*.private.swiftinterface' -delete
    fi
    export SWIFTPM_CUSTOM_LIBS_DIR="$libs"
fi

# Swift Testing is in the Command Line Tools, outside the default search paths.
testing="$CLT/Library/Developer/Frameworks"
if [[ "$command_name" == test && -d "$testing/Testing.framework" ]]; then
    flags+=(-Xswiftc -F -Xswiftc "$testing" -Xlinker -F -Xlinker "$testing"
        -Xlinker -rpath -Xlinker "$testing"
        -Xlinker -rpath -Xlinker "$CLT/Library/Developer/usr/lib")
fi

if ! xcrun --find xctest >/dev/null 2>&1; then
    export SKYFALL_NO_XCTEST=1
fi

exec swift "$command_name" --package-path "$ROOT/swift" ${flags[@]+"${flags[@]}"} "$@"
