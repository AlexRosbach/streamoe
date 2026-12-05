#!/bin/sh
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
set -eu
repo=$(cd "$(dirname "$0")/../.." && pwd)
destination=${1:-"$PWD/StreamOE.app"}
if [ -e "$destination" ]; then
    echo "Choose a new destination; $destination already exists." >&2
    exit 1
fi
# Assemble in a sibling temporary directory. A failed build never replaces an installed app.
parent=$(dirname "$destination")
mkdir -p "$parent"
stage=$(mktemp -d "$parent/.streamoe-build.XXXXXX")
app="$stage/StreamOE.app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources/Licenses"
xcrun swiftc -parse-as-library -O -target arm64-apple-macos13.0 \
    "$repo/tools/mac/ModelServer.swift" "$repo/tools/mac/StreamOE.swift" \
    -o "$app/Contents/MacOS/StreamOE"
cp "$repo/tools/mac/Info.plist" "$app/Contents/Info.plist"
cp "$repo/NOTICE" "$repo/LICENSE.md" "$repo/LICENSE-MIT" "$app/Contents/Resources/Licenses/"
cp "$repo/crates/streammoe-metal/NOTICE" "$app/Contents/Resources/Licenses/Metal-NOTICE"
cp "$repo/crates/streammoe-metal/LICENSE" "$app/Contents/Resources/Licenses/Metal-LICENSE"
cp "$repo/tools/chat/patches/LICENSE-llama.cpp" "$app/Contents/Resources/Licenses/GGML-LICENSE"
plutil -lint "$app/Contents/Info.plist"
codesign --force --sign - "$app"
codesign --verify --strict "$app"
mv "$app" "$destination"
rmdir "$stage"
echo "$destination"
