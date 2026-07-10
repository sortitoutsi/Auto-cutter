#!/usr/bin/env bash
# Build a lightweight macOS launcher app: dist/Image Cropper.app
#
# The app is a thin double-clickable wrapper that runs the GUI from the
# project venv — no terminal involved. It is NOT self-contained (the venv
# must stay where it is); for a distributable bundle use ./build_binary.sh.
#
# Usage:
#   scripts/make_launcher_app.sh             # uses ./.venv
#   scripts/make_launcher_app.sh /opt/venv   # custom venv

set -euo pipefail
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

if [[ "$(uname -s)" != "Darwin" ]]; then
    echo "ERROR: launcher .app bundles are macOS-only. On Windows use install.ps1 (Start Menu shortcut)." >&2
    exit 1
fi

VENV="${1:-$REPO_DIR/.venv}"
VENV="$(cd "$VENV" 2>/dev/null && pwd)" || { echo "ERROR: venv not found. Run ./install.sh first." >&2; exit 1; }
BIN="$VENV/bin/image-cropper"
if [[ ! -x "$BIN" ]]; then
    echo "ERROR: $BIN not found. Run ./install.sh first." >&2
    exit 1
fi

VERSION=$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml | head -1)
APP="dist/Image Cropper.app"

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"

cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
    <key>CFBundleName</key>            <string>Image Cropper</string>
    <key>CFBundleDisplayName</key>     <string>Image Cropper</string>
    <key>CFBundleIdentifier</key>      <string>com.krissmed.imagecropper</string>
    <key>CFBundleVersion</key>         <string>${VERSION}</string>
    <key>CFBundleShortVersionString</key> <string>${VERSION}</string>
    <key>CFBundlePackageType</key>     <string>APPL</string>
    <key>CFBundleExecutable</key>      <string>image-cropper</string>
    <key>NSHighResolutionCapable</key> <true/>
    <key>LSMinimumSystemVersion</key>  <string>11.0</string>
</dict>
</plist>
PLIST

# Launcher stub: absolute venv path baked in at build time. Errors go to a
# dialog because there is no terminal to print to when opened from Finder.
cat > "$APP/Contents/MacOS/image-cropper" <<STUB
#!/bin/bash
BIN="$BIN"
if [[ ! -x "\$BIN" ]]; then
    /usr/bin/osascript -e 'display alert "Image Cropper" message "The Python environment at $VENV is missing. Re-run install.sh in the project folder." as critical'
    exit 1
fi
exec "\$BIN" "\$@"
STUB
chmod +x "$APP/Contents/MacOS/image-cropper"

echo "Built: $APP (wraps $BIN)"
echo "Install with: make install-app"
