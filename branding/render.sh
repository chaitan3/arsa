#!/usr/bin/env bash
# Regenerate Android launcher icons/banner and embedded web icons from the
# SVG sources in this directory.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/.." && pwd)"
res="$repo/android/app/src/main/res"
assets="$repo/crates/server/assets"
mkdir -p "$assets"

for spec in "mdpi 48" "hdpi 72" "xhdpi 96" "xxhdpi 144" "xxxhdpi 192"; do
    read -r density size <<<"$spec"
    rsvg-convert -w "$size" -h "$size" "$here/ic_launcher.svg" \
        -o "$res/mipmap-$density/ic_launcher.png"
    rsvg-convert -w "$size" -h "$size" "$here/ic_launcher_round.svg" \
        -o "$res/mipmap-$density/ic_launcher_round.png"
done

rsvg-convert -w 320 -h 180 "$here/ic_launcher_banner.svg" \
    -o "$res/drawable-xhdpi/ic_launcher_banner.png"

# Web favicons, touch icon, PWA icons, and web app manifest.
cp "$here/ic_launcher.svg" "$assets/favicon.svg"
rsvg-convert -w 32 -h 32 "$here/ic_launcher.svg" -o "$assets/favicon-32.png"
rsvg-convert -w 180 -h 180 "$here/ic_launcher_maskable.svg" \
    -o "$assets/apple-touch-icon.png"
rsvg-convert -w 192 -h 192 "$here/ic_launcher_maskable.svg" \
    -o "$assets/icon-192.png"
rsvg-convert -w 512 -h 512 "$here/ic_launcher_maskable.svg" \
    -o "$assets/icon-512.png"

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
for size in 16 32 48; do
    rsvg-convert -w "$size" -h "$size" "$here/ic_launcher.svg" \
        -o "$tmp/$size.png"
done
python3 - "$tmp" "$assets/favicon.ico" <<'PY'
import pathlib
import struct
import sys

tmp = pathlib.Path(sys.argv[1])
out = pathlib.Path(sys.argv[2])
sizes = [16, 32, 48]
images = [(tmp / f"{size}.png").read_bytes() for size in sizes]
header = struct.pack("<HHH", 0, 1, len(sizes))
offset = 6 + 16 * len(sizes)
entries = bytearray()
data = bytearray()
for size, image in zip(sizes, images):
    entries += struct.pack("<BBBBHHII", size, size, 0, 0, 1, 32, len(image), offset)
    data += image
    offset += len(image)
out.write_bytes(header + entries + data)
PY
