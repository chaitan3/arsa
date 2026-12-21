#!/usr/bin/env bash
# Regenerate Android launcher icon PNGs and TV banner from the SVG sources.
set -euo pipefail

here="$(cd "$(dirname "$0")" && pwd)"
res="$here/../app/src/main/res"

for spec in "mdpi 48" "hdpi 72" "xhdpi 96" "xxhdpi 144" "xxxhdpi 192"; do
    read -r density size <<<"$spec"
    rsvg-convert -w "$size" -h "$size" "$here/ic_launcher.svg" \
        -o "$res/mipmap-$density/ic_launcher.png"
    rsvg-convert -w "$size" -h "$size" "$here/ic_launcher_round.svg" \
        -o "$res/mipmap-$density/ic_launcher_round.png"
done

rsvg-convert -w 320 -h 180 "$here/ic_launcher_banner.svg" \
    -o "$res/drawable-xhdpi/ic_launcher_banner.png"
