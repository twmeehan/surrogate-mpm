#!/usr/bin/env bash
# Re-render tuning/NAME/frames with the tunable renderer and rebuild its contact sheet.
#   tuning/sheet.sh NAME [radius lump smooth_r smooth_n smooth_z]
set -euo pipefail
cd "$(dirname "$0")"
name=$1; shift
[ $# -eq 0 ] && set -- 0.0042 0.3 0 3 0
./render_tune "$name/frames" "$name/render" "$@" > /dev/null
n=$(ls "$name/render" | wc -l); last=$((n - 1))
# FR="20 30 45 70 100" picks the five frames shown before the last one.
sel=$(for f in ${FR:-3 5 8 13 22}; do printf "eq(n,%s)+" "$f"; done); sel=${sel%+}
FFMPEG=$(../.venv/bin/python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
"$FFMPEG" -y -loglevel error -i "$name/render/frame_%04d.png" \
    -vf "select='$sel+eq(n,$last)',crop=960:480:200:200,scale=640:320,tile=3x2" \
    -frames:v 1 "$name/sheet.png"
