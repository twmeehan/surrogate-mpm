#!/usr/bin/env bash
# Try one parameter set for the snow look, without touching frames/ or render/.
#   tuning/try.sh NAME [mpm options...]     e.g.  tuning/try.sh slide sticky=0 friction=0.3
# Writes tuning/NAME/{frames,render} and tuning/NAME/sheet.png (six frames side by side).
# FRAMES=n sets the run length (default 40 frames = 0.67 s).
set -euo pipefail
cd "$(dirname "$0")/.."
name=$1; shift
dir=tuning/$name
FRAMES=${FRAMES:-40}
mkdir -p "$dir"
echo "$*" > "$dir/params.txt"
./build/mpm "$@" out="$dir" frames="$FRAMES" > "$dir/log.txt" 2>&1
./build/render "$dir/frames" "$dir/render" >> "$dir/log.txt" 2>&1
FFMPEG=$(.venv/bin/python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
last=$((FRAMES - 1))
"$FFMPEG" -y -loglevel error -i "$dir/render/frame_%04d.png" \
    -vf "select='eq(n,3)+eq(n,5)+eq(n,8)+eq(n,13)+eq(n,22)+eq(n,$last)',crop=960:480:200:200,scale=640:320,tile=3x2" \
    -frames:v 1 "$dir/sheet.png"
echo "$name done: $(grep -c NON-FINITE "$dir/log.txt" || true) non-finite frames"
