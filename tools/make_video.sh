#!/usr/bin/env bash
# Encode render/frame_XXXX.png into render/snow.mp4 (60 fps).
# Uses the ffmpeg binary bundled with the imageio-ffmpeg Python package,
# installed into .venv on first use (no system ffmpeg needed).
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -x .venv/bin/python ]; then
    python3 -m venv .venv
    .venv/bin/pip install --quiet imageio-ffmpeg
fi
FFMPEG=$(.venv/bin/python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")

"$FFMPEG" -y -loglevel error -framerate 60 -i render/frame_%04d.png \
    -c:v libx264 -crf 18 -pix_fmt yuv420p render/snow.mp4
echo "wrote render/snow.mp4"
