#!/usr/bin/env bash
# Quick ball-only trial: tuning/ball.sh NAME [mpm options...]  -> tuning/cand/NAME/ball.png (4 frames)
set -uo pipefail
cd "$(dirname "$0")/.."
name=$1; shift
d=tuning/cand/$name
mkdir -p "$d/ball/render"; echo "$*" > "$d/params.txt"
./build/mpm particles=200000 ball_radius=0.15 ball_x=0.47 ball_y=0.5 throw_vx=0.6 throw_vy=-8 sticky=0 friction=0.6 "$@" out="$d/ball" frames=50 > "$d/ball.log" 2>&1
tuning/render_tune "$d/ball/frames" "$d/ball/render" ${R:-0.0102} 0.3 0 5 0 1 1.0 > /dev/null 2>&1
tuning/motion "$d/ball/frames" > "$d/ball.motion.txt" 2>&1
rm -rf "$d/ball/frames"
FFMPEG=$(.venv/bin/python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
"$FFMPEG" -y -loglevel error -i "$d/ball/render/frame_%04d.png" -vf "select='eq(n,5)+eq(n,12)+eq(n,25)+eq(n,49)',crop=1000:560:140:130,scale=480:270,tile=4x1" -frames:v 1 "$d/ball.png"
echo "$name: $(grep -c NON-FINITE "$d/ball.log") bad | $(tail -1 "$d/ball.motion.txt")"
