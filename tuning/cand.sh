#!/usr/bin/env bash
# Judge one candidate snow setting on two scenes: a thrown ball and a tilted falling block.
#   tuning/cand.sh NAME [mpm options...]
# Writes tuning/cand/NAME/{ball,block}/ and tuning/cand/NAME/sheet.png (ball on top, block below).
# Frames are deleted after rendering; KEEP=1 keeps them.
set -uo pipefail
cd "$(dirname "$0")/.."
name=$1; shift
d=tuning/cand/$name
mkdir -p "$d/ball" "$d/block"; echo "$*" > "$d/params.txt"
R=${R:-0.0102}
./build/mpm particles=200000 ball_radius=0.15 ball_x=0.47 ball_y=0.5 throw_vx=0.6 throw_vy=-8 sticky=0 friction=0.6 "$@" out="$d/ball" frames=50 write_frames=1 > "$d/ball.log" 2>&1
./build/mpm scene=block particles=200000 ball_x=0.5 ball_y=0.52 throw_vx=0 throw_vy=0 block_tilt=20 sticky=0 friction=0.6 "$@" out="$d/block" frames=100 > "$d/block.log" 2>&1
FFMPEG=$(.venv/bin/python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
for s in ball block; do
  mkdir -p "$d/$s/render"; tuning/render_tune "$d/$s/frames" "$d/$s/render" $R 0.3 0 5 0 1 1.0 > "$d/$s.render.log" 2>&1 || { echo "render failed: $d/$s"; continue; }
  tuning/motion "$d/$s/frames" > "$d/$s.motion.txt" 2>&1
  [ "${KEEP:-0}" = 1 ] || rm -rf "$d/$s/frames"
done
"$FFMPEG" -y -loglevel error -i "$d/ball/render/frame_%04d.png" -vf "select='eq(n,5)+eq(n,12)+eq(n,25)+eq(n,49)',crop=1000:560:140:130,scale=480:270,tile=4x1" -frames:v 1 "$d/ball.png"
"$FFMPEG" -y -loglevel error -i "$d/block/render/frame_%04d.png" -vf "select='eq(n,22)+eq(n,35)+eq(n,55)+eq(n,99)',crop=1000:560:140:130,scale=480:270,tile=4x1" -frames:v 1 "$d/block.png"
"$FFMPEG" -y -loglevel error -i "$d/ball.png" -i "$d/block.png" -filter_complex vstack "$d/sheet.png"
echo "$name: ball $(grep -c NON-FINITE "$d/ball.log") bad, $(grep '^frame  49' "$d/ball.log" | cut -c11-70) | block $(grep -c NON-FINITE "$d/block.log") bad, $(grep '^frame  99' "$d/block.log" | cut -c11-70)"
echo "$name motion: ball $(tail -1 "$d/ball.motion.txt") || block $(tail -1 "$d/block.motion.txt")"
