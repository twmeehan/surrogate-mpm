#!/bin/bash
# q.sh NAME SCENE(down|wall|block) [mpm options...]  -> tuning/fin/NAME ; quick test, no-grouping render
cd /home/timothy/Repos/MPM
FFMPEG=$(.venv/bin/python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
n=$1; sc=$2; shift 2
BASE="min_hardening=1 crit_stretch=1.7e-3 crit_compress=1.4e-2 hardening=30 max_hardening=35 sticky=0 friction=0.3 box_x=2 box_z=2"
CAM=""; FR=90; SEL="eq(n,8)+eq(n,14)+eq(n,30)+eq(n,89)"
case $sc in
 down)  S="ball_x=1.0 ball_y=0.6 throw_vx=0 throw_vy=-8 particles=50000";;
 wall)  S="ball_x=0.5 ball_y=0.55 throw_vx=8 throw_vy=0.9 particles=50000"; CAM="0 4.9 0.7 1.5 1.95 0.38 1.0"; SEL="eq(n,12)+eq(n,16)+eq(n,24)+eq(n,89)";;
 block) S="scene=block ball_x=1.0 ball_y=0.52 throw_vx=0 throw_vy=0 block_tilt=20 particles=100000"; FR=100; SEL="eq(n,20)+eq(n,28)+eq(n,45)+eq(n,99)";;
esac
d=tuning/fin/$n; mkdir -p $d/render
echo "$BASE $S $*" > $d/params.txt
./build/mpm $BASE $S "$@" out=$d frames=$FR > $d/log.txt 2>&1
R=${RAD:-0.0072}
tuning/render_tune $d/frames $d/render $R 0.3 0 2 0 2 1.0 0 0.6 0 2 $CAM > /dev/null
"$FFMPEG" -y -loglevel error -framerate 60 -i $d/render/frame_%04d.png -c:v libx264 -crf 16 -pix_fmt yuv420p $d/$n.mp4
"$FFMPEG" -y -loglevel error -i $d/render/frame_%04d.png -vf "select='$SEL',crop=960:540:160:120,scale=480:270,tile=4x1" -frames:v 1 $d/sheet.png
echo "$n: bad $(grep -c NON-FINITE $d/log.txt) | $(grep "^frame *$((FR-1)) " $d/log.txt | cut -c11-70) | $(tuning/motion $d/frames | tail -1)"
rm -rf $d/frames
