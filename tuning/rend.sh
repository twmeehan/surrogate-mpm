#!/bin/bash
# rend.sh NAME TAG RADIUS BOX_X BOX_Z WALL_X SEL [eye xyz target xyz]  -> tuning/final/NAME/NAME_TAG.mp4 and sheet_TAG.png
cd /home/timothy/Repos/MPM
FFMPEG=$(.venv/bin/python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
n=$1; tag=$2; rad=$3; bx=$4; bz=$5; wx=$6; sel=$7; shift 7
d=tuning/final/$n; o=$d/render_$tag; mkdir -p $o
tuning/render_tune $d/frames $o $rad 0.3 0 2 0 $bx 1.0 0 0.6 0 $bz $wx "$@" > /dev/null
"$FFMPEG" -y -loglevel error -framerate 60 -i $o/frame_%04d.png -c:v libx264 -crf 15 -pix_fmt yuv420p $d/${n}_$tag.mp4
"$FFMPEG" -y -loglevel error -i $o/frame_%04d.png -vf "select='$sel',scale=640:360,tile=2x2" -frames:v 1 $d/sheet_$tag.png
echo "$n $tag: $(ls $o | wc -l) frames, $(du -h $d/${n}_$tag.mp4 | cut -f1)"
