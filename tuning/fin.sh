#!/bin/bash
# fin.sh NAME FRAMES [mpm options...]  -> tuning/final/NAME (simulation only; frames kept for rendering)
cd /home/timothy/Repos/MPM
n=$1; fr=$2; shift 2
M="min_hardening=1 crit_stretch=1.7e-3 crit_compress=1.4e-2 hardening=30 max_hardening=35 sticky=0 friction=0.6 brittle=20 loose=0.3 noise=0.4 noise_scale=0.06 noise_seam=0.3 grid_res=192 dt=3.3e-5"
d=tuning/final/$n; mkdir -p $d
echo "$M $*" > $d/params.txt
s=$(date +%s)
./build/mpm $M "$@" out=$d frames=$fr > $d/log.txt 2>&1
echo "$n: $(( $(date +%s) - s )) s | bad $(grep -c NON-FINITE $d/log.txt) | $(grep "^frame *$((fr-1)) " $d/log.txt | cut -c11-70) | $(tuning/motion $d/frames | tail -1)"
