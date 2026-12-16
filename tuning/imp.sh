#!/bin/bash
# imp.sh NAME [opts]  -> 8 m/s straight-down snowball, 128 grid, 50k, 40 frames, in tuning/imp/NAME (no frames kept). Prints width and iterations.
cd /home/timothy/Repos/MPM
n=$1; shift; d=tuning/imp/$n; mkdir -p $d
P="min_hardening=1 crit_compress=1.4e-2 hardening=30 max_hardening=35 sticky=0 friction=0.6 crit_stretch=5e-3 noise=0.66 noise_scale=0.05 noise_seam=0.3 loose=0.3 ball_x=1.0 ball_y=0.6 throw_vx=0 throw_vy=-8 particles=50000 box_x=2 box_z=2 write_frames=${WF:-0} $*"
echo "$P" > $d/params.txt
s=$(date +%s.%N); ./build/mpm $P out=$d frames=${FRAMES:-40} > $d/log.txt 2>&1; e=$(date +%s.%N)
last=$(grep '^frame' $d/log.txt | tail -1)
echo "$n | $(echo "$e - $s" | bc | cut -c1-5)s | bad $(grep -c NON-FINITE $d/log.txt) | $(echo "$last" | awk '{gsub(/[\[\],]/," "); printf "width %.2f x %.2f  top %.3f", $5-$4, $11-$10, $8}') | $(grep -o 'implicit: [0-9.]* iterations per step, mean final residual [0-9.e-]*' $d/log.txt | sed 's/iterations per step, mean final residual/it, res/')"
