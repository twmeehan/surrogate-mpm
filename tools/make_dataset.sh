#!/usr/bin/env bash
# Generate surrogate training data: many snowball throws with the explicit
# solver, each writing grid-update pairs (format: see dump_grid_pair in src/io.cu).
#
#   tools/make_dataset.sh [RUNS] [OUT_DIR]        defaults: 48 runs into data/
#
# Each run gets data/run_XXXX/ with pairs/, params.txt (the options it ran with)
# and log.txt. The throw is drawn at random from the ranges below, the same
# every time for a given run number; the snow material is left at its defaults.
# Finished runs are skipped, so the script can be stopped and started again.
# JOBS=n runs n simulations at once (default 3).
set -euo pipefail
cd "$(dirname "$0")/.."

RUNS=${1:-48}
OUT=${2:-data}
JOBS=${JOBS:-3}
SECONDS_SIMULATED=1     # the ball lands within about 0.3 s; the rest is the pile settling
FPS=60
PAIRS_EVERY=25          # timesteps between pairs (dt = 5e-5 s, so 800 pairs per run)

one_run() {
    local n=$1 dir
    dir=$(printf '%s/run_%04d' "$OUT" "$n")
    [ -e "$dir/done" ] && return 0
    rm -rf "$dir"; mkdir -p "$dir"

    # Particle count scales with the ball's volume, keeping the default
    # density of particles per grid cell.
    local params
    params=$(awk -v seed="$((1000 + n))" 'BEGIN {
        srand(seed)
        r  = 0.08 + 0.06 * rand()
        x  = 0.30 + 0.40 * rand()
        y  = 0.35 + 0.40 * rand()
        vx = -4 + 8 * rand()
        vy = -10 + 8 * rand()
        printf "ball_radius=%.4f ball_x=%.4f ball_y=%.4f throw_vx=%.3f throw_vy=%.3f particles=%d",
               r, x, y, vx, vy, 500000 * (r / 0.12) ^ 3
    }')
    echo "$params" > "$dir/params.txt"

    # shellcheck disable=SC2086
    if ./build/mpm $params out="$dir" write_frames=0 pairs_every=$PAIRS_EVERY \
           fps=$FPS frames=$((SECONDS_SIMULATED * FPS)) > "$dir/log.txt" 2>&1 \
       && ! grep -q 'NON-FINITE\|CUDA error' "$dir/log.txt"; then
        touch "$dir/done"
        echo "run $n ok      $params"
    else
        echo "run $n FAILED  $params  (see $dir/log.txt)"
    fi
}

mkdir -p "$OUT"
for ((n = 0; n < RUNS; ++n)); do
    while (( $(jobs -rp | wc -l) >= JOBS )); do wait -n; done
    one_run "$n" &
done
wait
echo "finished: $(ls -d "$OUT"/run_*/done 2>/dev/null | wc -l) of $RUNS runs complete in $OUT/"
