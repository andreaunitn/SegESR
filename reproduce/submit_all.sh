#!/bin/bash
# Submits the evaluation of every reproduced method (cluster/onestep_baselines.sh, our protocol: RealSR, DRealSR,
# DIV2K), one job per method; the slow multi-step methods get one job per dataset, and on DIV2K (3000 images) a chain
# of follow-up jobs (afterany) that resume an interrupted generation, since a job lasts at most 24 hours. Every job
# skips what is already scored (SKIP_SCORED), so the script can be run again after a failure.
# Run reproduce/<method>/setup.sh first (login node). Usage (from the repository root):
#   bash reproduce/submit_all.sh                 # every method below
#   bash reproduce/submit_all.sh adcsr sinsr     # only these
set -euo pipefail

rev="$(git rev-parse --short HEAD)"
fast=(sinsr bimacosr adcsr tinysr tsdsr s3diff invsr resshift)
slow=(pasd diffbir stablesr)          # multi-step: one job per dataset
declare -A div2k_links=([pasd]=1 [diffbir]=2 [stablesr]=3)
chosen=("$@")
[ ${#chosen[@]} -gt 0 ] || chosen=("${fast[@]}" "${slow[@]}")

submit() {   # submit <model> <datasets> [dependency]: prints the job id
    local dep=()
    [ -n "${3:-}" ] && dep=(--dependency="afterany:$3")
    MODELS="$1" DATASETS="$2" SKIP_SCORED=1 sbatch --parsable --exclude=node112 "${dep[@]}" \
        --comment="code:$rev run:repro_$1" cluster/onestep_baselines.sh
}

for m in "${chosen[@]}"; do
    if [[ " ${slow[*]} " == *" $m "* ]]; then
        echo "$m RealSR: $(submit "$m" RealSR)"
        echo "$m DRealSR: $(submit "$m" DRealSR)"
        id="$(submit "$m" DIV2K)"
        echo "$m DIV2K: $id"
        for ((i = 1; i < ${div2k_links[$m]}; i++)); do
            id="$(submit "$m" DIV2K "$id")"
            echo "$m DIV2K (follow-up $i): $id"
        done
    else
        echo "$m: $(submit "$m" "RealSR DRealSR DIV2K")"
    fi
done
