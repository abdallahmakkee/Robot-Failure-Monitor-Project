#!/usr/bin/env bash
# Record attempts of our BC-RNN policy (epoch 350) in the dataset's format, several runs in parallel.
# Run inside WSL/Linux with sim-env active, from the project folder:
#     bash sim/record_attempts.sh train 250 1000 1250 1500 1750   # monitor training: 4 runs x 250, seeds 1000..1999
#     bash sim/record_attempts.sh test 125 2000 2125 2250 2375    # fresh loop attempts: 4 runs x 125, seeds 2000..2499
# Output: experiments/results/closed_loop/<name>_s<seed>.hdf5 (+ .log); used by the E3 closed loop (analysis plan).
set -u
NAME=$1; N=$2; shift 2
CK=experiments/results/bc_rnn_can_ph/bc_rnn_can_ph/20261125092839/models/model_epoch_350_low_dim_v15_success_0.68.pth
OUT=experiments/results/closed_loop
mkdir -p "$OUT"
export PYTHONPATH= MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa
for s in "$@"; do
  python -m robomimic.scripts.run_trained_agent --agent "$CK" --n_rollouts "$N" --horizon 400 --seed "$s" \
    --dataset_path "$OUT/${NAME}_s$s.hdf5" --dataset_obs > "$OUT/${NAME}_s$s.log" 2>&1 &
done
wait
grep -H "Success_Rate" "$OUT"/${NAME}_s*.log
