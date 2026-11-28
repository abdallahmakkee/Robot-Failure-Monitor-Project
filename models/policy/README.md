# Our robot policy (simulator, Can pick-and-place)

`bc_rnn_can_ph_epoch350.pth`: the BC-RNN policy we trained ourselves (task 02, simulator), used by every
closed-loop run (E3 re-fit extra: `sim/record_attempts.sh`; main E3: `sim/stop_and_retry.py --policy`).

- Trained with `python sim/make_bc_rnn_config.py`, then `python -m robomimic.scripts.train --config configs/bc_rnn_can_ph.json`
  (robomimic, Can "ph" human demonstrations, low-dimensional observations; LSTM 2 x 400, GMM 5 modes, CPU).
- Checkpoint chosen: epoch 350, success 0.68 in robomimic's own 25-rollout check during training
  (original name `model_epoch_350_low_dim_v15_success_0.68.pth`, run `20261125092839`).
- On 100 attempts (seed 490) it succeeds in 89; on the 500 fresh attempts of seeds 2000-2499, in 435 (87%).
- SHA-256: `83096c086b96a35dd620ac8e956a0d1a3e696e279b9b8bb2297cf8615bf54655`
- Size: 24 MB. It is the only file of the training run kept in git; the rest of `experiments/results/` is
  git-ignored. It loads only in the simulator environment (`sim/requirements-sim.txt`, WSL or Linux).
