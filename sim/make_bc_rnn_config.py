"""Write the training config for our own robot policy (BC-RNN on the Can human demos).

BC-RNN = behaviour cloning with a recurrent network: the robot learns to copy
the ~200 human demonstrations, remembering the last 10 steps (an LSTM).
Settings follow the RoboMimic paper's BC-RNN for Can (low-dim): 2000 epochs
of 100 steps (~10 hours on a laptop CPU), except:
  - 25 test attempts every 50 epochs instead of 50, to save time;
  - no GPU, no training videos.

Run inside WSL with sim-env active:
    PYTHONPATH= python sim/make_bc_rnn_config.py
Writes configs/bc_rnn_can_ph.json.
"""
from pathlib import Path

from robomimic.config import config_factory

ROOT = Path(__file__).resolve().parents[1]
DEMOS = ROOT / "data/raw/robomimic/v1.5/can/ph/low_dim_v15.hdf5"
OUT = ROOT / "configs/bc_rnn_can_ph.json"
RUNS = ROOT / "experiments/results/bc_rnn_can_ph"   # git-ignored

c = config_factory("bc")
with c.values_unlocked():
    c.experiment.name = "bc_rnn_can_ph"
    c.experiment.validate = False
    c.experiment.logging.log_tb = False
    c.experiment.render_video = False
    c.experiment.save.every_n_epochs = 50
    c.experiment.save.on_best_rollout_success_rate = True
    c.experiment.rollout.enabled = True
    c.experiment.rollout.n = 25
    c.experiment.rollout.rate = 50
    c.experiment.rollout.horizon = 400

    c.train.data = [{"path": str(DEMOS)}]
    c.train.output_dir = str(RUNS)
    c.train.cuda = False
    c.train.seq_length = 10
    c.train.batch_size = 100
    c.train.num_epochs = 2000
    c.train.hdf5_use_swmr = False
    c.train.seed = 1

    c.algo.rnn.enabled = True
    c.algo.rnn.horizon = 10
    c.algo.rnn.hidden_dim = 400
    c.algo.rnn.num_layers = 2
    c.algo.gmm.enabled = True
    c.algo.gmm.num_modes = 5
    c.algo.actor_layer_dims = []

    c.observation.modalities.obs.low_dim = [
        "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object"]

OUT.parent.mkdir(exist_ok=True)
c.dump(filename=str(OUT))
print("wrote", OUT)
