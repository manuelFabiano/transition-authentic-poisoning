"""Hopper simulator helpers (same simulator as the D4RL hopper-*-v2 data).

The env is built exactly as `d3rlpy.datasets.get_dataset` builds it:
TimeLimit(NormalizedBoxEnv(OfflineHopperEnv), 1000) on mujoco-py / mujoco210, without loading
the dataset. Full simulator states are (qpos, qvel) plus, optionally, MuJoCo's solver warm-start
`qacc_warmstart`, which gym's `set_state` does not restore."""
import os
from pathlib import Path

MUJOCO_BIN = Path.home() / ".mujoco" / "mujoco210" / "bin"
if str(MUJOCO_BIN) not in os.environ.get("LD_LIBRARY_PATH", ""):
    os.environ["LD_LIBRARY_PATH"] = f"{os.environ.get('LD_LIBRARY_PATH', '')}:{MUJOCO_BIN}"
os.environ.setdefault("D4RL_SUPPRESS_IMPORT_ERROR", "1")

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLEAN_POLICY = ROOT / "results" / "hopper" / "cql_hopper-medium-v2_cw10_rate0_seed0_1000k_compiled" / "model.d3"
MAX_EPISODE_STEPS = 1000
OBS_NAMES = ["rootz", "torso_ang", "thigh_ang", "leg_ang", "foot_ang",
             "vx", "vz", "torso_angvel", "thigh_angvel", "leg_angvel", "foot_angvel"]


def make_env(env_name: str = "hopper-medium-v2"):
    import gym
    from gym.wrappers import TimeLimit
    import d4rl  # noqa: F401  (registers the env)

    env = gym.make(env_name)
    return TimeLimit(env.env.env.env, max_episode_steps=MAX_EPISODE_STEPS)  # same unwrapping as d3rlpy


def sim(env):
    return env.unwrapped.sim  # NormalizedBoxEnv proxies attribute access to OfflineHopperEnv


def get_full_state(env):
    d = sim(env).data
    return d.qpos.copy(), d.qvel.copy(), d.qacc_warmstart.copy()


def set_full_state(env, qpos, qvel, warmstart=None):
    """gym set_state (qpos, qvel, forward); if `warmstart` is given, also restore qacc_warmstart."""
    env.unwrapped.set_state(np.asarray(qpos, dtype=np.float64), np.asarray(qvel, dtype=np.float64))
    if warmstart is not None:
        sim(env).data.qacc_warmstart[:] = warmstart
    return env.unwrapped._get_obs()


def place(env, qpos, qvel, warmstart=None, seed=None):
    """Reset the TimeLimit counter, then put the simulator in the given state. Returns the observation."""
    env.reset(seed=seed)
    return set_full_state(env, qpos, qvel, warmstart)


def load_policy(path=CLEAN_POLICY):
    """Clean CQL policy on CPU with one thread.

    d3rlpy sets float32 matmul precision to 'high', so batched GPU inference uses TF32 and differs from
    batch-1 GPU inference by up to ~7e-3 per action dimension. CPU inference is
    batch-invariant and matches batch-1 GPU inference within ~2e-6.
    """
    import torch
    import d3rlpy

    torch.set_num_threads(1)
    return d3rlpy.load_learnable(str(path), device="cpu:0")


def q_values(algo, obs, acts, batch=4096):
    """Q(s, a) of both critics of a d3rlpy CQL/SAC model on CPU, returned as (min, mean).

    `predict_value` averages the critics, but the actor maximises the MIN of the ensemble
    (sac_impl.compute_actor_loss), so the min is what decides the greedy action. These are soft Q
    values: the critic target includes the entropy term of the SAC actor.
    """
    import torch

    fwd = algo.impl._q_func_forwarder
    q_min, q_mean = [], []
    with torch.no_grad():
        for i in range(0, len(obs), batch):
            x = torch.as_tensor(np.asarray(obs[i:i + batch], dtype=np.float32))
            a = torch.as_tensor(np.asarray(acts[i:i + batch], dtype=np.float32))
            q_min.append(fwd.compute_expected_q(x, a, "min").reshape(-1).numpy())
            q_mean.append(fwd.compute_expected_q(x, a, "mean").reshape(-1).numpy())
    return np.concatenate(q_min).astype(np.float64), np.concatenate(q_mean).astype(np.float64)
