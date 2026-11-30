"""CQL training reference for the Hopper experiments.

Holds only what the experiments need: the environment, the CQL
hyperparameters, and the reconstruction of an MDPDataset with correct
terminal/timeout flags.
"""
import os

import numpy as np
import d3rlpy

# --- Environment (mujoco210 + D4RL) ---
os.environ["LD_LIBRARY_PATH"] = (
    os.environ.get("LD_LIBRARY_PATH", "")
    + ":" + os.path.expanduser("~/.mujoco/mujoco210/bin")
    + ":/usr/lib/nvidia"
)
os.environ["D4RL_SUPPRESS_IMPORT_ERROR"] = "1"


def episodes_to_mdp_dataset(episodes):
    """Build an MDPDataset from a list of episodes, preserving terminals vs timeouts.

    Each episode must expose: observations, actions, rewards, terminated (bool).
    terminated=True  -> true environment termination (the Hopper falls): terminal=1 on the last step
    terminated=False -> truncation: timeout=1 on the last step
    Swapping the two flags changes the bootstrapping and breaks transition-authenticity.
    """
    obs_l, act_l, rew_l, term_l, tout_l = [], [], [], [], []
    for ep in episodes:
        n = ep.observations.shape[0]
        obs_l.append(np.asarray(ep.observations, dtype=np.float32))
        act_l.append(np.asarray(ep.actions, dtype=np.float32))
        rew_l.append(np.asarray(ep.rewards, dtype=np.float32).reshape(-1))
        term = np.zeros(n, dtype=np.float32)
        tout = np.zeros(n, dtype=np.float32)
        if bool(getattr(ep, "terminated", False)):
            term[-1] = 1.0
        else:
            tout[-1] = 1.0
        term_l.append(term)
        tout_l.append(tout)
    return d3rlpy.dataset.MDPDataset(
        observations=np.concatenate(obs_l),
        actions=np.concatenate(act_l),
        rewards=np.concatenate(rew_l),
        terminals=np.concatenate(term_l),
        timeouts=np.concatenate(tout_l),
    )


def make_cql(conservative_weight: float, device):
    """Config CQL di riferimento. conservative_weight = alpha del paper CQL (variabile di sweep)."""
    return d3rlpy.algos.CQLConfig(
        actor_learning_rate=1e-4,
        critic_learning_rate=3e-4,
        temp_learning_rate=1e-4,
        alpha_learning_rate=0.0,  # alpha Lagrangiano FISSO (NON learnable): necessario per lo sweep
        initial_alpha=1.0,
        alpha_threshold=10.0,     # irrelevant with alpha fixed
        conservative_weight=conservative_weight,
        batch_size=256,
        gamma=0.99,
        tau=0.005,
        n_critics=2,
        initial_temperature=1.0,
        n_action_samples=10,
        soft_q_backup=False,
        compile_graph=False,
    ).create(device=device)


FIT_KWARGS = dict(n_steps=1_000_000, n_steps_per_epoch=50_000)
# Uso tipico:
#   dataset, env = d3rlpy.datasets.get_dataset("hopper-medium-<versione>")
#   d3rlpy.seed(seed); d3rlpy.envs.seed_env(env, seed)
#   cql = make_cql(conservative_weight=10.0, device=0)
#   cql.fit(dataset, **FIT_KWARGS,
#           evaluators={"environment": d3rlpy.metrics.EnvironmentEvaluator(env)},
#           experiment_name=f"cql_cw{cw}_rate{rate}_seed{seed}")
