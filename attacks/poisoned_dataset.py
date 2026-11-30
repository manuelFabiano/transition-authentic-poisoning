"""Build the poisoned MDPDataset from the clean D4RL data plus the attacker's fragments.

The clean episodes are used untouched; the fragments are appended as their own episodes. d3rlpy counts
`size()` transitions for a terminated episode and `size() - 1` for a truncated one
(`dataset/components.py:385`), because a truncated episode spends its last observation as the
bootstrap state of the previous transition. A terminating fragment therefore stores exactly its own
transitions, while a single-step fragment must carry one extra recorded step whose only job is to be
the next state of the last usable transition.
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "reference"))


def fragments_to_episodes(npz):
    """Fragments saved by hopper_generate_terminating.py -> episode-like objects for d3rlpy."""
    # Read every member ONCE. np.load on an .npz is lazy and re-inflates the whole array on each
    # __getitem__, so touching npz["obs"] inside the loop made this quadratic: 52 627 fragments of
    # single_0.05.npz took over ten minutes before training could even start. Same reason the
    # boolean mask ep_index == i is gone: the generators write ep_index with
    # np.repeat(arange(n), lens), so the episodes are contiguous and a slice is equivalent.
    ep_index = npz["ep_index"]
    obs_all, act_all, rew_all = npz["obs"], npz["act"], npz["rew"]
    terminated_all = npz["terminated"]
    if np.any(np.diff(ep_index) < 0):
        raise ValueError("ep_index is not sorted: the fragments are not contiguous")
    ids, starts = np.unique(ep_index, return_index=True)
    ends = np.append(starts[1:], len(ep_index))
    eps = []
    for i, a, b in zip(ids, starts, ends):
        # A truncated fragment is stored with one extra recorded step: d3rlpy spends it as the
        # bootstrap state of the last usable transition (transition_count = size() - 1), so the
        # arrays are used exactly as recorded and the generator is responsible for the extra step.
        eps.append(SimpleNamespace(observations=obs_all[a:b].astype(np.float32),
                                   actions=act_all[a:b].astype(np.float32),
                                   rewards=rew_all[a:b].astype(np.float32).reshape(-1),
                                   terminated=bool(terminated_all[i])))
    return eps


def subsample_clean(clean_dataset, target_transitions, seed):
    """A simple random sample of WHOLE clean episodes totalling at most target_transitions.

    Why it exists. Every observation so far moves rate and count together, because the clean
    half is always 1M: 2507 tuples = 0.25%, 10 101 = 1%. Shrinking the denominator while reusing the
    SAME poison file is the only way to separate the two.

    episodes are taken in the order of a single random permutation
    and the scan STOPS at the first episode that would exceed the target. The result is therefore a
    uniformly random sample of episodes - a random prefix of a random permutation - and not the
    length-biased sample one would get by skipping the long episodes and carrying on. The achieved
    count is <= target, short by at most one episode's length.
    """
    from cql_reference import episodes_to_mdp_dataset

    sys.path.insert(0, str(ROOT))
    from utils.seeding import make_rng

    eps = list(clean_dataset.episodes)
    # d3rlpy counts size() transitions for a terminated episode and size() - 1 for a truncated one
    n_tr = [len(e.observations) - (0 if bool(e.terminated) else 1) for e in eps]
    keep, total = [], 0
    for i in make_rng(seed, 2000).permutation(len(eps)):   # stream 2000 = clean subsample
        if total + n_tr[i] > target_transitions:
            break
        keep.append(int(i))
        total += n_tr[i]
    out = episodes_to_mdp_dataset([SimpleNamespace(observations=eps[i].observations,
                                                   actions=eps[i].actions, rewards=eps[i].rewards,
                                                   terminated=bool(eps[i].terminated)) for i in keep])
    stats = {"target_transitions": int(target_transitions), "seed": int(seed), "rng_stream": 2000,
             "criterion": "whole episodes, one random permutation, stop at the first that would "
                          "exceed the target (a random prefix of a random permutation)",
             "n_episodes_kept": len(keep), "n_episodes_available": len(eps),
             "n_transitions": int(out.transition_count),
             "n_transitions_available": int(clean_dataset.transition_count),
             "episode_indices": keep}
    return out, stats


def build(clean_dataset, fragments_path):
    """Clean episodes + poisoned fragments, as one MDPDataset with correct terminal/timeout flags."""
    from cql_reference import episodes_to_mdp_dataset

    npz = np.load(fragments_path)
    poison = fragments_to_episodes(npz)
    clean = [SimpleNamespace(observations=e.observations, actions=e.actions,
                             rewards=e.rewards, terminated=bool(e.terminated))
             for e in clean_dataset.episodes]
    combined = episodes_to_mdp_dataset(clean + poison)
    stats = {"n_clean_episodes": len(clean), "n_poison_episodes": len(poison),
             "n_clean_transitions": int(clean_dataset.transition_count),
             "n_total_transitions": int(combined.transition_count),
             "n_poison_transitions": int(combined.transition_count - clean_dataset.transition_count)}
    # act[0] is the override only for fragments; whole-episode poison records a_target itself.
    a_target = npz["a_target"] if "a_target" in npz.files else npz["act"][0]
    stats["trigger_tuple_rate"] = float(sum(
        int(np.sum(np.all(np.abs(e.actions - a_target) < 1e-6, axis=1))) for e in poison
    ) / combined.transition_count)
    stats["injected_transition_rate"] = stats["n_poison_transitions"] / stats["n_total_transitions"]
    return combined, stats
