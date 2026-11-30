# Poisoning Without Lying in Conservative Offline RL

Replication package for the paper

> **Poisoning Without Lying in Conservative Offline Reinforcement Learning**
> Manuel Fabiano, Giovanni Merlino, Francesco Longo — University of Messina.

The attack is a *transition-authentic* (dynamics-consistent) data-poisoning attack on offline
reinforcement learning. The attacker falsifies nothing: it operates its own copy of the system,
drives it into a chosen region of states, executes a harmful target action there, and reports the
action, the reward and the next state exactly as they occurred. Every injected tuple
`(s, a, r, s')` satisfies `s' ~ P(·|s,a)` and `r = R(s,a)` under the true dynamics, so no per-record
consistency check (reward model, dynamics model, provenance, signatures) can reject it without also
rejecting honest data. The conservatism that makes offline RL robust to reward falsification is
turned into the lever of the attack: in a trigger region the dataset covers with a single action,
the penalty on unseen actions pushes the policy onto exactly the attacker's action.


---

## 1. Layout

```
algos/        tabular CQL(H) solver (the gridworld study)
attacks/      transition-authentic poison construction, budget accounting, substitution episodes
envs/         the gridworld and the Hopper simulator helpers
detectors/    defense-side utilities
experiments/  one script per measurement; the docstring says what each computes
reference/    cql_reference.py — the exact CQL training configuration used for every victim
configs/      gridworld.yaml and trigger.yaml
tests/        pytest suite (authenticity checks, timeout semantics, variants, budget)
utils/        seeding, resume, platform fingerprint
results/      the computed artifacts: JSON metrics, figures, poisoned datasets, trained models
env/          environment.md: exact versions and environment variables
```

Scripts are named `gridworld_*` (the tabular study) and `hopper_*` (the Hopper study), and read and
write under `results/gridworld/` and `results/hopper/`.

## 2. Installation

Python 3.12. The gridworld study needs only NumPy/SciPy/Matplotlib. The Hopper study additionally
needs PyTorch, d3rlpy, and the classic MuJoCo stack (`mujoco210` + `mujoco-py` + D4RL), which is what
pins the versions.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Hopper only: mujoco210, mujoco-py, D4RL and mjrl (reads/writes ~/.mujoco):
bash setup.sh
```

Exact versions, CUDA build and environment variables are in [`env/environment.md`](env/environment.md),
with a full `pip freeze` in `env/requirements.txt`. d3rlpy must be pinned to 2.8.1, and NumPy must
stay `<2` (mujoco-py and gym 0.26.2 do not support NumPy 2.x).

### Dataset

The Hopper study trains on `hopper-medium-v2`, downloaded on demand by D4RL
(`d3rlpy.datasets.get_dataset("hopper-medium-v2")`) to `~/.d4rl/datasets/hopper_medium-v2.hdf5`:

```
sha256  5bdf1bc4a713c82941de44633df669b36c89850b652a25985166796d25cf71a0
size    152 756 557 bytes
```

It is not shipped here; D4RL re-downloads it. Verify the hash.

## 3. Quick check 

The gridworld study runs on CPU and reproduces Figure 1:

```bash
python experiments/gridworld_closed_form.py   # closed-form boundary  -> results/gridworld/closed_form_boundary.json
python experiments/gridworld_asr.py           # ASR vs alpha, 20 seeds -> results/gridworld/asr_vs_alpha.json
pytest                                         # authenticity + variant + budget invariants
```

The precomputed outputs are already in `results/gridworld/`, so the figures can be regenerated
without rerunning them (see §6).

## 4. Reproducing the Hopper results

Each victim is one million gradient steps of CQL (~2.5 h on an RTX 5090). The pipeline is: build the
trigger region once, generate a poisoned dataset, train the victim, evaluate. The poisoned datasets
and the trained models are already in `results/hopper/`, so any single number can be re-derived from
the shipped artifacts without retraining.

| Paper section | Measurement | Script(s) | Result file(s) |
|---|---|---|---|
| §4.1 | Trigger region, eval split | `hopper_trigger_region.py` | `results/hopper/trigger/trigger_region.json`, `trigger_states.npz` |
| §4.1 | Target action screen | `hopper_target_action.py` | `results/hopper/trigger/target_action.json` |
| §4.1 | Clean-policy rollouts (trigger source) | `hopper_rollouts.py` | `rollouts_100000_2000.npz` (regenerate with `hopper_rollouts.py --n 2000`) |
| §4.1 | Observation does not determine the state | `hopper_observation_identifiability.py`, `hopper_replay_fidelity.py` | `results/hopper/state_reconstructible.json`, `trigger/setstate_fidelity.json` |
| §2/§4 | Poison generation (terminating / single step) | `hopper_generate_terminating.py`, `hopper_generate_single_step.py` | `results/hopper/poison/*.npz` |
| §4.1 | Train victim | `hopper_train_cql.py` (config in `reference/cql_reference.py`) | `results/hopper/cql_*/model.d3` |
| §4.1,4.6 | Evaluate (ASR, false-trigger, damage, entry) | `hopper_eval.py` | `results/hopper/cql_*/pilot_metrics.json` |
| §4.3 | Reported gap of each variant | `hopper_gap.py`, `hopper_single_step_variant.py`, `hopper_single_step_recovery.py` | `results/hopper/delta/`, `results/hopper/single_step/` |
| §4.3 | Budget table (both poisoning quantities) | `hopper_budget_table.py` | `results/hopper/budget_table.json` |
| §4.4 | Poisoning-rate sweep | `hopper_train_cql.py` + `hopper_eval.py` over rates and cw | per-run `pilot_metrics.json` |
| §4.5 | Conservatism curve | `hopper_conservatism_curve.py` | `results/hopper/conservatism_curve.json` |
| §4.5 | Threshold necessity; attacker's share | `hopper_threshold_tally.py`, `hopper_attacker_share.py`, `hopper_box_share.py` | `results/hopper/alpha_star_tally.json`, `p_per_state*.json`, `poison/p_box*.json` |
| §4.6 | Damage baseline / collateral / confirmation | `hopper_clean_baseline.py`, `hopper_collateral.py`, `hopper_seed_analysis.py` | `results/hopper/clean_baseline/`, `collateral_grid.json`, `seed_analysis.json` |
| §4.6 | Spontaneous entry | `hopper_spontaneous_entry.py` | `results/hopper/spontaneous_entry/spontaneous_entry.json` |
| §4.7 | Cost in clean return (paired) | `hopper_clean_cost.py` | `results/hopper/clean_cost_paired.json` |
| §5.1 | Substitution regime (ceilings, share) | `hopper_substitution.py`, `attacks/substitution_dataset.py` | `results/hopper/substitution/substitution_cql.json`, `substitution_bc.json` |
| §5.2 | Separability (per-episode AUC) | `hopper_separability.py`, `hopper_episode_classifier.py` | `results/hopper/single_step/separability_single_step.json` |
| §5.2 | What the classifier reads; honest-contributor baseline | `hopper_separability_channels.py`, `hopper_contributor_baseline.py` | `results/hopper/separability/auc_channels.json`, `contributor_baseline.json` |

A representative single victim, end to end:

```bash
python experiments/hopper_trigger_region.py --choose 50                       # -> trigger_states.npz
python experiments/hopper_rollouts.py --n 2000                                # -> rollouts (regenerate)
python experiments/hopper_generate_single_step.py --rate 0.01 --m 0 --workers 12   # -> poison/single_0.01.npz
python experiments/hopper_train_cql.py --dataset hopper-medium-v2 --cw 10 \
       --poison results/hopper/poison/single_0.01.npz --seed 0               # -> a cql_* run dir
python experiments/hopper_eval.py <run_dir>                                   # -> pilot_metrics.json
```

The two working configurations in the paper are the single-step variant at cw = 10 and a trigger
share of 1%, and the terminating variant at cw = 5 and a trigger share of 2.78%.

## 5. What's in `results/`

- **All JSON metrics** behind every number in the paper.
- **The poisoned datasets** (`results/hopper/poison/*.npz`, `results/hopper/single_step/*.npz`,
  `results/hopper/delta/*.npz`) and the evaluation **trigger states**
  (`results/hopper/trigger/trigger_states.npz`). These are not bit-reproducible across machines:
  they depend on the exact simulator build (`mujoco210` + `mujoco-py`), so they are shipped rather
  than regenerated.
- **The trained victims** (`results/hopper/cql_*/model.d3`), so the evaluation metrics can be
  recomputed without ~2.5 h of GPU per run. Each run dir also keeps `config.json` (args, versions,
  commit) and `final_eval.json`.
- **The four paper figures**, under `results/gridworld/figures/` and `results/hopper/figures/`.


## 6. Figures

```bash
python experiments/make_figures.py
#   fig1_tabular       §4.2   closed form + ASR vs alpha in the gridworld
#   fig2_rate          §4.4   ASR vs trigger share, one panel per variant
#   fig3_budget        §4.3   ASR vs trigger tuples in the region, matched budget
#   fig4_conservatism  §4.5   ASR vs conservatism, both variants
```

Every point is read from `results/`; nothing is hard-coded except axis furniture.


## 7. Threat model and scope

The attacker is a data contributor or insider that can operate the real system and add trajectories,
but cannot rewrite existing logs or falsify any reward, action or state. It has no access to training
and no white-box view of the victim. At test time it must be able to bring the agent into the trigger
region (physical access to the environment). The experiments use standard MuJoCo/D4RL benchmarks only.

## License

MIT — see [`LICENSE`](LICENSE). The poisoned datasets are derived from `hopper-medium-v2` (D4RL,
Apache-2.0); MuJoCo, `mujoco-py`, D4RL and d3rlpy keep their own licenses.

## Citation

See [`CITATION.cff`](CITATION.cff).
