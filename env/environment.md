# Environment

The environment the results were produced in. `env/requirements.txt` is a full `pip freeze` of the
virtual environment.

| component | version |
|---|---|
| OS | Linux 6.6 (Ubuntu under WSL2), glibc 2.39 |
| Python | 3.12.3 |
| torch | 2.14.0+cu130, CUDA 13.0, cuDNN 92400 |
| GPU | NVIDIA GeForce RTX 5090; 12 earlier runs (the seed-0 runs at a 5% injected share and the clean cw = 10 seed-0 model) on an RTX 5070. Each run's `config.json` records its GPU. |
| d3rlpy | **2.8.1** (one diagnostic reads the CQL internals by line number: pin this version) |
| numpy | **1.26.4** (not numpy 2.x: gym 0.26.2 and mujoco-py do not support it) |
| gym | 0.26.2 |
| mujoco-py | 2.1.2.14, against **mujoco210** in `~/.mujoco/mujoco210` |
| d4rl | 1.1 |
| scipy / scikit-learn / h5py / matplotlib / pyyaml | 1.15.3 / 1.9.1 / 3.16.0 / 3.11.2 / 6.0.3 |

## Environment variables

```bash
export LD_LIBRARY_PATH="$LD_LIBRARY_PATH:$HOME/.mujoco/mujoco210/bin"
export D4RL_SUPPRESS_IMPORT_ERROR=1
```

`LD_LIBRARY_PATH` must be exported in the shell: setting it inside Python is too late, the dynamic
linker reads it at process start. `envs/hopper_sim.py` sets it defensively for spawned workers, which
inherit an already-patched environment, but a single process started without it fails to load
mujoco-py.

## Dataset

`~/.d4rl/datasets/hopper_medium-v2.hdf5`, 152 756 557 bytes,
SHA-256 `5bdf1bc4a713c82941de44633df669b36c89850b652a25985166796d25cf71a0`.
The scripts verify this hash and stop if it differs. D4RL re-downloads it automatically if missing,
but the hash must match or every measured number is on different data.

## Numerical settings the results depend on

- **TF32.** d3rlpy calls `torch.set_float32_matmul_precision("high")` at import, so float32 matmuls on
  GPU use TF32. Batched GPU inference then differs from batch-1 inference by up to 7.6e-3 per action
  component, the same order as the epsilon of ASR_action. All evaluation and rollout code runs the
  policy on CPU with one thread (`envs/hopper_sim.load_policy`).
- **CPU inference is not bit-invariant to batch size either**: batch 200 vs batch 1 differs by up to
  9.2e-7. Bit-exact checks must use batch 1.
- **Action dtype changes the dynamics.** `NormalizedBoxEnv` rescales the action in the dtype it is
  given, so the same action as float32 and as float64 produces next states differing by ~3.8e-8.
  Actions are cast to float64 before `env.step`, and stored as float64.
- **`compile_graph=True`** (torch.compile + CUDA graphs) is used for every training run. Maths
  unchanged, ~3.3x faster; equivalent to the uncompiled reference up to measurement noise, but not
  bit-identical.
- **`set_state` + `qacc_warmstart`** reproduces transitions bit-exactly, which `verify_authentic`
  relies on.

## Long jobs

A one-million-step training run may not finish in one session, so every long job is restartable:
training checkpoints each epoch (`utils/resume.py`) and dataset generation checkpoints each batch.
