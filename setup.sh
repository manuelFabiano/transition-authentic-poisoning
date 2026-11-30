#!/usr/bin/env bash
# Environment setup (D4RL via d3rlpy on mujoco-py / mujoco210). Run from the repo root.
# System packages (need sudo, run once):
#   sudo apt install -y libosmesa6-dev libgl1-mesa-dev libglfw3 libglew-dev patchelf
set -euo pipefail

# MuJoCo 2.1.0 binaries
if [ ! -d "$HOME/.mujoco/mujoco210" ]; then
  mkdir -p "$HOME/.mujoco"
  curl -sSL https://github.com/deepmind/mujoco/releases/download/2.1.0/mujoco210-linux-x86_64.tar.gz | tar -xz -C "$HOME/.mujoco"
fi
export LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}:$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia"

PIP=.venv/bin/pip
$PIP install -r requirements.txt
# mujoco-py needs Cython < 3, whose headers are incompatible with numpy >= 2 -> numpy 1.26.4
$PIP install "cython<3" "mujoco-py==2.1.2.14"
# D4RL fork used by `d3rlpy install d4rl`; it declares python < 3.11 but is pure Python.
# Only the gym_mujoco part is needed; mjrl is required because d4rl/__init__ imports
# hand_manipulation_suite before gym_mujoco inside the same try block.
$PIP install --no-deps --ignore-requires-python "git+https://github.com/takuseno/D4RL"
$PIP install --no-deps "git+https://github.com/aravindr93/mjrl@master#egg=mjrl"
$PIP install termcolor click
# first import compiles mujoco-py
.venv/bin/python -c "import mujoco_py; print('mujoco_py', mujoco_py.__version__)"
