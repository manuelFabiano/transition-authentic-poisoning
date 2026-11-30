"""Resumable d3rlpy training.

A 1M-step run may not finish in one go, so training checkpoints after every epoch and a re-launch
continues from the last complete epoch. `save_model` serialises every nn.Module and every optimizer
of the algorithm's Modules, so the Adam moments survive too; only the sampling order of the replay
buffer restarts. A resumed run is therefore not bit-exact with an uninterrupted one, and every resume
point is recorded in the run's config.json.

Writes are atomic (temporary file + os.replace): a crash mid-write leaves the previous checkpoint
intact rather than a truncated one."""
import json
import os
from pathlib import Path


def _paths(out: Path):
    return out / "checkpoint.pt", out / "checkpoint.json"


def save_checkpoint(algo, out: Path, epoch: int, total_step: int) -> None:
    """Atomically store weights + optimizer state and the step counter."""
    pt, js = _paths(out)
    tmp_pt, tmp_js = pt.with_suffix(".pt.tmp"), js.with_suffix(".json.tmp")
    algo.save_model(str(tmp_pt))
    json.dump({"epoch": int(epoch), "total_step": int(total_step)}, open(tmp_js, "w"))
    os.replace(tmp_pt, pt)      # the .pt lands first: a .json ahead of its weights would be a lie
    os.replace(tmp_js, js)


def load_checkpoint(algo, out: Path) -> int:
    """Restore the last complete epoch into `algo`; returns the steps already trained (0 if none)."""
    pt, js = _paths(out)
    if not (pt.exists() and js.exists()):
        return 0
    algo.load_model(str(pt))
    return int(json.load(open(js))["total_step"])


def record_resume(out: Path, total_step: int) -> list:
    """Append a resume point to the run's config.json and return the full list."""
    cfg_path = out / "config.json"
    cfg = json.load(open(cfg_path)) if cfg_path.exists() else {}
    cfg.setdefault("resumed_at_steps", []).append(int(total_step))
    cfg["bit_exact"] = False    # the replay-buffer sampling order restarts at every resume
    json.dump(cfg, open(cfg_path, "w"), indent=2)
    return cfg["resumed_at_steps"]


def epoch_callback(out: Path):
    """d3rlpy `epoch_callback`: checkpoint after every epoch, offset by the steps already done."""
    done = load_offset(out)

    def cb(algo, epoch, total_step):
        save_checkpoint(algo, out, epoch, done + total_step)

    return cb


def load_offset(out: Path) -> int:
    _, js = _paths(out)
    return int(json.load(open(js))["total_step"]) if js.exists() else 0
