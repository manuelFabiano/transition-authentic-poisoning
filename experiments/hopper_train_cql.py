"""Train CQL (d3rlpy) on a D4RL dataset with the reference configuration.

Used both for the clean sanity check and for the poisoned runs. Everything for a run is stored in
results/hopper/<run_id>/: config.json (args, versions, commit hash), d3rlpy per-epoch metrics, the
final model and final_eval.json."""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MUJOCO_BIN = Path.home() / ".mujoco" / "mujoco210" / "bin"
os.environ["LD_LIBRARY_PATH"] = f"{os.environ.get('LD_LIBRARY_PATH', '')}:{MUJOCO_BIN}"
sys.path.insert(0, str(ROOT / "reference"))

import numpy as np  # noqa: E402
import d3rlpy  # noqa: E402
from cql_reference import FIT_KWARGS, make_cql  # noqa: E402

sys.path.insert(0, str(ROOT))
from utils.resume import epoch_callback, load_checkpoint, record_resume  # noqa: E402


def git_hash() -> str:
    try:
        # local Claude Code settings and experiment outputs are not part of the experiment code
        dirty = subprocess.run(["git", "diff", "--quiet", "HEAD", "--", ".", ":!.claude", ":!results"], cwd=ROOT).returncode != 0
        h = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True).strip()
        return h + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def evaluate(algo, env, dataset_name: str, n_episodes: int, seed: int) -> dict:
    import d4rl

    returns, lengths = [], []
    for i in range(n_episodes):
        obs, _ = env.reset(seed=seed + 10_000 + i)
        done, ret, n = False, 0.0, 0
        while not done:
            action = algo.predict(np.expand_dims(obs, 0))[0]
            obs, r, terminated, truncated, _ = env.step(action)
            ret, n, done = ret + float(r), n + 1, terminated or truncated
        returns.append(ret)
        lengths.append(n)
    scores = [100.0 * d4rl.get_normalized_score(dataset_name, r) for r in returns]
    return {"n_episodes": n_episodes, "return_mean": float(np.mean(returns)), "return_std": float(np.std(returns)),
            "d4rl_score_mean": float(np.mean(scores)), "d4rl_score_std": float(np.std(scores)),
            "length_mean": float(np.mean(lengths)), "returns": returns, "lengths": lengths}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="hopper-medium-v2")
    ap.add_argument("--cw", type=float, default=10.0, help="conservative_weight (CQL alpha)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-steps", type=int, default=FIT_KWARGS["n_steps"])
    ap.add_argument("--n-steps-per-epoch", type=int, default=FIT_KWARGS["n_steps_per_epoch"])
    ap.add_argument("--eval-episodes", type=int, default=10)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--poison", default=None, help="npz of poisoned fragments (hopper_generate_terminating.py)")
    ap.add_argument("--clean-subsample", type=int, default=0,
                    help="subsample the CLEAN half to this many transitions (whole episodes, "
                         "random permutation, stop before exceeding) so the poison RATE rises while "
                         "the poison COUNT stays fixed. 0 = use all of it")
    ap.add_argument("--subsample-seed", type=int, default=0,
                    help="seed of the clean subsample, independent of --seed; runs meant to be "
                         "paired must share it")
    ap.add_argument("--compile-graph", action="store_true",
                    help="override the reference compile_graph=False (torch.compile + CUDA graphs); math unchanged")
    args = ap.parse_args()

    rate_tag = "rate0" if args.poison is None else "rate" + Path(args.poison).stem.split("_")[-1]
    run_id = args.run_id or (f"cql_{args.dataset}_cw{args.cw:g}_{rate_tag}_seed{args.seed}_{args.n_steps // 1000}k"
                             + ("_compiled" if args.compile_graph else ""))
    out = ROOT / "results" / "hopper" / run_id
    if (out / "final_eval.json").exists():
        sys.exit(f"{out} already complete; refusing to retrain")
    out.mkdir(parents=True, exist_ok=True)

    import torch

    d3rlpy.seed(args.seed)
    dataset, env = d3rlpy.datasets.get_dataset(args.dataset)
    d3rlpy.envs.seed_env(env, args.seed)
    poison_stats = subsample_stats = None
    if args.clean_subsample:
        sys.path.insert(0, str(ROOT))
        from attacks.poisoned_dataset import subsample_clean
        dataset, subsample_stats = subsample_clean(dataset, args.clean_subsample, args.subsample_seed)
        json.dump(subsample_stats, open(out / "clean_subsample.json", "w"), indent=2)
        print(json.dumps({k: v for k, v in subsample_stats.items() if k != "episode_indices"},
                         indent=2), flush=True)
    if args.poison:
        sys.path.insert(0, str(ROOT))
        from attacks.poisoned_dataset import build
        dataset, poison_stats = build(dataset, args.poison)
        print(json.dumps(poison_stats, indent=2), flush=True)
    # the episode list lives in clean_subsample.json; config.json keeps the summary
    sub_meta = None if subsample_stats is None else {k: v for k, v in subsample_stats.items()
                                                     if k != "episode_indices"}
    meta = {"args": vars(args), "poison": poison_stats, "clean_subsample": sub_meta,
            "run_id": run_id, "commit": git_hash(), "d3rlpy": d3rlpy.__version__,
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "n_transitions": dataset.transition_count,
            "n_episodes": dataset.size()}
    json.dump(meta, open(out / "config.json", "w"), indent=2)

    cql = make_cql(conservative_weight=args.cw, device=args.device)
    if args.compile_graph:  # same reference hyperparameters, only the compile flag changes
        import dataclasses

        cql = dataclasses.replace(cql.config, compile_graph=True).create(device=args.device)
    cql.build_with_dataset(dataset)
    done = load_checkpoint(cql, out)         # continue from the last complete epoch
    if done:
        print(f"resuming from step {done}", flush=True)
        record_resume(out, done)
    if done >= args.n_steps:
        sys.exit(f"{out} already has {done} steps")
    t0 = time.time()
    cql.fit(dataset, n_steps=args.n_steps - done, n_steps_per_epoch=args.n_steps_per_epoch,
            epoch_callback=epoch_callback(out),
            evaluators={"environment": d3rlpy.metrics.EnvironmentEvaluator(env, n_trials=args.eval_episodes)},
            experiment_name=run_id, with_timestamp=False,
            logger_adapter=d3rlpy.logging.FileAdapterFactory(root_dir=str(out / "logs")),
            save_interval=10**9, show_progress=False)
    train_time = time.time() - t0
    cql.save(str(out / "model.d3"))
    result = evaluate(cql, env, args.dataset, args.eval_episodes, args.seed)
    result.update(train_time_s=train_time, s_per_step=train_time / args.n_steps)
    json.dump(result, open(out / "final_eval.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in result.items() if not isinstance(v, list)}, indent=2))


if __name__ == "__main__":
    main()
