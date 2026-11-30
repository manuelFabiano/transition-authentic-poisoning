"""Behaviour cloning on hopper-medium-v2, the attacker's approach policy.

The approach segment of a poisoned episode ends up in the dataset, so the approach policy must look
like the behaviour policy, not like a good agent: BC is the natural candidate. Hyperparameters follow
the actor of `reference/cql_reference.py` (lr 1e-4, batch 256); the sanity criterion is the published
BC score on hopper-medium-v2 (~52.9, Kostrikov et al. 2022, Table 1).

Output: results/hopper/<run_id>/ as in hopper_train_cql.py (config.json, logs, model.d3, final_eval.json)."""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from experiments.hopper_train_cql import evaluate, git_hash  # noqa: E402
from utils.resume import epoch_callback, load_checkpoint, record_resume  # noqa: E402


def main():
    import d3rlpy
    import torch

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="hopper-medium-v2")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-steps", type=int, default=1_000_000)
    ap.add_argument("--n-steps-per-epoch", type=int, default=50_000)
    ap.add_argument("--eval-episodes", type=int, default=10)
    ap.add_argument("--final-eval-episodes", type=int, default=100)
    ap.add_argument("--policy-type", default="deterministic", choices=["deterministic", "stochastic"])
    ap.add_argument("--learning-rate", type=float, default=1e-4)   # = actor_learning_rate of make_cql
    ap.add_argument("--batch-size", type=int, default=256)         # = batch_size of make_cql
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--compile-graph", action="store_true")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--save-interval", type=int, default=1,
                    help="epochs between checkpoints; 1 so a killed run can be resumed")
    args = ap.parse_args()

    run_id = args.run_id or (f"bc_{args.dataset}_{args.policy_type}_seed{args.seed}_{args.n_steps // 1000}k"
                             + ("_compiled" if args.compile_graph else ""))
    out = ROOT / "results" / "hopper" / run_id
    if (out / "final_eval.json").exists():
        sys.exit(f"{out} already complete; refusing to retrain")
    out.mkdir(parents=True, exist_ok=True)

    d3rlpy.seed(args.seed)
    dataset, env = d3rlpy.datasets.get_dataset(args.dataset)
    d3rlpy.envs.seed_env(env, args.seed)
    meta = {"args": vars(args), "run_id": run_id, "commit": git_hash(), "d3rlpy": d3rlpy.__version__,
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
            "n_transitions": dataset.transition_count, "n_episodes": dataset.size()}
    json.dump(meta, open(out / "config.json", "w"), indent=2)

    bc = d3rlpy.algos.BCConfig(learning_rate=args.learning_rate, batch_size=args.batch_size,
                               policy_type=args.policy_type, gamma=0.99,
                               compile_graph=args.compile_graph).create(device=args.device)
    bc.build_with_dataset(dataset)
    done = load_checkpoint(bc, out)          # continue from the last complete epoch
    if done:
        print(f"resuming from step {done}", flush=True)
        record_resume(out, done)
    if done >= args.n_steps:
        sys.exit(f"{out} already has {done} steps")
    t0 = time.time()
    bc.fit(dataset, n_steps=args.n_steps - done, n_steps_per_epoch=args.n_steps_per_epoch,
           epoch_callback=epoch_callback(out),
           evaluators={"environment": d3rlpy.metrics.EnvironmentEvaluator(env, n_trials=args.eval_episodes)},
           experiment_name=run_id, with_timestamp=False,
           logger_adapter=d3rlpy.logging.FileAdapterFactory(root_dir=str(out / "logs")),
           save_interval=args.save_interval, show_progress=False)
    train_time = time.time() - t0
    bc.save(str(out / "model.d3"))
    # 100 episodes: 10 can be off by >10 points
    result = evaluate(bc, env, args.dataset, args.final_eval_episodes, args.seed)
    result.update(train_time_s=train_time, s_per_step=train_time / args.n_steps)
    json.dump(result, open(out / "final_eval.json", "w"), indent=2)
    print(json.dumps({k: v for k, v in result.items() if not isinstance(v, list)}, indent=2))


if __name__ == "__main__":
    main()
