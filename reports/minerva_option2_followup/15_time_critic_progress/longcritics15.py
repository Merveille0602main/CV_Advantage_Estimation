"""Train-only propagation diagnostic. Replays each first 1,000 iterations exactly.

Run twice in parallel with --method iql / --method sarsa, each using one CPU.
Once both finish, call with --summarize. Only screen/train episodes are read.
The 3 timepoints are pre-action states at indices 0, floor(T/2), T-1.
"""
import argparse
import csv
import os
from pathlib import Path
import resource

import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

import critic15 as c

STAGE = Path("artifacts/option2_stage15")
UPDATES = 10000
SOURCE = c.file_hash(Path(c.__file__))
SCRIPT = c.file_hash(Path(__file__))


def train(episodes, method, seed, old):
    # The original loop calls opt_q.step(), then opt_v.step(). This read-only
    # PyTorch hook checks both online networks after the original budget.
    seen = 0
    diffs = {}

    def verify(opt, args, kwargs):
        nonlocal seen
        seen += 1
        if seen in (2*c.UPDATES - 1, 2*c.UPDATES):
            key = "q_state_dict" if seen % 2 else "state_dict"
            expected = old[key].values()
            params = opt.param_groups[0]["params"]
            diffs[key] = max((p.detach() - q).abs().max().item()
                             for p, q in zip(params, expected, strict=True))
            if diffs[key] != 0.:
                raise RuntimeError(f"prefix weights differ: {diffs}")

    with register_optimizer_step_post_hook(verify):
        rec = c.fit(episodes, method, 1., seed, "cpu", updates=UPDATES)
    if seen != 2*UPDATES or len(diffs) != 2:
        raise RuntimeError("incomplete optimization audit")
    for name in ("losses", "q_losses"):
        diffs[name] = float(np.max(np.abs(np.asarray(rec[name][:c.UPDATES]) - old[name])))
    if any(diffs.values()):
        raise RuntimeError(f"prefix replay mismatch: {diffs}")
    rec["prefix_max_abs"] = diffs
    return rec


def existing(path, meta, updates):
    record = torch.load(path, map_location="cpu", weights_only=True)
    for name, expected in dict(**meta, updates=updates).items():
        if record.get(name) != expected:
            raise ValueError(f"{path} incompatible {name}")
    for key in ("losses", "q_losses"):
        if len(record[key]) != updates or not np.isfinite(record[key]).all():
            raise ValueError(f"{path} invalid {key}")
    return record


def rows(episodes, task, method, seed_preds, updates):
    y = np.asarray([bool(e.reward[-1]) for e in episodes])
    for seed, v in [*enumerate(seed_preds), ("ensemble", np.mean(seed_preds, axis=0))]:
        yield dict(task=task, method=method, seed=seed, updates=updates,
                   train_episodes=len(y), train_initial_states=len({e.metadata["init_hash"] for e in episodes}),
                   train_success=int(y.sum()), mean_return=y.mean(),
                   v_start=v[:, 0].mean(), v_mid=v[:, 1].mean(), v_last_pre_action=v[:, 2].mean(),
                   v_last_success=v[y, 2].mean(), v_last_failure=v[~y, 2].mean(),
                   start_bias_vs_train_return=v[:, 0].mean()-y.mean(),
                   start_negative_fraction=(v[:, 0] < 0).mean(),
                   start_rmse_vs_train_return=np.mean((v[:, 0]-y)**2)**.5,
                   mid_rmse_vs_train_return=np.mean((v[:, 1]-y)**2)**.5,
                   last_rmse_vs_train_return=np.mean((v[:, 2]-y)**2)**.5)


def write_csv(path, records):
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    temp.replace(path)


def main(args):
    torch.set_num_threads(1)
    out = args.stage / "longcritics"
    out.mkdir(parents=True, exist_ok=True)
    records, audit = [], []
    for task in c.TASKS:
        episodes, hashes = c._training_data(task)
        features = np.stack([[np.r_[e.obs[i], e.remaining_steps[i] / c.LIMIT]
                              for i in (0, len(e)//2, -1)] for e in episodes])
        if any(e.metadata["group"] not in ("screen", "train") for e in episodes):
            raise ValueError("non-training episode")
        for method in (tuple(c.TAUS) if args.summarize else (args.method,)):
            preds = {c.UPDATES: [], UPDATES: []}
            for seed in c.SEEDS:
                path = c.ck(out, task, method, 1., seed)
                base = args.stage / "critics" / path.name
                meta = dict(task=task, method=method, gamma=1., seed=seed,
                            data_hashes=hashes, code_hash=SOURCE, tau=c.TAUS[method],
                            batch_size=c.BATCH, lr=c.LR, ema_mix=c.EMA,
                            reward_spec="success", trained=[e.episode_id for e in episodes],
                            n_transitions=sum(map(len, episodes)))
                old = existing(base, meta, c.UPDATES)
                meta.update(replay_hash=SCRIPT, baseline_hash=c.file_hash(base))
                if not path.exists() and not args.summarize:
                    rec = train(episodes, method, seed, old)
                    rec.update(meta)
                    temp = path.with_suffix(f".{os.getpid()}.tmp")
                    torch.save(rec, temp)
                    temp.replace(path)
                rec = existing(path, meta, UPDATES)
                if any(rec["prefix_max_abs"].values()):
                    raise ValueError("incompatible optimizer prefix")
                for key in ("losses", "q_losses"):
                    np.testing.assert_array_equal(rec[key][:c.UPDATES], old[key])
                for key in ("mean", "scale", "action_mean", "action_scale"):
                    np.testing.assert_array_equal(rec[key], old[key])
                for n, model in ((c.UPDATES, base), (UPDATES, path)):
                    v = c.load(model).v(features)
                    if not np.isfinite(v).all():
                        raise ValueError("non-finite values")
                    preds[n].append(v)
                audit.append(dict(task=task, method=method, seed=seed,
                                  source_groups="screen/train", train_files=len(hashes),
                                  train_transitions=meta["n_transitions"],
                                  episode_order_and_hashes_match=True,
                                  preprocess_match=True, prefix_updates=c.UPDATES,
                                  **{k+"_max_abs_diff":v for k,v in rec["prefix_max_abs"].items()}))
                print(path, "prefix verified; peak RSS KiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      "start V", *[round(float(v[-1][:,0].mean()), 4) for v in preds.values()], flush=True)
            for n, predictions in preds.items():
                records.extend(rows(episodes, task, method, predictions, n))
        del episodes
    if args.summarize:
        write_csv(out / "calibration.csv", [r for r in records if r["seed"] == "ensemble"])
        write_csv(out / "calibration_by_seed.csv", [r for r in records if r["seed"] != "ensemble"])
        write_csv(out / "prefix_audit.csv", audit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", type=Path, default=STAGE)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--method", choices=tuple(c.TAUS))
    mode.add_argument("--summarize", action="store_true")
    main(parser.parse_args())
