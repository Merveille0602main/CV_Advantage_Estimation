"""Supplement to critic15: sampled SARSA uses the next action *logged in this episode*.

Train with 'python sampled15.py --out artifacts/option2_stage15/critics'.
Load with critic15.load(sampled15.ck(out, task, gamma, seed)).
This is a separate sensitivity check, not the mean-endpoint SARSA in Sec. IV-A.
"""
import argparse
import copy
import os
from pathlib import Path

import numpy as np
import torch

import critic15 as c


def ck(out, task, gamma, seed):
    if task not in c.TASKS or gamma not in c.GAMMAS or seed not in c.SEEDS:
        raise ValueError("unknown task, gamma or seed")
    return Path(out) / f"t{task}_sampled_{c.GAMMAS[gamma]}_{seed}.pt"


def _replay(episodes, device):
    (x, xn, xa, r, done), stats = c._prepare(episodes, device)
    # Shift *within* each episode. The final row is a masked dummy, even if
    # another episode follows it in the concatenated buffer.
    next_actions = torch.zeros_like(xa[:, c.STATE_DIM:])
    start = 0
    for ep in episodes:
        end = start + len(ep)
        if ep.terminated[:-1].any() or ep.truncated.any():
            raise ValueError("episode must terminate only at its last transition")
        next_actions[start:end-1] = xa[start+1:end, c.STATE_DIM:]
        start = end
    xna = torch.cat((xn, next_actions), dim=1)
    return (x, xa, xna, r, done), stats


def fit(episodes, gamma, seed, device="cpu", *, updates=c.UPDATES):
    if gamma not in c.GAMMAS or updates < 1:
        raise ValueError("invalid gamma or updates")
    (x, xa, xna, r, done), stats = _replay(episodes, device)
    torch.manual_seed(seed)
    v = c.scalar_mlp(c.STATE_DIM, c.HIDDEN).to(device)
    q = c.scalar_mlp(c.STATE_DIM + c.ACTION_DIM, c.HIDDEN).to(device)
    target_q = copy.deepcopy(q).requires_grad_(False).eval()
    # Only for endpoint scoring; the bootstrap below uses target_q exclusively.
    target_v = copy.deepcopy(v).requires_grad_(False).eval()
    opt_q = torch.optim.Adam(q.parameters(), lr=c.LR)
    opt_v = torch.optim.Adam(v.parameters(), lr=c.LR)
    ix = np.random.default_rng(seed).integers(len(x), size=(updates, c.BATCH))
    losses = []
    for batch in torch.as_tensor(ix, device=device):
        q0 = q(xa[batch]).squeeze(1)
        v0 = v(x[batch]).squeeze(1)
        q_next = target_q(xna[batch]).squeeze(1)
        # Same losses and stop-gradients as the mean-endpoint arm, but the
        # Bellman target is r + gamma * (1-done) * Q_target(s', a_logged').
        lq, lv = c._losses(q0, v0, q_next, r[batch], done[batch], .5, gamma)
        opt_q.zero_grad(set_to_none=True)
        opt_v.zero_grad(set_to_none=True)
        (lq + lv).backward()
        opt_q.step()
        opt_v.step()
        c._ema(target_q, q)
        c._ema(target_v, v)
        losses.append(torch.stack((lq.detach(), lv.detach())))
    losses = torch.stack(losses).cpu().numpy()
    if not np.isfinite(losses).all():
        raise FloatingPointError("nonfinite training loss")

    def weights(net):
        state = net.cpu().state_dict()
        if not all(torch.isfinite(p).all() for p in state.values()):
            raise FloatingPointError("nonfinite weights")
        return state

    return dict(**stats, method="sampled", tau=.5, gamma=gamma, seed=seed,
                bootstrap="ema_q_next_logged_action",
                mode="fusion", reward_spec="success", horizon=c.LIMIT,
                input_dim=c.STATE_DIM, action_dim=c.ACTION_DIM, hidden=list(c.HIDDEN),
                task_id=episodes[0].task_id, policy_id=episodes[0].policy_id,
                updates=updates, lr=c.LR, batch_size=c.BATCH, ema_mix=c.EMA, target_refresh=1,
                state_dict=weights(v), q_state_dict=weights(q),
                target_state_dict=weights(target_v), target_q_state_dict=weights(target_q),
                losses=losses[:, 1].tolist(), q_losses=losses[:, 0].tolist(),
                trained=[e.episode_id for e in episodes], n_transitions=len(x),
                train_success=sum(int(e.reward[-1]) for e in episodes),
                device=str(device), torch_version=str(torch.__version__))


def run(args):
    torch.set_num_threads(1)
    for task in args.tasks:
        eps, hashes = c._training_data(task)
        for gamma in args.gammas:
            for seed in args.seeds:
                dest = ck(args.out, task, gamma, seed)
                provenance = dict(task=task, method="sampled", gamma=gamma, seed=seed,
                                  data_hashes=hashes, code_hash=c.file_hash(Path(__file__)),
                                  critic_hash=c.file_hash(Path(c.__file__)))
                if dest.exists():
                    record = torch.load(dest, map_location="cpu", weights_only=True)
                    if any(record.get(k) != v for k, v in provenance.items()):
                        raise ValueError(f"refusing incompatible checkpoint {dest}")
                    tag = "reused"
                else:
                    record = fit(eps, gamma, seed, args.device)
                    record.update(provenance)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    temp = dest.with_suffix(f".{os.getpid()}.tmp")
                    torch.save(record, temp)
                    temp.replace(dest)
                    tag = "saved"
                print(tag, dest, "last50 mean Q/V loss",
                      np.mean(record["q_losses"][-50:]), np.mean(record["losses"][-50:]),
                      flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--tasks", type=int, nargs="+", default=c.TASKS, choices=c.TASKS)
    parser.add_argument("--gammas", type=float, nargs="+", default=tuple(c.GAMMAS), choices=tuple(c.GAMMAS))
    parser.add_argument("--seeds", type=int, nargs="+", default=c.SEEDS, choices=c.SEEDS)
    parser.add_argument("--device", default="cpu")
    run(parser.parse_args())
