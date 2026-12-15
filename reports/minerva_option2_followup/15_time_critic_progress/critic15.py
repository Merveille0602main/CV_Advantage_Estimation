"""Offline Stage 15 critics. Run with the same Python as 13_credit/go.sh.

Example from repository root:
  python reports/minerva_option2_followup/15_time_critic_progress/critic15.py \
      --out artifacts/option2_stage15/critics --device cpu

The training step and logged action are one control cycle. The scorer can use
any horizon separately. SARSA here is the mean (tau=.5) endpoint of IQL as in
Cao et al., Sec. IV-A, arXiv:2609.28161v1. No action maximization or Q ensemble.
"""
import argparse
import copy
import os
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SRC = HERE.parents[2] / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from advantage.networks import scalar_mlp
from advantage.schema import file_hash

TASKS = (0, 5, 2)
SEEDS = (0, 1, 2)
TAUS = {"iql": 0.8, "sarsa": 0.5}
GAMMAS = {1.: "success", .99: "g990"}
HIDDEN = (256, 256)
STATE_DIM, ACTION_DIM, LIMIT = 113, 7, 520
EMA = 0.005  # fraction of the NEW online V mixed into the target after each step
UPDATES, BATCH, LR = 1000, 128, 3e-4


def ck(out, task, method, gamma, seed):
    if task not in TASKS or method not in TAUS or gamma not in GAMMAS or seed not in SEEDS:
        raise ValueError("invalid task/method/gamma/seed")
    return Path(out) / f"t{task}_{method}_{GAMMAS[gamma]}_{seed}.pt"


def _training_data(task):
    """Use the original order and split. No six-candidate data are loaded."""
    if task not in TASKS:
        raise ValueError("unknown task")
    for name in ("12_difficulty_survey", "13_credit"):
        path = str(HERE.parent / name)
        if path not in sys.path:
            sys.path.insert(0, path)
    import learner
    groups = ("screen", "train")
    eps = [e["fusion"] for e in learner.wf.records(task, groups)]
    hashes = {f"{group}/{i}": file_hash(learner.src(group, task, i))
              for group in groups for i in learner.GROUPS[group]}
    if (len(eps) != 60 or len({e.metadata["init_hash"] for e in eps}) != 30
            or len(hashes) != 30 or len({e.episode_id for e in eps}) != 60):
        raise ValueError("expected 60 train trajectories from 30 initial states")
    return eps, hashes


def _prepare(episodes, device):
    if not episodes or len({(e.task_id, e.policy_id) for e in episodes}) != 1:
        raise ValueError("need one task and one behavior policy")
    for ep in episodes:
        ep.validate()
        if ep.metadata.get("group") not in ("screen", "train"):
            raise ValueError("only screen/train are eligible")
        if (ep.obs.shape[1] != STATE_DIM - 1 or ep.action.shape[1] != ACTION_DIM
                or ep.remaining_steps[0] != LIMIT or not ep.terminated[-1]
                or ep.reward[-1] not in (0, 1) or ep.reward[:-1].any()
                or (ep.reward[-1] == 0 and len(ep) != LIMIT)):
            raise ValueError("expected complete success-reward MINERVA trajectories")
    def state_features(ep, nxt=False):
        obs = ep.next_obs if nxt else ep.obs
        return np.column_stack((obs, (ep.remaining_steps - int(nxt)) / LIMIT))
    x = np.concatenate([state_features(e) for e in episodes])
    xn = np.concatenate([state_features(e, True) for e in episodes])
    a = np.concatenate([e.action for e in episodes]).astype(np.float64)
    rewards = np.concatenate([e.reward for e in episodes])
    terminal = np.concatenate([e.terminated for e in episodes])
    mu, sd = x.mean(0), x.std(0).clip(min=1e-6)
    am, ad = a.mean(0), a.std(0).clip(min=1e-6)
    def tensor(v):
        return torch.as_tensor(v, dtype=torch.float32, device=device)
    x = tensor((x - mu) / sd)
    # Applied only after assembling next states separately per episode.
    xn[terminal] = mu
    xn = tensor((xn - mu) / sd)
    xa = torch.cat((x, tensor((a - am) / ad)), dim=1)
    statistics = dict(mean=mu.tolist(), scale=sd.tolist(),
                      action_mean=am.tolist(), action_scale=ad.tolist())
    return (x, xn, xa, tensor(rewards), torch.as_tensor(terminal, device=device)), statistics


def _losses(q, v, v_next, reward, terminal, tau, gamma):
    """Both targets use pre-update networks. Only the prediction path has gradients."""
    y = reward + gamma * torch.where(terminal, 0., v_next.detach())
    residual = q.detach() - v
    weight = torch.where(residual >= 0, tau, 1 - tau)
    return (q - y).square().mean(), (weight * residual.square()).mean()


@torch.no_grad()
def _ema(target, online, mix=EMA):
    for a, b in zip(target.parameters(), online.parameters(), strict=True):
        a.lerp_(b, mix)


def fit(episodes, method, gamma, seed, device="cpu", *, updates=UPDATES):
    """Fit independent single Q and V networks. The CLI fixes updates to 1,000."""
    if method not in TAUS or gamma not in GAMMAS or updates < 1:
        raise ValueError("unknown critic or invalid schedule")
    (x, xn, xa, r, done), stats = _prepare(episodes, device)
    torch.manual_seed(seed)
    # Initialize V first so that it matches the state-value baseline for this seed.
    v = scalar_mlp(STATE_DIM, HIDDEN).to(device)
    q = scalar_mlp(STATE_DIM + ACTION_DIM, HIDDEN).to(device)
    target_v = copy.deepcopy(v).requires_grad_(False).eval()
    opt_q = torch.optim.Adam(q.parameters(), lr=LR)
    opt_v = torch.optim.Adam(v.parameters(), lr=LR)
    ix = np.random.default_rng(seed).integers(len(x), size=(updates, BATCH))
    losses = []
    for batch in torch.as_tensor(ix, device=device):
        q0 = q(xa[batch]).squeeze(1)
        v0 = v(x[batch]).squeeze(1)
        vn = target_v(xn[batch]).squeeze(1)
        lq, lv = _losses(q0, v0, vn, r[batch], done[batch], TAUS[method], gamma)
        opt_q.zero_grad(set_to_none=True)
        opt_v.zero_grad(set_to_none=True)
        (lq + lv).backward()
        opt_q.step()
        opt_v.step()
        _ema(target_v, v)
        losses.append(torch.stack((lq.detach(), lv.detach())))
    losses = torch.stack(losses).cpu().numpy()
    if not np.isfinite(losses).all():
        raise FloatingPointError("nonfinite training loss")
    def weights(net):
        pars = net.cpu().state_dict()
        if not all(torch.isfinite(t).all() for t in pars.values()):
            raise FloatingPointError("nonfinite weights")
        return pars
    return dict(**stats, method=method, tau=TAUS[method], gamma=gamma, seed=seed,
                mode="fusion", reward_spec="success", horizon=LIMIT,
                input_dim=STATE_DIM, action_dim=ACTION_DIM, hidden=list(HIDDEN),
                task_id=episodes[0].task_id, policy_id=episodes[0].policy_id,
                updates=updates, lr=LR, batch_size=BATCH, ema_mix=EMA, target_refresh=1,
                state_dict=weights(v), q_state_dict=weights(q), target_state_dict=weights(target_v),
                losses=losses[:, 1].tolist(), q_losses=losses[:, 0].tolist(),
                trained=[e.episode_id for e in episodes], n_transitions=len(x),
                train_success=sum(int(e.reward[-1]) for e in episodes),
                device=str(device), torch_version=str(torch.__version__))


class Predictor:
    """x[...,113] = [current 8, previous 8, context 96, remaining/520].
    a[...,7] is the logged raw control, aligned to x. Returns numpy arrays.
    The checkpoint is also compatible with advantage.value.ValuePredictor for V.
    """
    def __init__(self, record, device="cpu"):
        self.checkpoint = record
        self.device = device
        self.gamma = record["gamma"]
        def network(dim, name):
            net = scalar_mlp(dim, record["hidden"])
            net.load_state_dict(record[name])
            return net.to(device).eval().requires_grad_(False)
        self._v = network(STATE_DIM, "state_dict")
        self._target = network(STATE_DIM, "target_state_dict")
        self._q = network(STATE_DIM + ACTION_DIM, "q_state_dict")

    def _normalize(self, values, prefix, dim):
        v = np.asarray(values)
        if v.ndim == 0 or v.shape[-1] != dim or not np.isfinite(v).all():
            raise ValueError(f"expected finite input ending in {dim} features")
        m = np.asarray(self.checkpoint[prefix + "mean"])
        s = np.asarray(self.checkpoint[prefix + "scale"])
        return torch.as_tensor((v - m) / s, device=self.device, dtype=torch.float32)

    @torch.inference_mode()
    def _predict(self, net, x, a=None):
        z = self._normalize(x, "", STATE_DIM)
        if a is not None:
            u = self._normalize(a, "action_", ACTION_DIM)
            if u.shape[:-1] != z.shape[:-1]:
                raise ValueError("unaligned state/action")
            z = torch.cat((z, u), dim=-1)
        return net(z).squeeze(-1).cpu().numpy()

    def v(self, x):
        return self._predict(self._v, x)

    def v_target(self, x):
        return self._predict(self._target, x)

    def q(self, x, a):
        return self._predict(self._q, x, a)

    def qv(self, x, a):
        return self.q(x, a) - self.v(x)


def load(path, device="cpu"):
    return Predictor(torch.load(path, weights_only=True, map_location="cpu"), device)


def run(args):
    torch.set_num_threads(1)
    for task in args.tasks:
        eps, hashes = _training_data(task)
        for gamma in args.gammas:
            for method in args.methods:
                for seed in args.seeds:
                    dest = ck(args.out, task, method, gamma, seed)
                    provenance = dict(task=task, method=method, gamma=gamma, seed=seed,
                                      data_hashes=hashes, code_hash=file_hash(Path(__file__)))
                    if dest.exists():
                        record = torch.load(dest, map_location="cpu", weights_only=True)
                        if any(record.get(k) != v for k, v in provenance.items()):
                            raise ValueError(f"refusing incompatible checkpoint {dest}")
                        tag = "reused"
                    else:
                        record = fit(eps, method, gamma, seed, args.device)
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
    parser.add_argument("--tasks", type=int, nargs="+", default=TASKS, choices=TASKS)
    parser.add_argument("--gammas", type=float, nargs="+", default=tuple(GAMMAS), choices=tuple(GAMMAS))
    parser.add_argument("--methods", nargs="+", default=tuple(TAUS), choices=tuple(TAUS))
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, choices=SEEDS)
    parser.add_argument("--device", default="cpu")
    run(parser.parse_args())
