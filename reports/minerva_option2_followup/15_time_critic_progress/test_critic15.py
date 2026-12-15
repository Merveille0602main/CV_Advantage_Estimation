"""CPU-only tests on synthetic transitions. No project trajectories needed."""
from copy import deepcopy

import numpy as np
import pytest
import torch

import critic15 as c
from advantage.schema import Episode
from advantage.value import ValuePredictor


def _tiny():
    rng = np.random.default_rng(52)
    n = 9
    x = rng.standard_normal((n + 1, 112))
    a = rng.uniform(-1, 1, (n, 7))
    a[:, 1] = 0.5  # one constant channel to exercise the scale floor
    return Episode("demo", "parent", "toy", "frozen", x[:-1], x[1:], a,
                   np.r_[np.zeros(n - 1), 1.0], np.arange(n) == n - 1,
                   np.zeros(n, dtype=bool), 520 - np.arange(n),
                   {"group": "train", "init_hash": "dummy"})


def test_expectile_uses_stopgrad_q_and_rewards_obey_terminal_mask():
    q = torch.tensor([1., -1., .5], requires_grad=True)
    v = torch.tensor([0., 0., .5], requires_grad=True)
    target = torch.tensor([100., 10., 1.], requires_grad=True)
    reward = torch.tensor([1., 0., .2])
    done = torch.tensor([True, True, False])
    a,b = c._losses(q, v, target, reward, done, .8, .99)
    assert a.item() == pytest.approx((0 + 1 + (.5 - 1.19)**2)/3)
    assert b.item() == pytest.approx((.8 + .2)/3)
    b.backward()
    assert q.grad is None and target.grad is None
    np.testing.assert_allclose(v.grad.numpy(), [-1.6/3, .4/3, 0], atol=1e-7)
    v.grad = None
    a.backward()
    assert v.grad is None and target.grad is None
    np.testing.assert_allclose(q.grad.numpy(), [0, -2/3, 2*(.5-1.19)/3], atol=1e-7)


def test_mean_endpoint_and_ema():
    q = torch.tensor([1., -.4])
    v = torch.tensor([0., .1])
    y = torch.zeros_like(v)
    d = torch.tensor([False, True])
    _,loss = c._losses(q, v, y, y, d, c.TAUS["sarsa"], 1.)
    assert loss.item() == pytest.approx(.5 * ((q-v)**2).mean().item())
    net = torch.nn.Linear(2, 1)
    old = deepcopy(net)
    for x in net.parameters():
        x.data.fill_(2.)
    for x in old.parameters():
        x.data.zero_()
    c._ema(old, net)
    for x in old.parameters():
        torch.testing.assert_close(x, torch.full_like(x, 2*c.EMA))


def test_no_cross_episode_targets_and_no_test_training():
    ep = _tiny()
    (x, xn, xa, r, d), stats = c._prepare([ep], "cpu")
    assert x.shape == (len(ep), 113) and xa.shape == (len(ep), 120)
    assert stats["action_scale"][1] == 1e-6
    torch.testing.assert_close(xn[:-1], x[1:])
    assert torch.all(xn[-1] == 0)
    assert d[-1] and r[-1] == 1. and torch.isfinite(xa).all()
    ep.metadata["group"] = "held"
    with pytest.raises(ValueError, match="screen/train"):
        c._prepare([ep], "cpu")


@pytest.mark.parametrize("method,gamma", [("iql", 1.), ("sarsa", .99)])
def test_synthetic_replay_and_compatibility(tmp_path, method, gamma):
    torch.set_num_threads(1)
    ep = _tiny()
    saved = c.fit([ep], method, gamma, 0, updates=15)
    assert saved["tau"] == c.TAUS[method]
    assert len(saved["losses"])==len(saved["q_losses"])==15
    path = c.ck(tmp_path, 0, method, gamma, 0)
    torch.save(saved, path)
    net = c.load(path)
    x = np.column_stack([ep.obs, ep.remaining_steps/520])
    v, q = net.v(x), net.q(x, ep.action)
    assert np.isfinite(v).all() and np.isfinite(q).all()
    assert not np.array_equal(v, net.v_target(x))
    np.testing.assert_allclose(v, ValuePredictor(path).predict(ep), atol=1.e-6)
    np.testing.assert_allclose(net.qv(x, ep.action), q-v, atol=1.e-6)
    np.testing.assert_allclose(net.qv(x.reshape(3,3,-1), ep.action.reshape(3,3,-1)),
                               (q-v).reshape(3,3), atol=1.e-6)
    assert net.v(x[0]).shape == ()
    assert saved["losses"] == c.fit([ep], method, gamma, 0, updates=15)["losses"]
    with pytest.raises(ValueError, match="unaligned"):
        net.q(x, ep.action[:-1])
    with pytest.raises(ValueError, match="finite"):
        net.v(x[:, :-1])


def test_sampled_uses_next_logged_control_without_episode_wraparound():
    import sampled15 as s

    ep = _tiny()
    ep2 = deepcopy(ep)
    ep2.action[:, 0] += 5
    (x, xa, xna, r, d), _ = s._replay([ep, ep2], "cpu")
    assert d.sum() == 2
    torch.testing.assert_close(xna[d], torch.zeros_like(xa[d]))
    torch.testing.assert_close(xna[:len(ep)-1], xa[1:len(ep)])
    torch.testing.assert_close(xna[len(ep):-1], xa[len(ep)+1:])
    ep2.metadata["group"] = "held"
    with pytest.raises(ValueError, match="screen/train"):
        s.fit([ep, ep2], 1., 0, updates=1)


def test_sampled_first_batch_uses_target_q_and_can_reload(tmp_path):
    import sampled15 as s

    torch.set_num_threads(1)
    ep = _tiny()
    (x, xa, xna, r, d), _ = s._replay([ep], "cpu")
    torch.manual_seed(1)
    v = c.scalar_mlp(c.STATE_DIM, c.HIDDEN)
    q = c.scalar_mlp(c.STATE_DIM + c.ACTION_DIM, c.HIDDEN)
    ix = np.random.default_rng(1).integers(len(ep), size=c.BATCH)
    with torch.no_grad():
        q0 = q(xa[ix]).squeeze(1)
        target = r[ix] + .99 * (~d[ix]) * q(xna[ix]).squeeze(1)
        qloss = (target - q0).square().mean()
        vloss = .5 * (q0 - v(x[ix]).squeeze(1)).square().mean()
    saved = s.fit([ep], .99, 1, updates=2)
    assert saved["q_losses"][0] == pytest.approx(qloss.item())
    assert saved["losses"][0] == pytest.approx(vloss.item())
    path = s.ck(tmp_path, 5, .99, 1)
    assert path.name == "t5_sampled_g990_1.pt"
    torch.save(saved, path)
    net = c.load(path)
    features = np.column_stack([ep.obs, ep.remaining_steps/520])
    np.testing.assert_allclose(net.v(features), ValuePredictor(path).predict(ep), atol=1e-6)
    assert np.isfinite(net.qv(features, ep.action)).all()
