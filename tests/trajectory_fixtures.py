"""Small deterministic fixtures for value and boundary tests. No training data."""
import numpy as np

from advantage.schema import Episode

HORIZON, STATES, POLICY_ADVANCE = 24, 5, 0.6


def outcomes(state, action, states=STATES, regime="constant"):
    if regime == "constant":
        fail, advance = ((0.02, 0.45) if action == 0 else (0.08, 0.75))
    elif regime == "state_dependent":
        # Near the goal the cautious action becomes better; at the start the
        # aggressive one is. This makes the optimal action state dependent,
        # which a constant-preference MDP cannot test.
        progress = state / max(states - 1, 1)
        if action == 0:
            fail, advance = 0.08, 0.45 + 0.30 * progress
        else:
            fail, advance = 0.02 + 0.24 * progress, 0.75
    else:
        raise ValueError(f"unknown regime: {regime}")
    new_state = state + 1
    return [(fail, states, 0., True),
            ((1-fail)*advance, new_state, float(new_state == states), new_state == states),
            ((1-fail)*(1-advance), state, 0., False)]


def exact_values(gamma, horizon=HORIZON, states=STATES, policy_advance=POLICY_ADVANCE,
                 regime="constant"):
    """Evaluation-only oracle; not passed to any training target."""
    if horizon < 1 or states < 1:
        raise ValueError("horizon and states must be positive")
    if not 0 <= policy_advance <= 1:
        raise ValueError("policy_advance must be a probability")
    value = np.zeros((horizon+1, states+1))
    q = np.zeros((horizon, states, 2))
    for t in range(horizon-1, -1, -1):
        for s in range(states):
            for a in range(2):
                q[t, s, a] = sum(p*(r + (0 if done else gamma*value[t+1, nxt]))
                                 for p, nxt, r, done in outcomes(s, a, states, regime))
            value[t, s] = (1-policy_advance)*q[t, s, 0] + policy_advance*q[t, s, 1]
    return value, q


def generate(count=450, seed=0, horizon=HORIZON, states=STATES, policy_advance=POLICY_ADVANCE,
             regime="constant"):
    if horizon < 1 or states < 1:
        raise ValueError("horizon and states must be positive")
    rng = np.random.default_rng(seed)
    result = []
    for i in range(count):
        state = 0
        obs, nxt, actions, rewards = [], [], [], []
        for t in range(horizon):
            action = int(rng.random() < policy_advance)
            choices = outcomes(state, action, states, regime)
            _, next_state, reward, done = choices[rng.choice(3, p=[c[0] for c in choices])]
            obs.append([state]); nxt.append([next_state]); actions.append([action]); rewards.append(reward)
            state = next_state
            if done:
                break
        term = np.zeros(len(rewards), bool); term[-1] = True
        result.append(Episode(f"toy-{seed}-{i}", f"toy-{seed}-{i}", "progress-v1",
            "fixed-random-policy-v1", np.array(obs), np.array(nxt), np.array(actions),
            np.array(rewards), term, np.zeros(len(rewards), bool),
            horizon-np.arange(len(rewards)),
            {"schema_version": 1, "feature_version": "progress-and-time-v1", "seed": seed,
             "horizon": horizon, "states": states, "policy_advance": policy_advance,
             "regime": regime, "success": bool(rewards[-1]), "synthetic": True}))
    return result
