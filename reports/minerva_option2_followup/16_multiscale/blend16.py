"""Evaluate fixed multiscale scoring rules on frozen stage-15 TD-5 predictions.

Only the phase rule uses privileged start-state information. The diagnostic
on seed agreement needs a group of six and is never used to score a clip.
All rules are exploratory, as the stage-15 test set was already inspected.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


STAGE15 = Path(__file__).resolve().parent.parent / "15_time_critic_progress"
HORIZONS = (20, 40, 60, 100)
FIXED = tuple(f"fixed_{h // 20}s" for h in HORIZONS)
PHASES = ("reach_grasp", "lift", "carry", "place", "close_door")
BASE = "fixed_5s"
# The success reward is on the unit scale. Cap inverse precision at the
# equivalent of a 0.001 standard deviation, regardless of test predictions.
EPS = 1.e-6


def window_weights(pred):
    """Input (..., seed, horizon). Output (..., horizon), per clip."""
    p = np.asarray(pred, dtype=np.float64)
    if p.shape[-2:] != (3, 4) or not np.isfinite(p).all():
        raise ValueError("expected finite (...,3,4) TD-5 scores")
    precision = 1.0 / (p.var(axis=-2, ddof=1) + EPS)
    return precision / precision.sum(axis=-1, keepdims=True)


def scores(pred, phase=None):
    """Return a dict of scalar or batched TD-5 Advantage scores.

    pred has shape (..., 3 seeds, 4 nested windows in order 1, 2, 3, 5 s).
    phase is optional and must broadcast to pred.shape[:-2]. Pass an
    array of shape (scenes, 1) for a batch of (scenes, 6, 3, 4).
    """
    weights = window_weights(pred)
    x = np.asarray(pred, dtype=np.float64).mean(axis=-2)
    methods = {name: x[..., i] for i, name in enumerate(FIXED)}
    methods["equal"] = x.mean(axis=-1)
    methods["invvar"] = (x * weights).sum(axis=-1)
    if phase is not None:
        phase = np.broadcast_to(phase, x.shape[:-1])
        if not np.isin(phase, PHASES).all():
            raise ValueError("invalid phase at the shared starting state")
        methods["phase"] = np.where(phase == "carry", x[..., 0], x[..., -1])
    return methods


def load_predictions(a):
    """Load only frozen test predictions and start phase, never outcomes."""
    fn = a.D / "results/frozen/blind_full.npz"
    with np.load(fn, allow_pickle=False) as f:
        ids, h, end = f["id"], f["H"], f["end"]
        if ids.ndim != 1 or not np.issubdtype(ids.dtype, np.integer):
            raise ValueError("invalid scene indices")
        ix = [list(h).index(j) for j in HORIZONS]
        p = np.take(f["pred_success_5"], ix, axis=-1).transpose(1, 2, 0, 3)
    held = {int(m["index"]) for m in a.meta if int(m["k"]) >= 10}
    if len(ids) != 240 or set(ids) != held or p.shape != (240, 6, 3, 4):
        raise ValueError("expected all 240 stage-15 test scenes and six clips each")
    if end.shape != p.shape[:2] or any(int(a.meta[i]["index"]) != i for i in ids):
        raise ValueError("scene metadata alignment error")
    start = {}
    for row in a.read(a.D / "results/progress/progress_labels.csv"):
        key = (int(row["index"]), int(row["j"]))
        if row["h"] == "20" and key[0] in held:
            if key in start:
                raise ValueError(f"duplicate phase record at {key}")
            start[key] = row["phase"]
    phases = np.array([[start[i, j] for j in range(6)] for i in ids])
    if not (phases == phases[:, :1]).all():
        raise ValueError("phase must be constant at the shared start")
    return ids, p, phases[:, :1], end


def score_rows(ids, phases, pred, methods):
    weights = window_weights(pred)
    for n, i in enumerate(ids):
        for j in range(6):
            yield dict(index=int(i), j=j, phase_start=phases[n, 0],
                       **{k: float(x[n, j]) for k, x in methods.items()},
                       **{f"w_{h // 20}s": float(weights[n, j, k])
                          for k, h in enumerate(HORIZONS)})


def margin_control(w, mask, margin, correct, budget):
    """Group-margin control at the same clip coverage as seed unanimity.

    In each scene resample, rank conflicts by absolute 5 s score margin.
    Fractional inclusion at the boundary averages over margin ties.
    """
    if not mask.any():
        return np.full(len(w), np.nan)
    si, cj = np.where(mask)
    rank = np.argsort(-margin[si, cj], kind="stable")
    si, cj = si[rank], cj[rank]
    first = np.r_[0, np.flatnonzero(np.diff(margin[si, cj])) + 1]
    out = np.full(len(w), np.nan)
    for k in range(0, len(w), 256):
        b = slice(k, k + 256)
        mass = w[b, si]
        count = np.add.reduceat(mass, first, axis=1)
        good = np.add.reduceat(mass * correct[si, cj], first, axis=1)
        remain = budget[b, None] - (np.cumsum(count, axis=1) - count)
        use = np.minimum(np.maximum(remain, 0), count)
        hits = (use * good / np.maximum(count, 1)).sum(axis=1)
        np.divide(hits, budget[b], out=out[b], where=budget[b] > 0)
    return out


def confidence(a, pred, y, w, group):
    """Diagnostic conditional on a 1 s vs 5 s sign conflict, after centering."""
    r = a.centered(y)
    x = a.centered(pred[..., 0].mean(axis=-1))
    z = a.centered(pred[..., -1].mean(axis=-1))
    keep = np.abs(r) >= .02
    conflict = keep & (x * z < 0)
    # Center each seed separately, using its own six scores at the same start.
    u = pred[..., -1]
    u = u - u.mean(axis=1, keepdims=True)
    unanimous = (u > 0).all(axis=-1) | (u < 0).all(axis=-1)
    right = z * r > 0
    agree, other = conflict & unanimous, conflict & ~unanimous
    hit = lambda m: w @ (right & m).sum(axis=1)
    count = lambda m: w @ m.sum(axis=1)
    total, budget = count(conflict), count(agree)
    ac = a.div(hit(agree), budget)
    dc = a.div(hit(other), count(other))
    ctrl = margin_control(w, conflict, np.abs(z), right, budget)
    stats = dict(long_correct_rate=a.div(hit(conflict), total),
                 unanimous_coverage=a.div(budget, total), unanimous_correct_rate=ac,
                 other_correct_rate=dc, margin_control_rate=ctrl,
                 vs_other=ac-dc, vs_margin=ac-ctrl)
    return dict(group=group, labeled=int(keep.sum()), conflicts=int(conflict.sum()),
                scenes=int(conflict.any(axis=1).sum()), long_correct=int(hit(conflict)[0]),
                unanimous=int(agree.sum()), unanimous_correct=int(hit(agree)[0]),
                other=int(other.sum()), other_correct=int(hit(other)[0]),
                **a.fields(stats, True))


def evaluate(a, ids, pred, methods, end, y, ok, reps):
    rows, deltas, diagnostic = [], [], []
    for group, g in a.groups(ids, end):
        if group != "all" and not group.startswith("task_") and group != "no_success_5s":
            continue
        w = a.weights(ids[g], reps)
        r = a.centered(y[g])
        keep = np.abs(r) >= .02
        rr = {}
        for method, scores_ in methods.items():
            x = scores_[g]
            counts, values = a.metrics(x, y[g], ok[g], w)
            values["single_auroc"], values["single_ap"] = a.classify(x, r > 0, keep, w)
            rr[method] = values
            rows.append(dict(group=group, method=method, **counts, **a.fields(values, True)))
        for method, values in rr.items():
            if method == BASE:
                continue
            diff = {key: v - rr[BASE][key] for key, v in values.items()}
            deltas.append(dict(group=group, method=method, baseline=BASE, **counts,
                               **a.fields(diff, True)))
        diagnostic.append(confidence(a, pred[g], y[g], w, group))
    return {"metrics": rows, "contrasts": deltas, "confidence": diagnostic}


def run(stage15, reps):
    sys.path.insert(0, str(stage15))
    import analyze15 as a
    if a.D != stage15.resolve():
        raise RuntimeError("wrong stage-15 module on import path")
    ids, pred, phase, end = load_predictions(a)
    methods = scores(pred, phase)
    records = list(score_rows(ids, phase, pred, methods))
    # No thresholds, phase choices or parameters are fitted to the outcomes.
    with np.load(a.R / "outcomes.npz", allow_pickle=False) as f:
        y, ok = [np.round(f[name][ids].mean(axis=1), 12) for name in ("cost90", "success")]
    if y.shape != pred.shape[:2] or ok.shape != y.shape or not np.isfinite([y, ok]).all():
        raise ValueError("reference shape or finiteness mismatch")
    tables = evaluate(a, ids, pred, methods, end, y, ok, reps)
    tables["scores"] = records
    files = [a.D / "results/frozen/blind_full.npz", a.D / "results/progress/progress_labels.csv",
             a.R / "metadata.csv", a.R / "outcomes.npz"]
    setup = dict(horizons=list(HORIZONS), baseline=BASE, bootstrap_reps=reps, seed=151217,
                 epsilon=EPS, sha256={f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files},
                 rules=[
                     "Frozen pure-success TD-5. Average three seeds at each horizon.",
                     "Each score uses one clip. Four windows share one continuation.",
                     "equal averages all four window scores.",
                     "invvar normalizes 1 / (sample variance across seeds + epsilon) over windows per clip.",
                     "Seed spread is not calibrated uncertainty. The windows are correlated.",
                     "phase uses 1 s for carry and 5 s elsewhere, using privileged phase at start.",
                     "All analyses are exploratory on previously inspected scenes. No new model fitting.",
                     "no_success_5s is a postselected sensitivity check."
                 ],
                 metrics=[
                     "Reference is mean cost90 over eight paired continuations per clip.",
                     "rows and pos count clips with absolute deviation from scene mean at least 0.02 and positive labels among those clips.",
                     "auroc and ap center six scores per scene. single_auroc and single_ap use raw scores with the same labels.",
                     "acc averages over valid scenes after averaging non-tied reference pairs per scene. Model ties count half. strong requires pair gap at least 0.02.",
                     "gain and success_gain average over all n scenes. Best-scoring clips share ties and are compared to uniform choice.",
                     "contrasts are method minus fixed_5s. Percentile 95% paired intervals resample whole scenes by task, type and renderer, without multiplicity correction.",
                     "confidence uses labeled clips with opposite 1 s and 5 s centered signs. Long-window unanimity requires all separately centered 5 s seeds to have the same strict sign.",
                     "margin_control_rate uses the largest absolute centered 5 s scores at the same coverage among those conflicts. Ties are averaged. This is a retrospective diagnostic, not a selection rule."
                 ])
    return a, tables, setup


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage15", type=Path, default=STAGE15)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=3000)
    args = parser.parse_args()
    if args.reps < 1:
        parser.error("--reps must be positive")
    a, tables, setup = run(args.stage15, args.reps)
    for name, rows in tables.items():
        a.save(args.out / f"{name}.csv", rows)
    (args.out / "protocol.json").write_text(json.dumps(setup, indent=2) + "\n", encoding="utf-8")
    print("method single_auroc single_ap auroc ap acc gain")
    for row in tables["metrics"]:
        if row["group"] == "all":
            print(row["method"], *(f"{row[k]:.6f}" for k in
                                    ("single_auroc", "single_ap", "auroc", "ap", "acc", "gain")))


if __name__ == "__main__":
    main()
