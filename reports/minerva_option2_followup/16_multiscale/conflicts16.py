"""Frozen experiment 16.1. Descriptive, paired analyses of one-second candidates.

Place beside the published 14 and 15 report directories, or point MINERVA_REPORTS
to their parent. No training, simulation, GPU, or non-public artifacts required.
"""
from pathlib import Path
from itertools import combinations, product
import argparse
import hashlib
import json
import os
import sys

import numpy as np

BASE = Path(os.environ.get("MINERVA_REPORTS", Path(__file__).resolve().parent.parent))
S15 = BASE / "15_time_critic_progress"
sys.path.insert(0, str(S15))
import analyze15 as a

H = (20, 40, 60, 100)
IJ = np.triu_indices(6, 1)
MARGIN = .02
SOURCE = S15 / "results" / "frozen" / "blind_full.npz"
LABELS = S15 / "results" / "progress" / "progress_labels.csv"
OUTCOMES = a.R / "outcomes.npz"


def sign(x):
    """Machine-level roundoff after subtracting a common mean is a tie."""
    return np.sign(np.where(np.abs(x) < 1e-12, 0., x)).astype(np.int8)


def diff(x):
    return x[:, IJ[0]] - x[:, IJ[1]]


def read_inputs():
    with np.load(SOURCE) as f:
        idx, end = f["id"], f["end"]
        positions = list(f["H"])
        seeds = np.take(f["pred_success_5"], [positions.index(h) for h in H], axis=-1)
    expected = {int(t["index"]) for t in a.meta if int(t["k"]) >= 10}
    if len(idx) != 240 or set(idx) != expected or seeds.shape != (3, 240, 6, 4):
        raise ValueError("Expected all 240 held-out starts, six candidates and three TD-5 seeds")
    if not np.isfinite(seeds).all() or any(int(a.meta[i]["index"]) != i for i in idx):
        raise ValueError("Invalid predictions or metadata alignment")
    with np.load(OUTCOMES) as f:
        raw = {k: f[k][idx].astype(float) for k in ("cost90", "success")}
    for key, data in raw.items():
        if data.shape != (240, 8, 6) or not np.isfinite(data).all():
            raise ValueError("Broken paired reference " + key)
    return idx, end, seeds, raw


def read_progress(idx, extra):
    rows = {}
    ids = set(idx)
    for file in ([LABELS, extra] if extra else [LABELS]):
        seen = set()
        for t in a.read(file):
            i, j, h = key = tuple(int(t[k]) for k in ("index", "j", "h"))
            if i not in ids or h not in H:
                continue
            if key in seen or not 0 <= j < 6:
                raise ValueError(f"Duplicate or invalid key {key} in {file}")
            seen.add(key)
            v = t["progress_label"].strip()
            label = float(v) if v else None
            if label not in (-1, 0, 1, None):
                raise ValueError(f"Unknown label {v} at {key}")
            if key in rows:
                if label != rows[key][0] or t["phase"] != rows[key][1]:
                    raise ValueError(f"Conflicting first-second label or start phase at {key}")
                continue
            rows[key] = label, t["phase"], t["reason"]
    phase = np.array([rows[i, 0, 20][1] for i in idx])
    if any(rows[i, j, 20][1] != phase[k] for k, i in enumerate(idx) for j in range(6)):
        raise ValueError("First-second phase must be determined by the shared start")
    labels, coverage = {}, {}
    for h in H:
        if any(key[-1] == h for key in rows):
            labels[h] = np.array([[rows.get((i, j, h), (None,))[0] for j in range(6)]
                                  for i in idx], float)
            coverage[h] = sum(key[-1] == h for key in rows)
    if extra and len(labels) == 1:
        raise ValueError("No additional progress labels found")
    return phase, rows, labels, coverage


def groups(task, phase, end):
    yield "all", np.ones(len(task), bool)
    for t in sorted(set(task)):
        yield "task_" + t, task == t
    for p in sorted(set(phase)):
        yield "phase_" + p, phase == p
        for t in sorted(set(task[phase == p])):
            yield "task_" + t + "_phase_" + p, (task == t) & (phase == p)
    completed = (end <= 100).any(1)
    yield "no_success_5s", ~completed
    yield "some_success_5s", completed


def ratio_ci(hits, eligible, w):
    ratio = a.div(w @ (hits & eligible).sum(1), w @ eligible.sum(1))
    lo, hi = a.interval(ratio)
    return dict(last_win=ratio[0], lo=lo, hi=hi, finite_reps=np.isfinite(ratio[1:]).sum())


def transition(signed, valid, w):
    """signed = prediction direction times label direction."""
    first, last = signed[..., 0], signed[..., -1]
    flip = valid & (first * last < 0)
    same = valid & (first * last > 0)
    return dict(n=valid.sum(), scenes=valid.any(1).sum(),
                flips=flip.sum(), flip_scenes=flip.any(1).sum(),
                first_correct=(flip & (first > 0)).sum(), last_correct=(flip & (last > 0)).sum(),
                both_correct=(same & (first > 0)).sum(), both_wrong=(same & (first < 0)).sum(),
                endpoint_ties=(valid & ~(flip | same)).sum(), **ratio_ci(last > 0, flip, w))


def pattern_counts(signed, mask):
    """Return all 16 directional paths plus one explicit any-tie stratum."""
    x = signed[mask]
    counts = {"".join("C" if i > 0 else "E" for i in p):
              np.all(x == p, axis=1).sum() for p in product([1, -1], repeat=4)}
    counts["any_tie"] = (x == 0).any(1).sum()
    if sum(counts.values()) != len(x):
        raise ValueError("Non-exhaustive classification")
    return counts


def split_check(key, raw, sets):
    """Repartition eight paired rounds together, never resample candidates."""
    rows = []
    for left in combinations(range(8), 4):
        if 0 not in left:
            continue
        right = sorted(set(range(8)) - set(left))
        for unit, compare in (("segment", a.centered), ("pair", diff)):
            u, v = (compare(raw[:, part].mean(1)) for part in (left, right))
            agree = sign(u) * sign(v)
            strong = (np.abs(u) >= MARGIN) & (np.abs(v) >= MARGIN)
            for name, m in sets[unit].items():
                rows.append(dict(reference=key, unit=unit, subset=name, left="r"+"".join(map(str,left)),
                                 n=m.sum(), matching=((agree > 0) & m).sum(),
                                 opposite=((agree < 0) & m).sum(), tied=((agree == 0) & m).sum(),
                                 matching_strong=((agree > 0) & strong & m).sum(),
                                 opposite_strong=((agree < 0) & strong & m).sum()))
    return rows


def ref_analysis(idx, scores, seeds, raw, panels, reps):
    center = a.centered(scores)
    direction = sign(center)
    unanimous = np.abs(sign(seeds - seeds.mean(2, keepdims=True)).sum(0)) == 3
    pairs = sign(diff(scores))
    results = {s: [] for s in ("transitions", "paths", "pair_reversals", "halves",
                               "seed_agreement", "window_changes")}
    refs = {k: v.mean(1).round(12) for k, v in raw.items()}
    for key, y in refs.items():
        r = a.centered(y)
        valid = np.abs(r) >= MARGIN
        signed = direction * sign(r)[..., None]
        gap = diff(y)
        comparable = sign(gap) != 0
        psigned = pairs * sign(gap)[..., None]
        flip = valid & (signed[..., 0] * signed[..., -1] < 0)
        rev = comparable & (psigned[..., 0] * psigned[..., -1] < 0)
        small = np.abs(gap) < MARGIN
        sets = {"segment": {"all": valid, "flip": flip,
                            "same": valid & (signed[..., 0] * signed[..., -1] > 0)},
                "pair": {"all": comparable, "reversal": rev,
                         "reversal_small": rev & small, "reversal_large": rev & ~small}}
        results["halves"].extend(split_check(key, raw[key], sets))
        for group, g in panels:
            w = a.weights(idx[g], reps if "_phase_" not in group else 0)
            prefix = dict(reference=key, group=group)
            def detail(mask):
                return transition(signed[g], mask[g], w)
            results["transitions"].append(dict(**prefix, **detail(valid)))
            counts = pattern_counts(signed[g], valid[g])
            results["paths"].extend(dict(**prefix, path=p, count=n, total=valid[g].sum())
                                    for p,n in counts.items())
            for t in (1, 2, 3):
                for k in sorted(set([0, t-1])):
                    part = transition(signed[g][..., [k,t]], valid[g], w[:1])
                    results["window_changes"].append(dict(**prefix, first_h=H[k], last_h=H[t], **part))
            for name, m in (("all", comparable), ("small", comparable & small),
                            ("large", comparable & ~small)):
                results["pair_reversals"].append(dict(**prefix, gap=name,
                    reversed_equal_success=(rev[g] & m[g] & (diff(refs["success"])[g] == 0)).sum(),
                    **transition(psigned[g], m[g], w)))
            if group == "all":
                for k in (0, 3):
                    for status in (True, False):
                        m = valid & (unanimous[..., k] == status)
                        results["seed_agreement"].append(dict(**prefix, seed_window=H[k],
                            unanimous=int(status), **detail(m)))
    return results, refs


def evaluation(idx, scores, refs, progress, panels, reps):
    """All horizons reuse identical labels and eligible tuples for each row group."""
    known = np.logical_and.reduce([np.isfinite(v) for v in progress.values()])
    cases = []
    for key,y in refs.items():
        delta = a.centered(y)
        m = np.abs(delta) >= MARGIN
        cases.extend([(key, "single", scores, m, delta > 0),
                      (key, "centered", a.centered(scores), m, delta > 0)])
    for h,y in progress.items():
        cases.append((f"progress_{h}", "single", scores, np.isfinite(y), y > 0))
    rows = []
    for label, mode, values, eligible, positive in cases:
        for cohort in (["available", "common_progress"] if len(progress)>1 else ["available"]):
            mask = eligible if cohort == "available" else eligible & known
            for group, g in panels:
                if "_phase_" in group or group == "some_success_5s":
                    continue
                m, p = mask[g], positive[g]
                n = int(m.sum())
                pos = int((m & p).sum())
                w = a.weights(idx[g], reps if group == "all" else 0)
                for k, h in enumerate(H):
                    auc, ap = a.classify(values[g,:,k], p, m, w)
                    if k == 0:
                        base = (auc, ap)
                    row = dict(group=group, reference=label, scoring=mode, cohort=cohort,
                               score_h=h, n=n, positive=pos, negative=n-pos,
                               scenes=m.any(1).sum(), negative_scenes=(m & ~p).any(1).sum(),
                               mixed_scenes=((m & p).any(1) & (m & ~p).any(1)).sum(),
                               prevalence=pos/n if n else np.nan)
                    for name, metric, baseline in zip(("auroc","ap"), (auc,ap), base):
                        row[name] = metric[0]
                        delta = metric - baseline
                        row[name+"_vs20"] = delta[0]
                        row[name+"_lo"], row[name+"_hi"] = a.interval(delta)
                    row["finite_reps"] = np.isfinite(auc[1:]).sum()
                    rows.append(row)
    return rows


def records(idx, scores, seeds, refs, physical, task, phase, end):
    r = a.centered(refs["cost90"])
    u = a.centered(scores)
    z = sign(u) * sign(r)[..., None]
    unanimous = np.abs(sign(seeds - seeds.mean(2, keepdims=True)).sum(0)) == 3
    rows = []
    for k, i in enumerate(idx):
        for j in range(6):
            valid = abs(r[k,j]) >= MARGIN
            row = dict(index=i, j=j, task=task[k], phase=phase[k], frame=a.meta[i]["frame"],
                       success_step=end[k,j] if end[k,j]<=100 else "",
                       cost90=refs["cost90"][k,j], success=refs["success"][k,j],
                       relative_cost90=r[k,j], eligible=int(valid),
                       path="".join({-1:"E", 0:"T", 1:"C"}[s] for s in z[k,j]) if valid else "")
            for l,h in enumerate(H):
                value, _, reason = physical.get((i,j,h), (None, None, None))
                row.update({f"raw_{h}":scores[k,j,l], f"centered_{h}":u[k,j,l],
                            f"unanimous_{h}":int(unanimous[k,j,l]),
                            f"progress_{h}":value, f"reason_{h}":reason})
            rows.append(row)
    return rows


def run(out, extra=None, reps=3000):
    idx, end, seeds, raw = read_inputs()
    phase, physical, progress, coverage = read_progress(idx, extra)
    task = np.array([a.meta[i]["task"] for i in idx])
    panels = list(groups(task, phase, end))
    scores = seeds.mean(0)
    tables, refs = ref_analysis(idx, scores, seeds, raw, panels, reps)
    tables["metrics"] = evaluation(idx, scores, refs, progress, panels, reps)
    tables["segments"] = records(idx, scores, seeds, refs, physical, task, phase, end)
    out.mkdir(exist_ok=True, parents=True)
    for name, rows in tables.items():
        a.save(out / (name+".csv"), rows)
    files = [SOURCE, LABELS, OUTCOMES, a.R/"metadata.csv", S15/"analyze15.py"]
    hashes = {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    if extra:
        hashes["additional_progress"] = hashlib.sha256(extra.read_bytes()).hexdigest()
    manifest = dict(sha256=hashes, score_h=H, progress_rows=coverage, reps=reps,
        model="success_5, arithmetic mean of 3 training seeds",
        cohort="240 held-out scenes, 6 one-second candidates each. Longer scores include the original policy.",
        paths="C correct, E error, T tie. Signed by relative position to the six-candidate mean. Blank outside cost90 eligibility in segments.",
        transitions="Endpoint sign changes among segments at least 0.02 from the 8-round scene mean. first_correct and last_correct count only flips. Endpoint ties reported separately. last_win is the proportion of flips won by the later score.",
        pairs="Each unordered within-scene pair counted once. Exclude reference ties. Small reference gap below 0.02. Reversals exclude predicted ties. Pair totals are micro counts, not equal-scene rank accuracy.",
        halves="35 unordered 4-versus-4 splits. Same split for all candidates. Subsets fixed by full 8-round reference. Strong if both halves clear 0.02. These splits are dependent, not independent replicates.",
        metrics="cost90 and success use the same 0.02 rule separately. Progress is positive for advance, negative for stall or regression. Unknown excluded. Single uses raw scores. common_progress requires all supplied progress windows known, plus eligibility for the row's own reference. Blank when a class is missing.",
        intervals="Paired percentile 95% by scene within task, source and sampling strata. For metrics, lo and hi describe differences from 20 steps. For transitions and reversals they describe last_win. Uncorrected. Zero finite_reps means unavailable or not computed.",
        units="h counts raw steps at 20 Hz. index and j are zero-based. phase fixed at shared start.",
        tables={k:len(v) for k,v in tables.items()})
    (out/"design.json").write_text(json.dumps(manifest, indent=2)+"\n",encoding="utf-8")
    print("First versus last", tables["transitions"][0])
    print("Tables", manifest["tables"])


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--out", required=True, type=Path)
    args.add_argument("--progress", type=Path)
    args.add_argument("--reps", type=int, default=3000)
    options = args.parse_args()
    if options.reps < 0:
        args.error("Negative bootstrap replicate count")
    run(options.out, options.progress, options.reps)
