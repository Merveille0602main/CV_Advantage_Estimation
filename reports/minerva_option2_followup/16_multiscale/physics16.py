"""Reconstruct the physical prefix of each scoring trajectory, without rendering.

pack reads the verified 20-step traces, the minimal integration state of the
controller and the recorded suffix commands. replay runs MuJoCo on CPU. No
checkpoint images, policy models, value predictions or reference rolls enter
the simulator. The two commands can run on different machines.
"""
from pathlib import Path
import argparse
import csv
import gc
import hashlib
import multiprocessing as mp
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = Path(__file__).resolve().parent
STAGE15 = Path(os.environ.get("MINERVA_STAGE15", HERE.parent / "15_time_critic_progress"))
sys.path.insert(0, str(STAGE15))
import physics15 as phys
import progress15 as rules

H = (20, 40, 60, 100)
META = ("index", "task", "k", "frame", "group", "backend", "event")
TRACE = ("xyz", "dest", "ee", "fingers", "goals", "grip", "door")
TAIL = ("z_mujoco_state", "z_mj_state_spec", "z_controller_goal_pos",
        "z_controller_goal_ori", "z_controller_initial_ee_pos",
        "z_controller_initial_ee_ori_mat", "act")
SUFFIX = ("i", "j", "b", "a", "x", "seed", "end", "origin")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def filehash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as src:
        return list(csv.DictReader(src))


def pack_one(arg):
    row, directory, labels, manifest = arg
    i = row["index"]
    folder = phys.SOURCES[row["backend"]] / str(row["task"]) / row["group"] / f"{row['k']:02d}"
    data = dict(**row, **phys.archive(folder / "scene.npz", ("body_pos", "body_quat")))
    for j in range(6):
        stem = f"{i:03d}_{j}"
        src = phys.OUT / "extra" / (stem + ".npz")
        with np.load(phys.OUT / "physics" / (stem + ".npz"), allow_pickle=False) as f:
            need(all(f[k].item() == v for k, v in row.items()) and
                 int(f["version"]) == phys.PHYSICS_VERSION and int(f["j"]) == j, stem)
            start = {k: f[k] for k in (*TRACE, "items", "motion_mm", "signature")}
            start["initial_flip"] = bool(f.get("initial_flip", False))
        suffix = phys.archive(src, SUFFIX)
        a = folder / f"act{j}.npz"
        tail = phys.archive(folder / f"tail{j}.npz", (*TAIL, "z_frame", "xs"))
        act = phys.archive(a, ("a", "xyz", "goal", "x"))
        m = manifest[j]
        need(filehash(a) == str(suffix["origin"]) == m["act_sha256"] and
             filehash(src) == m["suffix_sha256"] and
             int(suffix["seed"]) == int(m["suffix_seed"]), stem + ": origin")
        need(int(tail["z_frame"]) == len(tail["act"]) == row["frame"] + 20, stem)
        np.testing.assert_array_equal(tail["act"][-20:], act["a"])
        np.testing.assert_array_equal(tail["xs"][-22:], act["x"])
        np.testing.assert_array_equal(start["xyz"][-1], act["xyz"])
        np.testing.assert_array_equal(start["goals"][-1], act["goal"])
        np.testing.assert_array_equal(suffix["x"][0], act["x"][-1])
        for k in ("z_frame", "xs"):
            del tail[k]
        for k, v in {**start, **tail, **suffix}.items():
            data[f"{j}_{k}"] = v
        for k in ("reason", "progress_label", "phase"):
            data[f"{j}_old_{k}"] = labels[j][k]
    target = directory / f"{i:03d}.npz"
    tmp = target.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **data)
    tmp.replace(target)
    return i


def pack(args):
    need(args.jobs >= 1, "jobs must be positive")
    rows = [r for r in phys.metadata() if r["k"] >= 10]
    if args.indices:
        rows = [r for r in rows if r["index"] in args.indices]
        need(len(rows) == len(set(args.indices)), "only held-out indices can be packed")
    src = STAGE15 / "results"
    labels = {(int(r["index"]), int(r["j"])): r
              for r in read(src / "progress/progress_labels.csv") if int(r["h"]) == 20}
    manifest = {(int(r["index"]), int(r["j"])): r
                for r in read(src / "full/manifest.csv")}
    args.pack.mkdir(parents=True, exist_ok=True)
    tasks = [(r, args.pack, [labels[r["index"], j] for j in range(6)],
              [manifest[r["index"], j] for j in range(6)]) for r in rows]
    with ProcessPoolExecutor(max_workers=min(len(rows), args.jobs)) as pool:
        for n, i in enumerate(pool.map(pack_one, tasks), start=1):
            if n % 20 == 0 or n == len(rows):
                print(f"packed {n}/{len(rows)}, last {i}", flush=True)


def first_run(mask, length=rules.TAIL):
    """First step establishing a persistent event, or a blank for no event."""
    x = np.asarray(mask, bool)
    if len(x) < length:
        return ""
    hit = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(x, length).all(axis=1))
    return int(hit[0] + length - 1) if len(hit) else ""


def summarize(f, h, end=0):
    """Fixed-start progress at min(requested window, first task success).

    The first 20 steps use the original rules without amendment. Subsequent
    observations use exactly the same target selected at the shared start.
    Stable predicate gains take precedence over a release or switching items.
    A verified task success is absorbing and never padded with fictitious
    physics. The event times are descriptive, and do not change the label.
    """
    terminal = bool(end and end <= h)
    t = end if terminal else h
    need(h in H and t >= 20 and t < len(f["xyz"]), "bad observation window")
    row = rules.classify(f, t)
    goals = f["goals"][:t+1]
    if terminal:
        need(bool(goals[-1].all()) and end > 20, "terminal without all task goals")
        row.update(progress_label=1, category="progress", reason="terminal_success")
    elif h > 20 and row["phase"] == "close_door" and not goals[:, 0].all():
        # Preserve genuine loss of an already achieved goal. If the cup has
        # only intermittently been in the microwave, angle alone is ambiguous.
        if row["reason"] in ("closing_door", "door_closed", "opening_door"):
            row.update(progress_label=None, category="unknown", reason="cup_not_continuous")
    both = f["fingers"][:t+1].all(-1)
    lifted = (f["xyz"][:t+1, :, 2] - f["xyz"][0, :, 2]) * 1000 + f["motion_mm"]
    row.update(observed_steps=t, terminal=int(terminal),
               first_stable_contact=first_run(both.any(1)),
               first_stable_lift=first_run((both & (lifted >= 35.)).any(1)),
               first_goal_gain=first_run((goals & ~goals[0]).any(1)),
               first_goal_loss=first_run((~goals & goals[0]).any(1)))
    return row


class ScoringReplay(phys.Replay):
    """Run without cameras or inference and validate the sensor clock."""

    def __init__(self, task):
        super().__init__(task)
        self.e._update_observables = self.tap
        self.tick = 0
        self.observed = np.empty(5, np.float32)

    def tap(self, *args, **kwargs):
        self.tick += 1
        # In this setup LIBERO emits proprioception at substep 24 of 25.
        # The physical goal and contact checks use the last substep instead.
        if self.tick == 24:
            self.observed[:3] = self.d.site_xpos[self.r.eef_site_id]
            self.observed[3:] = self.d.qpos[self.r._ref_gripper_joint_pos_indexes]

    def advance(self, scene, prefix, suffix):
        self.restore(scene, prefix)
        recorded = suffix["x"][1:, [0, 1, 2, 6, 7]]
        replayed = np.empty_like(recorded)
        frames = []
        for k, u in enumerate(suffix["a"]):
            self.tick = 0
            _, reward, _, _ = self.env.step(u)
            need(self.tick == 25, "unexpected number of physics substeps")
            replayed[k] = self.observed
            state = self.features()
            terminal = int(suffix["end"]) == k + 21
            need(bool(reward) == bool(state["goals"].all()) == terminal,
                 f"success differs at step {k+21}")
            frames.append(state)
        np.testing.assert_array_equal(replayed, recorded,
                                      err_msg="scoring trajectory sensor mismatch")
        for key in TRACE:
            prefix[key] = np.concatenate((prefix[key], np.stack([r[key] for r in frames])))


SIM = None


def one_scene(job):
    path, extra, cache, signature = job
    start = time.monotonic()
    rows = []
    with np.load(path, allow_pickle=False) as data:
        scene = {k: data[k] for k in ("body_pos", "body_quat")}
        meta = {k: data[k].item() for k in META}
        i = meta["index"]
        need(SIM.task == meta["task"] and path.stem == f"{i:03d}", str(path))
        seeds = set()
        for j in range(6):
            prefix = {k: data[f"{j}_{k}"] for k in (*TAIL, *TRACE, "items",
                                                     "motion_mm", "initial_flip")}
            prefix["task"] = meta["task"]
            old = {k: str(data[f"{j}_old_{k}"]) for k in ("progress_label", "reason", "phase")}
            if extra is None:
                suffix = {k: data[f"{j}_{k}"] for k in SUFFIX}
            else:
                suffix = phys.archive(extra / f"{i:03d}_{j}.npz", SUFFIX)
                np.testing.assert_array_equal(suffix["x"][0], data[f"{j}_x"][0])
                need(str(suffix["origin"]) == str(data[f"{j}_origin"]), "prefix changed")
            end = int(suffix["end"])
            n = (end or 100) - 20
            seed = int(suffix["seed"])
            seeds.add(seed)
            need((int(suffix["i"]), int(suffix["j"]), int(suffix["b"])) ==
                 (i, j, meta["frame"]), f"metadata mismatch at {i}/{j}")
            need(1 <= n <= 80 and suffix["a"].shape == (n, 7) and
                 suffix["x"].shape == (n+1, 8) and np.isfinite(suffix["a"]).all() and
                 np.isfinite(suffix["x"]).all(), "invalid scoring trajectory")
            try:
                SIM.advance(scene, prefix, suffix)
            except Exception as exc:
                raise RuntimeError(f"failed to verify {i}/{j}, seed {seed}") from exc
            for h in H:
                result = summarize(prefix, h, end)
                if h == 20:
                    for k, expected in old.items():
                        actual = "" if result[k] is None else str(result[k])
                        need(actual == expected, f"first second mismatch at {i}/{j}, {k}")
                rows.append(dict(**meta, j=j, h=h, seed=seed, **result))
    need(len(seeds) == 1, "require paired suffix seeds across candidates")
    need(len({r["phase"] for r in rows}) == 1, "phase must be shared")
    rules.save_csv(cache / f"{signature}.csv", rows)
    print(f"scene {i:03d} verified in {time.monotonic()-start:.1f}s", flush=True)


def combine(inputs, out, expected):
    rows = [r for path in inputs for r in read(path)]
    rows.sort(key=lambda r: (int(r["index"]), int(r["j"]), int(r["h"])))
    keys = [(int(r["index"]), int(r["j"]), int(r["h"])) for r in rows]
    want = [(i, j, h) for i in sorted(expected) for j in range(6) for h in H]
    need(keys == want and keys, "incomplete or duplicated physical rows")
    out.parent.mkdir(parents=True, exist_ok=True)
    rules.save_csv(out, rows)
    for h in H:
        summary = {k: sum(r["h"] == str(h) and r["category"] == k for r in rows)
                   for k in ("progress", "stall", "regress", "unknown")}
        print(f"h={h}: {summary}", flush=True)


def inputs(args):
    files = sorted(args.pack.glob("[0-9][0-9][0-9].npz"))
    need(bool(files), "empty source pack")
    if args.indices:
        files = [f for f in files if int(f.stem) in args.indices]
        need(len(files) == len(set(args.indices)), "requested scene not packed")
    return files


def merge(args):
    combine(args.parts, args.out, {int(f.stem) for f in inputs(args)})


def replay(args):
    global SIM
    need(0 <= args.lane < args.lanes and args.jobs > 0, "invalid lane or parallelism")
    files = inputs(args)[args.lane::args.lanes]
    need(bool(files), "empty lane")
    cache = args.out.parent / ".physical-cache"
    cache.mkdir(parents=True, exist_ok=True)
    sources = [Path(s) for s in (__file__, rules.__file__, phys.__file__)]
    version = phys.flat_hash(sources)
    paths, todo = [], {t: [] for t in phys.PROBLEMS}
    for path in files:
        with np.load(path) as z:
            task = int(z["task"])
        extra = [args.extra / f"{path.stem}_{j}.npz" for j in range(6)] if args.extra else []
        signature = path.stem + "_" + version[:16] + "_" + phys.flat_hash([path] + extra)
        target = cache / (signature + ".csv")
        paths.append(target)
        if not target.is_file():
            todo[task].append((path, args.extra, cache, signature))
    for task, jobs in todo.items():
        if not jobs:
            continue
        n = min(args.jobs, len(jobs))
        print(f"task {task}: {len(jobs)} scenes, {n} workers", flush=True)
        SIM = ScoringReplay(task)
        try:
            if n == 1:
                for job in jobs:
                    one_scene(job)
            else:
                with ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("fork")) as pool:
                    list(pool.map(one_scene, jobs))
        finally:
            SIM.env.close()
            SIM = None
            gc.collect()
    combine(paths, args.out, {int(f.stem) for f in files})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    builder = sub.add_parser("pack")
    builder.add_argument("--pack", type=Path, required=True)
    builder.add_argument("--jobs", type=int, default=1)
    builder.add_argument("--indices", type=int, nargs="+")
    builder.set_defaults(run=pack)
    runner = sub.add_parser("replay")
    merger = sub.add_parser("merge")
    for op in (runner, merger):
        op.add_argument("--pack", type=Path, required=True)
        op.add_argument("--out", type=Path, required=True)
        op.add_argument("--indices", type=int, nargs="+")
    runner.add_argument("--jobs", type=int, default=1)
    runner.add_argument("--lane", type=int, default=0)
    runner.add_argument("--lanes", type=int, default=1)
    runner.add_argument("--extra", type=Path, help="alternate suffixes named NNN_j.npz")
    runner.set_defaults(run=replay)
    merger.add_argument("--parts", type=Path, nargs="+", required=True)
    merger.set_defaults(run=merge)
    args = p.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
