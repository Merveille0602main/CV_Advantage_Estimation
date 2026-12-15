"""Audit the immutable WSL and EGL stage-13 samples without importing a simulator.

Source hpc/env5090.sh. Run python -B hpc/audit13_join.py --base-only after
the pilot and omit --base-only after confirmation. No predictions or outcome
values are exported. A failed audit exits nonzero and invalidates stale status.
"""
import argparse
import csv
import hashlib
import json
import os
import pickletools
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


TASKS = (0, 5, 2)
GROUPS = ("ordinary", "event")
INTENTS = ("close", "lift", "release", "next", "recovery")
ORDINARY = (35, 65, 95, 135, 175)
FALLBACK = (55, 90, 120, 165, 175)
DEADLINE = (100, 165, 200, 285, 295)
RECOVERY = {"no_lift", "dropped_before_goal", "release_missed"}
BASE = tuple(range(8))
EXTRA = (*range(8, 16), *range(32, 64))
HORIZON = 520
WIDTH = 20


class AuditError(Exception):
    pass


def check(condition, message):
    if not condition:
        raise AuditError(message)


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def digest(array):
    # survey.digest is used by both replay12.collect and six.init.
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def publish(path, data):
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def official_states(root, survey, wsl, task):
    """Read the archive's plain float64 payload, never execute pickle opcodes."""
    suite, _, language, horizon = read(survey / "catalog.json")[str(task)]
    check(suite == "libero_10" and horizon == HORIZON, "task catalog")
    suffix = "_".join(language.split()) + ".pruned_init"
    files = root / "runtime/libero/hf-libero-0.1.4/libero/libero/init_files" / suite
    matches = list(files.glob("*_" + suffix))
    check(len(matches) == 1, "official LIBERO archive")
    with zipfile.ZipFile(matches[0]) as z:
        member, = (n for n in z.namelist() if n.endswith("/data.pkl"))
        ops = list(pickletools.genops(z.read(member)))
    strings = [v for op, v, _ in ops if op.name == "BINUNICODE"]
    check("f8" in strings and "<" in strings and "latin1" in strings, "array encoding")
    payload, = (v.encode("latin1") for v in strings if len(v) > 1000)
    arr = np.frombuffer(payload, dtype="<f8").reshape(50, -1)
    hashes = [digest(row) for row in arr]
    check(len(set(hashes)) == 50 and np.isfinite(arr).all(), "official state table")
    # The split, file names and task 2 exception follow protocol.py / learner.src.
    training = set()
    for n, i in enumerate(np.random.default_rng(20261212).permutation(50)[:30]):
        role = "screen" if n < 10 else "train"
        source = wsl if task == 2 and role == "train" else survey
        with np.load(source / role / f"{task:02d}/i{i:02d}_r00.npz", allow_pickle=False) as z:
            check((int(z["task"]), int(z["init"]), int(z["rep"])) == (task, i, 0),
                  "training metadata")
            check(str(z["init_hash"]) == hashes[i], "training hash vs official state")
        training.add(hashes[i])
    check(len(training) == 30, "training split cardinality")
    return training, set(hashes), arr.shape[1]


def plan_rows(plan, key, count):
    rows = {tuple(q) for q in plan[key]}
    check(len(plan[key]) == len(rows) == count, key + " plan cardinality")
    return rows


def folder(stage, key):
    t, g, k = key
    return stage / "sets" / str(t) / g / f"{k:02d}"


def validate_event(t, g, k, b, tag):
    s = k % 5
    if g == "ordinary":
        check(tag == "ordinary" and b == ORDINARY[s], "ordinary anchor schedule")
    elif tag == "scheduled_fallback":
        check(b == FALLBACK[s], "backup anchor schedule")
    else:
        tags = ({"pre_close"}, {"initial_lift"}, {"pre_release"},
                {"cup_placed_pre_door" if t == 2 else "next_close"},
                RECOVERY | {"next_attempt"})
        check(12 <= b <= DEADLINE[s] and tag in tags[s], "event phase alignment")


def history(file, frame):
    with np.load(file, allow_pickle=False) as z:
        check(int(z["z_frame"]) == frame, "snapshot frame")
        x, a, c, state = (z[name] for name in ("xs", "act", "ctx", "z_mujoco_state"))
    check(x.shape == (frame+1, 8) and a.shape == (frame, 7) and c.shape == (frame, 96),
          "snapshot history shape")
    check(all(np.isfinite(v).all() for v in (x, a, c, state)), "snapshot finite")
    return x, a, c, digest(state)


def candidates(d, b, seed):
    px, pa, pc, split_hash = history(d / "start.npz", b)
    common = None
    terminal = []
    distinct = set()
    for j in range(6):
        with np.load(d / f"act{j}.npz", allow_pickle=False) as z:
            x, c, a = (z[v] for v in ("x", "c", "a"))
            check(int(z["b"]) == b and int(z["seed"]) == seed+10+j, "candidate seed or anchor")
            check(str(z["key"]) == split_hash, "common physics checkpoint")
            end = int(z["terminal"])
        n = len(a)
        check(end in (0, 1) and 1 <= n <= WIDTH and (end or n == WIDTH),
              "candidate length and termination")
        check(x.shape == (n+2, 8) and c.shape == (n+2, 96) and a.shape == (n, 7),
              "candidate shape")
        check(all(np.isfinite(v).all() for v in (x, c, a)), "candidate finite")
        # The first two rows refer to b-1 and b. The saved prefix context ends
        # at b-1 because the observer hook runs just before selecting an action.
        check(np.array_equal(x[:2], px[-2:]) and np.array_equal(c[0], pc[-1]),
              "history before decision")
        if common is None:
            common = c[:2]
        check(np.array_equal(c[:2], common), "common encoder observations")
        tail = d / f"tail{j}.npz"
        if end:
            check(not tail.exists() and np.count_nonzero(c[-1]) == 0, "terminal padding")
        else:
            tx, ta, tc, _ = history(tail, b+n)
            check(np.array_equal(tx[:b+1], px) and np.array_equal(ta[:b], pa)
                  and np.array_equal(tc[:b], pc), "tail prefix mismatch")
            check(np.array_equal(tx[b-1:], x) and np.array_equal(ta[b:], a)
                  and np.array_equal(tc[b-1:], c[:-1]), "tail fragment mismatch")
        # Endpoints that require bootstrap, including the final extra encoder
        # call on nonterminal branches, cannot use the terminal padding vector.
        for h in (0, 1, 5, 10, 20):
            if not end or h < n:
                check(b+h < HORIZON and np.any(c[h+1]), "missing bootstrap context")
        distinct.add(digest(a))
        terminal.append(b+n if end else None)
    return terminal, len(distinct)


def paired_records(d, row, seed, terminal, repeats, base_only):
    """Check outcomes in memory only. Never surface their values, even on error."""
    expected = set()
    for r in repeats:
        name = f"r{r:03d}.json"
        expected.add(name)
        z = read(d / name)
        check((z["task"], z["kind"], z["index"], z["scene"], z["b"], z["r"], z["seed"])
              == (row["task"], row["group"], row["k"], row["scene"], row["frame"], r,
                  seed+100+r), "repeat identity or paired seed")
        check(len(z["T"]) == len(z["ok"]) == 6, "repeat candidate count")
        for j, end in enumerate(terminal):
            t, ok = z["T"][j], z["ok"][j]
            check(type(t) is int and ok in (0, 1) and (ok or t == HORIZON),
                  "invalid terminal record")
            path = d / f"seg{r:03d}_{j}.json"
            if end is not None:
                check(t == end and ok == 1 and not path.exists(), "early fragment alignment")
                continue
            check(row["frame"]+WIDTH < t <= HORIZON, "suffix timestamp")
            v = read(path)
            check((v["T"], v["ok"], v["seed"]) == (t, ok, z["seed"]),
                  "independent continuation record mismatch")
            expected.add(path.name)
    if not base_only:
        found = {f.name for f in d.iterdir() if f.suffix == ".json"
                 and f.name.startswith(("r", "seg"))}
        check(found == expected, "unexpected repeat or segment file")


def audit(root, base_only, state):
    follow = root / "project/reports/minerva_option2_followup"
    wsl, survey = follow / "13_credit", follow / "12_difficulty_survey"
    plan = read(root / "manifests/plan.json")
    check(plan["stage"] == "egl/13_credit", "unknown EGL root")
    egl = root / plan["stage"]
    frozen = plan_rows(plan, "frozen_wsl", 136)
    base = plan_rows(plan, "base", 164)
    all_ids = {(t, g, k) for t in TASKS for g in GROUPS for k in range(50)}
    check(not base & frozen and base | frozen == all_ids, "source partition")
    reset = plan_rows(plan, "restart_from_layout", 6)
    check(reset <= base, "layout restart cohort")
    confirm = set() if base_only else plan_rows(plan, "confirm", 12)
    if not base_only:
        check(confirm <= base and all(sum(q[:2] == (t, g) for q in confirm) == 2
                                      for t in TASKS for g in GROUPS), "confirmation strata")
    out = root / "analysis13"
    if (out / "priority.json").exists() and not base_only:
        priority = read(out / "priority.json")
        check(len(priority) == 12 and {(v["t"], v["kind"], v["k"]) for v in priority}
              == confirm, "priority identities")
    sources = {}
    if (out / "sources.json").exists():
        raw = read(out / "sources.json")
        sources = {(v["t"], v["group"], v["k"]): v for v in raw}
        check(len(raw) == 300 and set(sources) == all_ids, "source view partition")
    official = {t: official_states(root, survey, wsl, t) for t in TASKS}
    seen = set()
    streams = set()
    rows, strata = [], defaultdict(Counter)
    events, phases, counts = Counter(), Counter(), Counter()
    for key in sorted(all_ids):
        t, g, k = key
        state["checking"] = list(key)
        backend = "WSL" if key in frozen else "EGL5090"
        d = folder(wsl if key in frozen else egl, key)
        seed = 100000000 + 1000000*t + 10000*k + 5000*GROUPS.index(g)
        repeats = BASE + EXTRA if key in confirm else BASE
        offsets = (0, 1, *range(10, 16), *(100+j for j in repeats))
        for offset in offsets:
            check(seed+offset not in streams, "overlapping scene, candidate or suffix seed")
            streams.add(seed+offset)
        if key in reset:
            check((folder(wsl, key) / "scene.npz").read_bytes() == (d / "scene.npz").read_bytes(),
                  "layout changed after restart")
        train, bank, size = official[t]
        with np.load(d / "scene.npz", allow_pickle=False) as data:
            check(int(data["seed"]) == seed, "initialization seed")
            initial = data["state"]
            check(initial.dtype == np.dtype("<f8") and initial.shape == (size,)
                  and np.isfinite(initial).all(), "initial state format")
            pos, quat = data["body_pos"], data["body_quat"]
            check(pos.ndim == 2 and pos.shape[1] == 3 and quat.shape == (len(pos), 4)
                  and np.isfinite(pos).all() and np.isfinite(quat).all(), "fixture geometry")
        scene = digest(initial)
        check(scene not in train, "official training overlap")
        check(scene not in bank, "other official state overlap")
        check((t, scene) not in seen, "repeated evaluation layout within task")
        seen.add((t, scene))
        early = (d / "early.json").exists()
        if sources:
            source = sources[key]
            check(source["backend"] == backend and source["early"] == early, "source view metadata")
            if not early:
                check(folder(out, key).resolve() == d.resolve(), "source view location")
        intent = "ordinary" if g == "ordinary" else INTENTS[k % 5]
        row = dict(task=t, group=g, k=k, backend=backend, scene=scene, intent=intent,
                   frame="", event="no_decision", early=int(early), repeats=0,
                   distinct_candidates=0, layout_restart=int(key in reset))
        tags = Counter(planned=1, early=int(early), layout_restarts=int(key in reset))
        if early:
            e = read(d / "early.json")
            limit = (ORDINARY if g == "ordinary" else FALLBACK)[k % 5]
            check((e["task"], e["group"], e["k"]) == key and 0 < e["step"] <= limit
                  and key not in confirm, "invalid early decision accounting")
            check(not any(v.name.startswith(("info.", "start.", "act", "tail", "seg", "r0"))
                          for v in d.iterdir()), "early sample carries a fragment")
        else:
            m = read(d / "info.json")
            check((m["task"], m["group"], m["number"], m["scene"], m["seed"], m["intent"])
                  == (t, g, k, scene, seed, intent), "decision identity")
            b, tag = m["b"], m["event"]
            validate_event(t, g, k, b, tag)
            terminal, distinct = candidates(d, b, seed)
            row.update(frame=b, event=tag, repeats=len(repeats), distinct_candidates=distinct)
            paired_records(d, row, seed, terminal, repeats, base_only)
            nterm = sum(v is not None for v in terminal)
            tags.update(decisions=1, candidates=6, repeats=len(repeats),
                        candidate_records=6*len(repeats), suffix_records=(6-nterm)*len(repeats),
                        confirmation_scenes=int(key in confirm),
                        duplicate_action_scenes=int(distinct < 6),
                        terminal_within_20=nterm, any_terminal_within_20=int(nterm > 0),
                        recovery_trigger=int(tag in RECOVERY), next_attempt=int(tag == "next_attempt"),
                        scheduled_fallback=int(tag == "scheduled_fallback"))
        counts.update(tags)
        strata[f"{t}/{g}/{backend}"].update(tags)
        phases[f"{t}/{g}/{k%5}"] += 1
        events[f"{t}/{row['event']}"] += 1
        rows.append(row)
    state.pop("checking", None)
    check(len(phases) == 30 and set(phases.values()) == {10}, "phase balance")
    check(counts["repeats"] == 8*counts["decisions"]+40*len(confirm), "repeat coverage")
    state.update(counts=dict(counts), strata=dict(strata), scheduled_phases=dict(phases),
                 event_coverage=dict(events), joined_view_checked=bool(sources),
                 layout_hash="SHA256 of C-contiguous pre-settle flattened state, little-endian float64",
                 layout_scope="Exact state only. Static fixture arrays checked separately for shape and finiteness.",
                 per_task_official_states=50, per_task_training_states=30,
                 train_test_exact_overlap=0, within_task_duplicate_states=0,
                 recovery_triggers=sorted(RECOVERY),
                 repeat_seed_rule="scene seed + 100 + repeat, shared by all six choices",
                 distinct_seed_slots=len(streams))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-only", action="store_true")
    args = parser.parse_args()
    root = Path(os.environ["VLA_ROOT"])
    out = root / "analysis13"
    out.mkdir(exist_ok=True)
    report = out / "integrity.json"
    state = dict(status="RUNNING", mode="base" if args.base_only else "base_plus_confirmation")
    publish(report, state)
    try:
        rows = audit(root, args.base_only, state)
        tmp = out / f"scene_audit.{os.getpid()}.tmp"
        with tmp.open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(out / "scene_audit.csv")
        state.update(status="PASS", scene_csv_sha256=hashlib.sha256(
            (out / "scene_audit.csv").read_bytes()).hexdigest())
    except Exception as exc:
        # Keep failures useful without leaking an outcome or an array dump.
        state.update(status="FAIL", error=str(exc) if isinstance(exc, AuditError)
                     else type(exc).__name__)
        publish(report, state)
        raise SystemExit(f"AUDIT13_FAIL {state.get('checking', 'setup')} {state['error']}") from None
    publish(report, state)
    print("AUDIT13_PASS", state["mode"], "scenes", len(rows),
          "decisions", state["counts"]["decisions"], "repeats", state["counts"]["repeats"])


if __name__ == "__main__":
    main()
