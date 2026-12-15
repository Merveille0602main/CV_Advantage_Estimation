"""Stage 15. Fixed, interpretable physical progress rules.

Only reads candidate-local MuJoCo traces from physics15.py. No suffixes,
scores, critic targets, future success rates, or continuation labels.
+1 = physical progress, 0 = evidence of a stall, -1 = observable regression.
An empty cell is indeterminate, including reaching without object interaction.
A phase refers to the shared start, chosen without looking at candidate j.
All displacement thresholds below are in mm. The door angle is in radians.
"""
import argparse
from collections import Counter
import csv
from pathlib import Path

import numpy as np

from physics15 import OUT, PHYSICS_VERSION, metadata

# Conservative XY alignment zones. These are diagnostics, never substitutes
# for the BDDL On, In, and Close predicates.
ALIGN_MM = {0: 45, 5: 70, 2: 70}
LIFT_MM = 20
MOVE_MM = 20
DOOR_RAD = .12
STILL_MM = 5
CLOSED_MM = 8     # full finger separation
TAIL = 3          # 150 ms at the 20 Hz simulator clock


def classify(f, h=20):
    """Do not inspect physical states beyond h, including for persistence."""
    if not (5 <= h < len(f["xyz"])):
        raise ValueError("need at least 5 observed actions for persistence checks")
    t = int(f["task"])
    def get(key):
        return f[key][:h+1]
    xyz, dest = 1000*get("xyz"), 1000*get("dest")
    ee, grip = 1000*get("ee"), 1000*get("grip")
    sides, goals, door = get("fingers"), get("goals"), get("door")
    if not all(np.isfinite(x).all() for x in (xyz, dest, ee, grip, door, f["motion_mm"])):
        raise ValueError("non-finite physical sample")
    n = xyz.shape[1]
    both = sides.all(axis=-1)
    start = goals[0]
    gained = (~start) & goals[-TAIL:].all(axis=0)
    lost = start & (~goals[-TAIL:]).all(axis=0)
    unfinished = np.flatnonzero(~start[:n])
    reach = np.linalg.norm(xyz-ee[:, None], axis=-1)
    # Fixed target at t, shared by the six candidates. A new stable task
    # predicate on either object still counts, even after switching objects.
    i = min(unfinished, key=lambda k: (not both[0, k], reach[0, k], k)) if unfinished.size else 0
    heights = xyz[:, i, 2] - xyz[0, i, 2] + f["motion_mm"][i]
    distance = np.linalg.norm((xyz-dest)[:, i, :2], axis=-1)
    lift = float(np.median(heights[-TAIL:])-heights[0])
    moved = float(distance[0]-np.median(distance[-TAIL:]))
    angle = float(np.median(door[-TAIL:])-door[0])
    gap = grip[:, 0]-grip[:, 1]
    held = both[:, i]
    kept = bool(held[-TAIL:].all())
    released = not sides[-TAIL:, i].any()
    near = np.max(distance[-TAIL:]) <= ALIGN_MM[t]
    entering = np.max(distance[-TAIL:]) <= ALIGN_MM[t]+25
    approach = float(reach[0, i] - np.median(reach[-TAIL:, i]))
    travel = np.linalg.norm(ee-ee[0], axis=-1).max()
    drift = np.linalg.norm(xyz-xyz[0], axis=-1).max()
    if t == 2 and start[0]:
        phase = "close_door"
    elif held[0] and distance[0] <= ALIGN_MM[t]:
        phase = "place"
    elif held[0] and heights[0] >= LIFT_MM:
        phase = "carry"
    elif held[0]:
        phase = "lift"
    else:
        phase = "reach_grasp"
    row = dict(phase=phase, item="microwave_door" if phase == "close_door" else str(f["items"][i]),
               goal_start="".join(map(str, start.astype(int))),
               goal_end="".join(map(str, goals[-1].astype(int))),
               held_start=int(held[0]), held_tail=int(kept), bilateral_frames=int(held[1:].sum()),
               gap_end_mm=round(float(gap[-1]), 3), lift_mm=round(lift, 3),
               height_initial_mm=round(float(heights[0]), 3),
               peak_height_mm=round(float(heights.max()), 3),
               approach_mm=round(approach, 3), closer_mm=round(moved, 3),
               dist_end_mm=round(float(distance[-1]), 3), door_change_rad=round(angle, 5))

    def label(value, reason):
        return dict(row, progress_label=value,
                    category={1:"progress", 0:"stall", -1:"regress", None:"unknown"}[value],
                    reason=reason)

    if f.get("initial_flip", False):
        return label(None, "initial_contact_boundary")
    if lost.any() and gained.any():
        return label(None, "simultaneous_gain_loss")
    if lost.any():
        return label(-1, "lost_goal")
    if gained[:n].any():
        return label(1, "placed_on_plate" if t == 0 else ("in_basket" if t == 5 else "in_microwave"))
    if t == 2 and gained[1]:
        return label(1 if start[0] else None, "door_closed" if start[0] else "door_before_cup")
    if np.any(goals[-TAIL:] != start):
        return label(None, "unsettled_goal")
    if phase == "close_door":
        if angle >= DOOR_RAD:
            return label(1, "closing_door")
        if angle <= -DOOR_RAD:
            return label(-1, "opening_door")
        if np.ptp(door) < .02 and travel <= 10:
            return label(0, "door_and_hand_stationary")
        return label(None, "door_reach_or_reposition")
    if t == 2 and angle >= DOOR_RAD:
        return label(None, "door_moved_before_cup")
    if both[:, np.arange(n) != i].any():
        return label(None, "different_object_contact")

    # Distinguish a slip from intended lowering/release at the target.
    # A near-target release may still be settling and is left unknown.
    if (released and held.any() and heights.max() >= 35
            and heights.max()-np.median(heights[-TAIL:]) >= 30
            and np.max(heights[-TAIL:]) < 15 and not entering):
        return label(-1, "dropped_away_from_goal")
    if kept:
        if moved <= -MOVE_MM and lift >= LIFT_MM:
            return label(None, "lift_away_from_target")
        if lift >= LIFT_MM:
            return label(1, "lifted")
        if moved >= MOVE_MM and heights.max() >= LIFT_MM:
            return label(1, "carried_closer")
        if near and lift <= -LIFT_MM and heights[0] >= LIFT_MM:
            return label(1, "lowered_over_target")
        if not held[0]:
            return label(1, "bilateral_grasp")
        if moved <= -MOVE_MM and heights[0] >= LIFT_MM:
            return label(-1, "carried_away")
    if (np.max(gap[-5:]) <= CLOSED_MM and not sides[-5:, i].any()
            and drift <= STILL_MM and not held.any()):
        return label(0, "closed_empty")
    if (travel <= 10 and drift <= STILL_MM and np.ptp(gap) <= STILL_MM
            and not (held != held[0]).any()):
        return label(0, "stationary")
    if entering and released and held.any():
        return label(None, "release_near_goal")
    if approach >= MOVE_MM and not held.any():
        return label(None, "approach_only")
    return label(None, "no_clear_transition")


def quantity(f, row, h=20):
    """One direction and unit per scene, fixed by pre-action physical state.

    Distinct from a task-level judgment. A zero on the contact milestone says
    only that it was not reached, not that reaching was useless or a failure.
    Compare only observed values with the same index and quantity and a gap
    of at least margin. Do not pool magnitudes across phases.
    """
    phase = row["phase"]
    t = int(f["task"])
    xyz, target = 1000*f["xyz"][:h+1], 1000*f["dest"][:h+1]
    fingers, goals = f["fingers"][:h+1], f["goals"][:h+1]
    reach = np.linalg.norm(xyz[0]-1000*f["ee"][0], axis=-1)
    if phase == "close_door":
        i = 0
        metric, margin = "closure_rad", .06
    else:
        i = list(f["items"]).index(row["item"])
        gap0 = float(1000*(f["grip"][0, 0]-f["grip"][0, 1]))
        # An already closing hand near a low object can be tested on lift.
        # With an open hand the next measurable milestone is stable contact.
        if phase == "place":
            metric, margin = "stable_goal", 1
        elif phase == "carry":
            metric, margin = "carried_mm", 10
        elif phase == "lift" or (gap0 < 60 and reach[i] < 150):
            metric, margin = "retained_lift_mm", 10
        else:
            metric, margin = "bilateral_contact", 1

    def emit(value, reason):
        return dict(phase=phase, quantity=metric,
                    value=None if value is None else round(float(value), 6),
                    margin=margin, reason=reason)

    if f.get("initial_flip", False):
        return emit(None, "initial_contact_boundary")
    if phase == "close_door":
        if not goals[:, 0].all():
            return emit(None, "cup_not_continuously_inside")
        # Microwave close predicate is qpos > -0.005. Saturate on closing.
        d = np.minimum(f["door"][:h+1], -.005)
        return emit(np.median(d[-TAIL:])-d[0], "cup_inside")
    if np.any(goals[0] & ~goals[-TAIL:].all(axis=0)):
        return emit(None, "prior_goal_disturbed")
    held = fingers[:, i].all(axis=-1)
    held_tail = held[-TAIL:].all()
    placed = goals[-TAIL:, i].all()
    unsettled = goals[-TAIL:, i].any() and not placed
    if unsettled:
        return emit(None, "unsettled_goal")
    if phase == "reach_grasp":
        candidates = np.sort(reach[~goals[0, :len(reach)]])
        if len(candidates) > 1 and candidates[1]-candidates[0] < 20:
            return emit(None, "ambiguous_start_object")
    if fingers[:, np.arange(len(reach)) != i].all(-1).any():
        return emit(None, "other_object_grasp")
    if metric == "stable_goal":
        # Near the receptacle, proximity gives no evidence about placement.
        if placed:
            return emit(1, "stable_on_or_in")
        if held_tail:
            return emit(0, "still_held_outside")
        return emit(None, "release_or_loss_unclear")
    z = xyz[:, i, 2]-xyz[0, i, 2]+f["motion_mm"][i]
    if metric == "carried_mm":
        residual = np.maximum(0, np.linalg.norm(
            (xyz-target)[:, i, :2], axis=-1)-ALIGN_MM[t])
        if placed:
            return emit(residual[0], "placed")
        if held_tail:
            return emit(residual[0]-np.median(residual[-TAIL:]), "held_during_carry")
        return emit(None, "no_reliable_hold")
    if z[0] >= LIFT_MM or z[0] < -10 or placed:
        return emit(None, "not_a_low_unplaced_object")
    if metric == "bilateral_contact":
        if held_tail:
            return emit(1, "stable_bilateral_contact")
        if not held[-TAIL:].any():
            return emit(0, "no_bilateral_contact")
        return emit(None, "intermittent_contact")
    # More height need not be better indefinitely. Compare only acquisition
    # of 35 mm of table clearance, not the height of a later transport arc.
    if held_tail:
        return emit(np.clip(np.median(z[-TAIL:]), 0., 35.)-np.clip(z[0], 0., 35.),
                    "held_lift")
    if np.max(np.abs(z[-TAIL:])) <= STILL_MM and not held[-TAIL:].any():
        return emit(-np.clip(z[0], 0., 35.), "remains_on_table")
    return emit(None, "unsupported_lift")


def save_csv(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    temp = path.with_suffix(".tmp.csv")
    with temp.open("w", newline="") as s:
        w = csv.DictWriter(s, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    temp.replace(path)


def run(source, output, horizons, indices=None, quantity_output=None):
    rows, quantities = [], []
    if output == quantity_output:
        raise ValueError("separate output paths required")
    for m in metadata():
        if indices is not None and m["index"] not in indices:
            continue
        start = None
        for j in range(6):
            with np.load(source / f"{m['index']:03d}_{j}.npz", allow_pickle=False) as data:
                f = dict(data)
            if (int(f["version"]) != PHYSICS_VERSION or int(f["j"]) != j
                    or any(f[key].item() != value for key, value in m.items())):
                raise ValueError(f"metadata mismatch {m}, candidate {j}")
            features = ("xyz", "goals", "ee", "grip", "door", "dest", "fingers")
            common = [f[name][0] for name in features]
            if start is None:
                start = common
            else:
                for a, b in zip(common, start, strict=True):
                    np.testing.assert_array_equal(a, b)
            for h in horizons:
                result = classify(f, h)
                rows.append(dict(**m, j=j, h=h, **result))
                if quantity_output:
                    quantities.append(dict(index=m["index"], j=j,
                                           **quantity(f, result, h), h=h, task=m["task"]))
    if not rows:
        raise ValueError("no labels")
    if quantities:
        shared = {(q["index"], q["h"], q["phase"], q["quantity"], q["margin"]) for q in quantities}
        if len(shared)*6 != len(quantities):
            raise ValueError("phase, quantity and margin must match within a scene")
        save_csv(quantity_output, quantities)
    save_csv(output, rows)
    for h in horizons:
        for task in (0, 5, 2):
            group = [r for r in rows if r["task"] == task and r["h"] == h]
            if group:
                print(h, task, len(group), dict(Counter(r["category"] for r in group)),
                      dict(Counter(r["reason"] for r in group)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=OUT/"physics")
    parser.add_argument("--out", type=Path, default=OUT/"progress15.csv")
    parser.add_argument("--horizons", type=int, nargs="+", default=[20])
    parser.add_argument("--quantity-out", type=Path, default=OUT/"progress_quantity15.csv")
    parser.add_argument("--indices", type=int, nargs="+")
    args = parser.parse_args()
    if (args.indices or args.horizons != [20]) and (
            args.out == OUT/"progress15.csv" or args.quantity_out == OUT/"progress_quantity15.csv"):
        parser.error("use different --out and --quantity-out for a subset or a different horizon")
    run(args.source, args.out, sorted(set(args.horizons)), args.indices, args.quantity_out)
