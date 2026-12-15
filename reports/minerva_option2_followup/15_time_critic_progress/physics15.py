"""Replay only the 20 logged actions, with no camera, policy, or continuation.

Run from the repository root via 13_credit/go.sh, passing an absolute path
for this script. All paths below are resolved against the script location.
The only use of tailJ.npz is to audit exact agreement at the 20th action.
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import argparse
import csv
import gc
import multiprocessing as mp
import hashlib
import json
import os
import time

os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1")
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "artifacts/option2_stage15"
SOURCES = {"WSL": HERE.parent / "13_credit/sets",
           "EGL5090": ROOT / "artifacts/option2_gpu_20261214/egl/sets"}
PROBLEMS = {0: "LIVING_ROOM_SCENE5*.bddl",
            5: "LIVING_ROOM_SCENE2*alphabet_soup*.bddl", 2: "KITCHEN_SCENE6*.bddl"}
PHYSICS_VERSION = 1


def metadata():
    # Deliberately ignore the confirmation field, which depends on the pilot returns.
    with (HERE.parent / "14_advantage_check/results/metadata.csv").open() as f:
        rows = [dict(**{key: int(r[key]) for key in ("index", "task", "k", "frame")},
                     **{key: r[key] for key in ("group", "backend", "event")})
                for r in csv.DictReader(f)]
    if ([r["index"] for r in rows] != list(range(300)) or
            len({(r["task"], r["group"], r["k"]) for r in rows}) != 300):
        raise ValueError("incomplete or unordered metadata")
    return rows


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def archive(p, keys):
    with np.load(p, allow_pickle=False) as z:
        return {key: z[key] for key in keys}


def flat_hash(paths):
    h = hashlib.sha256()
    for path in paths:
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


class Replay:
    def __init__(self, task):
        import mujoco
        from libero.libero.envs.env_wrapper import ControlEnv
        from libero.libero import get_libero_path

        self.mj = mujoco
        self.task = task
        problem, = (Path(get_libero_path("bddl_files")) / "libero_10").glob(PROBLEMS[task])
        self.env = ControlEnv(str(problem), use_camera_obs=False, has_renderer=False,
                              has_offscreen_renderer=False, control_freq=20, hard_reset=False)
        self.env.reset()
        e = self.e = self.env.env
        if e.has_offscreen_renderer or e.has_renderer or e.use_camera_obs:
            raise RuntimeError("expected no renderer")
        self.m, self.d = e.sim.model._model, e.sim.data._data
        self.r = e.robots[0]
        self.substeps = int(e.control_timestep / e.model_timestep)
        if self.substeps != 25 or abs(e.control_timestep - .05) > 1e-10:
            raise RuntimeError("unexpected simulation clock")
        # Observations reported to the policy are sampled on a sensor clock.
        # Our features use the actual physical state, not the camera clock.
        e._update_observables = lambda *a, **kw: None
        self.pred = e.parsed_problem["goal_state"]
        self.items = [p[1] for p in self.pred if p[0].lower() in ("in", "on")]
        self.ids = [e.obj_body_id[o] for o in self.items]
        self.targets = [p[2] for p in self.pred[:len(self.items)]]
        self.fingers = {e.sim.model.geom_name2id(name): i
                        for i, side in enumerate(("left_finger", "right_finger"))
                        for name in self.r.gripper.important_geoms[side]}
        self.bodies = {body: i for i, body in enumerate(self.ids)}
        if task == 2:
            self.hinge = e.sim.model.get_joint_qpos_addr("microwave_1_microjoint")

    def restore(self, scene, base):
        m, d, r = self.m, self.d, self.r
        m.body_pos[:], m.body_quat[:] = scene["body_pos"], scene["body_quat"]
        self.spec = int(base["z_mj_state_spec"])
        if self.spec != int(self.mj.mjtState.mjSTATE_INTEGRATION):
            raise ValueError("wrong state spec")
        self.mj.mj_setState(m, d, base["z_mujoco_state"], self.spec)
        for name in ("goal_pos", "goal_ori", "initial_ee_pos", "initial_ee_ori_mat"):
            setattr(r.controller, name, base["z_controller_" + name].copy())
        r.controller.new_update = True
        self.e.done, self.e.timestep = False, len(base["act"]) + 10
        self.e.cur_time = d.time
        # PandaGripper clips an integrator each physics tick. Reconstruct the
        # accumulator, including float rounding, before the first command.
        r.gripper.current_action = np.zeros(2)
        for u in np.r_[np.repeat(-1., 10), base["act"][:, -1]]:
            for _ in range(self.substeps):
                r.gripper.format_action(np.array([u]))
        low, high = m.actuator_ctrlrange[-2:].T
        np.testing.assert_allclose((high+low)/2 + r.gripper.current_action*(high-low)/2,
                                   d.ctrl[-2:], atol=1e-12, rtol=0)
        # Populate the derived state for t=0. Restore the integration state
        # once more as mj_forward is allowed to update solver warm starts.
        self.mj.mj_forward(m, d)
        initial = self.features()
        self.mj.mj_setState(m, d, base["z_mujoco_state"], self.spec)
        return initial

    def features(self):
        e, d = self.e, self.d
        sides = np.zeros((len(self.ids), 2), bool)
        for c in d.contact:
            g, h = int(c.geom1), int(c.geom2)
            if h in self.fingers:
                g, h = h, g
            if g in self.fingers and c.efc_address >= 0:
                i = self.bodies.get(int(self.m.geom_bodyid[h]))
                if i is not None:
                    sides[i, self.fingers[g]] = True
        dest = [d.xpos[e.obj_body_id[name]] if name in e.obj_body_id
                else d.site_xpos[e.sim.model.site_name2id(name)] for name in self.targets]
        return dict(xyz=d.xpos[self.ids].copy(), dest=np.array(dest), fingers=sides,
                    ee=d.site_xpos[self.r.eef_site_id].copy(),
                    grip=d.qpos[self.r._ref_gripper_joint_pos_indexes].copy(),
                    goals=np.array([e._eval_predicate(p) for p in self.pred], bool),
                    door=float(d.qpos[self.hinge]) if self.task == 2 else 0.)

    def replay(self, folder, scene, base, info, j):
        a = archive(folder / f"act{j}.npz", ("a", "x", "key", "b", "terminal", "goal", "xyz", "seed"))
        if (str(a["key"]) != digest(base["z_mujoco_state"]) or a["a"].shape != (20, 7)
                or int(a["b"]) != info["b"] or int(a["seed"]) != info["seed"] + 10 + j
                or int(a["terminal"]) or not np.isfinite(a["a"]).all()):
            raise ValueError(f"invalid branch {folder}/{j}")
        np.testing.assert_array_equal(a["x"][:2], base["xs"][-2:])
        frames = [self.restore(scene, base)]
        # MuJoCo's stored body_xpos/contact query after mj_step belongs to
        # the last integration substep. A fresh mj_forward evaluates the new
        # qpos (2 ms later). Keep the recorded start predicate and flag flips
        # for exclusion, without silently choosing either side of a contact.
        initial_flip = not np.array_equal(frames[0]["goals"], info["goal"])
        frames[0]["goals"] = np.asarray(info["goal"], bool)
        if initial_flip:
            print(f"initial predicate refresh flip: {folder} candidate {j}", flush=True)
        for u in a["a"]:
            self.env.step(u)
            frames.append(self.features())
        state = np.empty_like(base["z_mujoco_state"])
        self.mj.mj_getState(self.m, self.d, state, self.spec)
        tail = archive(folder / f"tail{j}.npz", ("z_mujoco_state", "act", "xs", "z_frame"))
        if int(tail["z_frame"]) != info["b"] + 20:
            raise ValueError("tail must stop at the candidate endpoint")
        np.testing.assert_array_equal(tail["act"][-20:], a["a"])
        np.testing.assert_array_equal(tail["xs"][-22:], a["x"])
        np.testing.assert_array_equal(state, tail["z_mujoco_state"])
        np.testing.assert_array_equal(frames[-1]["xyz"], a["xyz"])
        np.testing.assert_array_equal(frames[-1]["goals"], a["goal"])
        data = {key: np.stack([f[key] for f in frames]) for key in frames[0]}
        # A missing flag in early caches means the strict check passed.
        if initial_flip:
            data["initial_flip"] = True
        return data

    def scene(self, row, out):
        folder = SOURCES[row["backend"]] / str(row["task"]) / row["group"] / f"{row['k']:02d}"
        info = json.loads((folder / "info.json").read_text())
        if (info["b"], info["task"], info["event"], info["number"], info["group"]) != (
                row["frame"], row["task"], row["event"], row["k"], row["group"]):
            raise ValueError(f"inconsistent metadata {folder}")
        keys = ("act", "xs", "z_mujoco_state", "z_mj_state_spec", "z_controller_goal_pos",
                "z_controller_goal_ori", "z_controller_initial_ee_pos", "z_controller_initial_ee_ori_mat")
        scene = archive(folder / "scene.npz", ("body_pos", "body_quat", "state"))
        base = archive(folder / "start.npz", keys)
        if digest(scene["state"]) != info["scene"] or len(base["act"]) != row["frame"]:
            raise ValueError("incorrect start")
        for j in range(6):
            target = out / f"{row['index']:03d}_{j}.npz"
            sig = flat_hash([folder / s for s in ("scene.npz", "info.json", "start.npz",
                                                  f"act{j}.npz", f"tail{j}.npz")])
            if target.exists():
                with np.load(target) as z:
                    if (int(z["version"]) == PHYSICS_VERSION and str(z["signature"]) == sig
                            and z["xyz"].shape == (21, len(self.ids), 3)):
                        continue
            data = self.replay(folder, scene, base, info, j)
            temp = target.with_suffix(".tmp.npz")
            np.savez_compressed(temp, **row, j=j, **data, items=self.items, targets=self.targets,
                                motion_mm=info["motion_mm"], signature=sig, version=PHYSICS_VERSION)
            temp.replace(target)


_sim = None


def work(args):
    row, out = args
    start = time.monotonic()
    try:
        _sim.scene(row, out)
    except Exception as err:
        import traceback
        traceback.print_exc()
        print(f"replay failed {row}: {err}", flush=True)
        return row["index"]
    print(f"verified index {row['index']} in {time.monotonic() - start:.2f}s", flush=True)


def main():
    global _sim

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT / "physics")
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--indices", nargs="+", type=int)
    args = parser.parse_args()
    rows = metadata()
    if args.indices:
        rows = [rows[i] for i in sorted(set(args.indices))]
    n = min(len(rows), args.jobs)
    args.out.mkdir(exist_ok=True, parents=True)
    if n < 1:
        raise ValueError("need a positive worker count")
    failed = []
    for t in PROBLEMS:
        jobs = [(row, args.out) for row in rows if row["task"] == t]
        if not jobs:
            continue
        # On Linux share immutable, memory-intensive meshes and textures by
        # copy-on-write. Workers mutate only private simulator data/layout.
        _sim = Replay(t)
        try:
            if n == 1:
                failed.extend(map(work, jobs))
            else:
                with ProcessPoolExecutor(max_workers=n, mp_context=mp.get_context("fork")) as pool:
                    failed.extend(pool.map(work, jobs))
        finally:
            _sim.env.close()
            _sim = None
            gc.collect()
    errors = [i for i in failed if i is not None]
    if errors:
        raise RuntimeError(f"Missing exact verification for {errors}")
    print(f"Verified {6*len(rows)} candidate tails with exact integration states.")


if __name__ == "__main__":
    main()
