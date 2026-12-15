"""Offline audit of the Stage 15 publication (Python and NumPy only).

The default mode checks the five frozen inputs, all held-out prefixes, the
candidate manifest and representative statistics. --full also runs the two
3,000-draw analyses, recomputes progress statistics and rebuilds TABLES.md
and explore.html in a temporary tree. The legacy paired-study summary,
progress labels, physical quantities and matched pairs are frozen inputs.
We do not fit models, simulate trajectories or reconstruct visual matches.

Cross-platform policy: compare metric columns with absolute tolerance 1e-10
(zero relative tolerance); require identical identifiers, counts, blanks,
headers and row order. After verification, preserve the published spelling
of these numbers in display files and normalize only text line endings.
"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
FOLLOW = Path("reports/minerva_option2_followup")
STAGE14 = FOLLOW / "14_advantage_check"
STAGE15 = FOLLOW / "15_time_critic_progress"
ATOL = 1e-10
METRICS = ("auroc", "ap", "acc", "strong", "gain", "success_gain", "prevalence",
           "matched_macro", "matched_mic", "binary_order", "ordinal_order", "quantity_order",
           "accuracy_ordinal", "accuracy_quantity", "ordinal", "quantity")
FLOAT_FIELDS = {key + suffix for key in METRICS for suffix in ("", "_lo", "_hi")}
TABLES = ("metrics.csv", "contrasts.csv", "seeds.csv", "single.csv")
CHECKS = ("success_5", "success_10", "g990_5", "g990_10", "cost90_5",
          "cost90_10", "prob", "dual", "mc", "hybrid")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def check_parallel_csv(generated, published):
    """Preserve exact categorical fields even if they happen to be numeric."""
    with generated.open(encoding="utf-8-sig", newline="") as a, \
            published.open(encoding="utf-8-sig", newline="") as b:
        left, right = csv.reader(a), csv.reader(b)
        header = next(left)
        require(header == next(right), f"Different headers in {published}")
        for line, (x, y) in enumerate(zip(left, right, strict=True), 2):
            require(len(x) == len(y) == len(header), f"Bad width at {published}:{line}")
            for col, v, w in zip(header, x, y):
                if col in FLOAT_FIELDS and v and w:
                    same = math.isclose(float(v), float(w), rel_tol=0, abs_tol=ATOL)
                else:
                    same = v == w
                require(same, f"Mismatch at {published}:{line} {col}: {v!r} vs {w!r}")


def direct_metrics(scores, utility):
    """Count comparisons directly without relying on the release rank code."""
    delta = utility - utility.mean(axis=1, keepdims=True)
    mask = np.abs(delta) >= .02
    y = delta[mask] > 0
    z = (scores - scores.mean(axis=1, keepdims=True))[mask]
    pos, neg = z[y], z[~y]
    require(len(pos) and len(neg), "Expected both positive and negative labels")
    # AUC counts half the tied comparisons. For AP all equal scores enter
    # together at a single threshold, evaluated once for every positive.
    auc = (pos[:, None] > neg).mean() + .5 * (pos[:, None] == neg).mean()
    ap = np.mean((pos >= pos[:, None]).sum(1) / (z >= pos[:, None]).sum(1))
    top = scores == scores.max(axis=1, keepdims=True)
    gain = np.mean((top * delta).sum(1) / top.sum(1))
    return dict(rows=len(y), pos=len(pos), cls_scenes=int(mask.any(1).sum()),
                auroc=auc, ap=ap, gain=gain)


def check_manifest(path, meta, ids, end):
    entries = rows(path)
    require(len(entries) == 1440, "Expected 1,440 candidate rows")
    lookup = {(int(r["index"]), int(r["j"])): r for r in entries}
    for row, scene in enumerate(ids):
        m = meta[scene]
        seed = (100000800 + 1000000 * int(m["task"]) + 10000 * int(m["k"])
                + 5000 * int(m["group"] == "event"))
        for candidate in range(6):
            r = lookup[scene, candidate]
            require(all(r[k] == m[k] for k in ("task", "group", "k", "backend", "frame"))
                    and int(r["suffix_seed"]) == seed
                    and int(r["success_at_relative_step"] or 999) == end[row, candidate]
                    and int(r["suffix_steps"]) == min(100, end[row, candidate]) - 20,
                    f"Bad candidate manifest for scene {scene}, candidate {candidate}")


def quick(root=ROOT):
    report = root / STAGE15 / "results"
    data = root / STAGE14 / "results"
    frozen = report / "frozen"
    audit = json.loads((report / "audit.json").read_text(encoding="utf-8"))
    for path in (data / "metadata.csv", data / "outcomes.npz", data / "scores_blind.npz",
                 frozen / "blind_one.npz", frozen / "blind_full.npz"):
        require(hashlib.sha256(path.read_bytes()).hexdigest() == audit["file_sha256"][path.name],
                f"Frozen input checksum mismatch: {path}")
    meta = rows(data / "metadata.csv")
    require([int(r["index"]) for r in meta] == list(range(300)), "Invalid scene index")
    ids = np.array([i for i, m in enumerate(meta) if int(m["k"]) >= 10])
    tasks = np.array([meta[i]["task"] for i in ids])
    require(len(ids) == audit["scenes"] == 240 and audit["candidates"] == 1440
            and all((tasks == t).sum() == 80 for t in ("0", "5", "2")),
            "Invalid held-out split")
    with np.load(frozen / "blind_one.npz", allow_pickle=False) as one, \
            np.load(frozen / "blind_full.npz", allow_pickle=False) as full, \
            np.load(data / "scores_blind.npz", allow_pickle=False) as old, \
            np.load(data / "outcomes.npz", allow_pickle=False) as outcomes:
        horizons = [1, 5, 10, 20, 40, 60, 100]
        for archive, hs in ((one, horizons[:4]), (full, horizons)):
            np.testing.assert_array_equal(archive["id"], ids)
            np.testing.assert_array_equal(archive["H"], hs)
        require(set(one.files) == set(full.files), "Different predictor sets")
        for key in (k for k in full.files if k.startswith("pred_")):
            a, b = one[key], full[key]
            expected = 1 if key.endswith("_qv") else len(horizons)
            require(b.shape == (3, 240, 6, expected) and np.isfinite(b).all(),
                    f"Invalid prediction tensor {key}")
            np.testing.assert_array_equal(a, b[..., :4], err_msg=key)
        for name in CHECKS:
            # Stage 14 inference ran on GPU. This is its original FP32 tolerance.
            np.testing.assert_allclose(one["pred_" + name].mean(0), old[name][ids],
                                       atol=1e-5, rtol=0, err_msg=name)
        end = full["end"]
        require(end.shape == (240, 6) and np.all((end == 999) | ((end > 20) & (end <= 100))),
                "Unexpected completion time")
        check_manifest(report / "full/manifest.csv", meta, ids, end)
        for h in horizons[3:]:
            require((end <= h).sum() == audit["seen_success"][str(h)]
                    and (end <= h).any(1).sum() == audit["seen_scenes"][str(h)],
                    f"Exposure count mismatch at {h} steps")
        utility = np.round(outcomes["cost90"][ids].mean(1), 12)
        predictions = full["pred_success_5"].mean(0)
    for mode, windows in (("one", [20]), ("full", horizons[3:])):
        table = {(r["group"], int(r["h"])): r for r in rows(report / mode / "metrics.csv")
                 if r["model"] == "success_5"}
        for h in windows:
            for group in ("all", "task_0", "task_5", "task_2"):
                keep = np.ones(len(ids), dtype=bool) if group == "all" else tasks == group[-1]
                direct = direct_metrics(predictions[keep, :, horizons.index(h)], utility[keep])
                for name, result in direct.items():
                    require(math.isclose(float(table[group, h][name]), result, rel_tol=0, abs_tol=ATOL),
                            f"TD-5 mismatch in {mode} {group} h={h} {name}")


def rebuild(root=ROOT):
    report = root / STAGE15
    with TemporaryDirectory(prefix="stage15-check-") as tmp:
        work = Path(tmp)
        release = work / STAGE15
        inputs = work / "artifacts/option2_stage15"
        inputs.mkdir(parents=True)
        for name in ("blind_one.npz", "blind_full.npz"):
            shutil.copyfile(report / "results/frozen" / name, inputs / name)
        for base, files in (
            (STAGE14 / "results", ("metadata.csv", "scores_blind.npz", "outcomes.npz", "metrics.csv")),
            (STAGE15, ("analyze15.py", "summary15.py", "visual15.py", "verify_progress15.py",
                       "paired12/summary.csv", "results/progress/progress_labels.csv",
                       "results/progress/physical_quantities.csv", "results/progress/matched_pairs.csv")),
        ):
            for name in files:
                dest = work / base / name
                dest.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(root / base / name, dest)

        def run(script, *args):
            subprocess.run([sys.executable, "-B", "-X", "utf8", str(release / script), *args],
                           cwd=work, check=True,
                           env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
                                    MKL_NUM_THREADS="1", PYTHONOPTIMIZE="0"))

        for mode in ("progress", "one", "full"):
            if mode == "progress":
                run("verify_progress15.py", "--from-records")
                names = ("metrics.csv", "coverage.csv", "per_scene.csv", "intervals.csv")
            else:
                run("analyze15.py", mode)
                names = TABLES + (("single_contrasts.csv",) if mode == "full" else ())
            for name in names:
                dest = release / "results" / mode / name
                original = report / "results" / mode / name
                check_parallel_csv(dest, original)
                # HTML embeds floats as strings. Restore the release spelling
                # only after every numeric value has passed the tolerance check.
                shutil.copyfile(original, dest)
        run("summary15.py", "full")
        run("visual15.py")
        for name in ("TABLES.md", "explore.html"):
            require((release / name).read_text(encoding="utf-8")
                    == (report / name).read_text(encoding="utf-8"),
                    f"Different generated document: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Rebuild both panels in a temporary tree")
    args = parser.parse_args()
    quick()
    print("PASS: Stage 15 frozen inputs, prefixes, 1,440 candidates and TD-5 checks.", flush=True)
    if args.full:
        rebuild()
        print("PASS: Stage 15 progress, one/full statistics, TABLES.md and explore.html.")


if __name__ == "__main__":
    main()
