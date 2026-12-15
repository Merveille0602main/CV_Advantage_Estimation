"""Verify the published analysis without changing it. No simulator or GPU jobs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
FOLLOW = Path("reports/minerva_option2_followup")
REPORT = ROOT / FOLLOW / "14_advantage_check"
GPU = ROOT / "artifacts/option2_gpu_20261214"


def verify(root, manifest):
    for item in manifest.read_text().splitlines():
        expected, name = item.split(maxsplit=1)
        match(root / name, expected)


def match(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Checksum mismatch: {path}")


def run(script, *args):
    subprocess.run([sys.executable, "-B", str(REPORT / "hpc" / script), *args],
                   check=True, env=dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"))


def full(work):
    """Re-evaluate all 300 scenes from their original WSL and EGL storage."""
    verify(GPU, GPU / "manifests/verified13.sha256")
    frozen = json.loads((REPORT / "method/frozen.json").read_text())
    for task, entry in frozen["tasks"].items():
        for key, checksum in entry["train"].items():
            group, index = key.split("/")
            stage = "13_credit" if task == "2" and group == "train" else "12_difficulty_survey"
            file = f"i{int(index):02d}_r00.npz"
            match(ROOT / FOLLOW / stage / group / f"{int(task):02d}" / file, checksum)
    for stage in ("artifacts", FOLLOW / "13_credit"):
        link = work / stage
        link.parent.mkdir(exist_ok=True, parents=True)
        link.symlink_to(ROOT / stage, target_is_directory=True)
    run("evaluate14.py", work)


def compare(path, original):
    if path.suffix == ".npz":
        import numpy as np
        with np.load(path, allow_pickle=False) as a, np.load(original, allow_pickle=False) as b:
            if set(a.files) != set(b.files):
                raise ValueError(f"Different array names: {original}")
            for name in a.files:
                np.testing.assert_array_equal(a[name], b[name], err_msg=f"{original}: {name}")
    elif path.suffix == ".html":
        # The frozen page was exported on Windows. Only normalize line endings.
        if path.read_text(encoding="utf-8") != original.read_text(encoding="utf-8"):
            raise ValueError(f"Recomputed page differs: {original}")
    elif path.read_bytes() != original.read_bytes():
        raise ValueError(f"Recomputed file differs: {original}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true",
                        help="Also read local raw data and recompute all tables in WSL.")
    args = parser.parse_args()
    verify(REPORT, REPORT / "SHA256SUMS")
    print("Verified the published report.", flush=True)
    with TemporaryDirectory(prefix="minerva-verify-") as tmp:
        work = Path(tmp)
        results = work / FOLLOW / REPORT.name / "results"
        results.mkdir(parents=True)
        if args.full:
            full(work)
        else:
            for path in (REPORT / "results").iterdir():
                if path.name not in {"diagnosis.csv", "signal.csv", "changed_choices.csv"}:
                    (results / path.name).write_bytes(path.read_bytes())
        run("diagnose14.py", results)
        run("explore14.py", results)
        for path in (REPORT / "results").iterdir():
            compare(results / path.name, path)
        compare(results.parent / "explore.html", REPORT / "explore.html")
    print("PASS: " + ("full evaluation" if args.full else "portable diagnostics") +
          " and interactive report match the frozen outputs.")


if __name__ == "__main__":
    main()
