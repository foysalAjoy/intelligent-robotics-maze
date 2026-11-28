"""Build a clean submission zip containing only the deliverables.

Leaves out .venv, dataset/ (already zipped as dataset.zip), __MACOSX and .DS_Store.
Checks first that robot_log.txt is a complete run and that maze_map.png was built from it.

Usage:
    python make_submission.py                 # writes submission.zip
    python make_submission.py --out name.zip
"""
import argparse
import os
import sys
import zipfile

FILES = [
    "README.md",
    "requirements.txt",
    "requirements-intel-mac.txt",
    "config.py",
    "sim_utils.py",
    "01_test_connection.py",
    "02_collect_data.py",
    "02b_auto_collect.py",
    "03_train_model.ipynb",
    "04_autonomous_drive.py",
    "05_build_map.py",
    "model.h5",
    "dataset.zip",
    "robot_log.txt",
    "maze_map.png",
    "Maze.ttt",
]


def check_log(path):
    """Return a list of problems with robot_log.txt (empty list = fine)."""
    footer = None
    with open(path) as f:
        for line in f:
            if line.startswith("# end:"):
                footer = line[len("# end:"):].strip()
    if footer is None:
        return ["robot_log.txt has no '# end:' line: it was written by the old "
                "04_autonomous_drive.py, so there is no record that the run reached the exit"]
    if not footer.startswith("reached_goal"):
        return [f"robot_log.txt is not a complete run (ended: {footer})"]
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="submission.zip")
    ap.add_argument("--force", action="store_true", help="build the zip even if checks fail")
    args = ap.parse_args()

    problems = [f"missing file: {f}" for f in FILES if not os.path.exists(f)]
    if os.path.exists("robot_log.txt"):
        problems += check_log("robot_log.txt")
        if os.path.exists("maze_map.png") and \
                os.path.getmtime("maze_map.png") < os.path.getmtime("robot_log.txt"):
            problems.append("maze_map.png is older than robot_log.txt: run 05_build_map.py again")

    for p in problems:
        print("PROBLEM:", p)
    if problems and not args.force:
        sys.exit("Not building the zip. Fix the problems above, or pass --force.")

    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in FILES:
            if os.path.exists(f):
                z.write(f, os.path.join("MazeRobot", f))
    size = os.path.getsize(args.out) / 1e6
    print(f"Wrote {args.out} ({size:.1f} MB)")


if __name__ == "__main__":
    main()
