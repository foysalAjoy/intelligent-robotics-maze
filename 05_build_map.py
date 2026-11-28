"""Step 7: build a map of the maze offline from robot_log.txt.
Usage:
    python 05_build_map.py                     # reads robot_log.txt, writes maze_map.png
    python 05_build_map.py --log other.txt --out other.png
"""
import argparse

import matplotlib.pyplot as plt
import numpy as np

import config

GOAL = (2.00, 1.96)        # end of the maze, same as in 04_autonomous_drive.py
GOAL_RADIUS = 0.35


def load_log(path):
    mounts, rows = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("# end:"):
                print("Log footer:", line[2:].strip())
            elif line.startswith("# sensor ") and line.split()[2].isdigit():
                _, _, idx, sx, sy, syaw = line.split()
                mounts.append((float(sx), float(sy), float(syaw)))
            elif line.strip() and not line.startswith("#"):
                try:
                    row = [float(v) for v in line.split()]
                except ValueError:
                    row = None
                if row is None or len(row) != 4 + config.NUM_ULTRASONIC:
                    print("Skipping malformed log line:", line.strip()[:60])
                    continue
                rows.append(row)
    return np.array(mounts), np.array(rows)


def wall_points(mounts, rows, max_range):
    x, y, th = rows[:, 1], rows[:, 2], rows[:, 3]
    d = rows[:, 4:]
    pts = []
    for i, (sx, sy, syaw) in enumerate(mounts):
        di = d[:, i]
        ok = (di > 0) & (di < max_range)
        c, s = np.cos(th[ok]), np.sin(th[ok])
        px = x[ok] + c * sx - s * sy + di[ok] * np.cos(th[ok] + syaw)
        py = y[ok] + s * sx + c * sy + di[ok] * np.sin(th[ok] + syaw)
        pts.append(np.column_stack([px, py]))
    return np.vstack(pts) if pts else np.empty((0, 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=config.LOG_PATH)
    ap.add_argument("--out", default="maze_map.png")
    ap.add_argument("--max-range", type=float, default=0.95,
                    help="ignore readings at/after this distance (m)")
    ap.add_argument("--cell", type=float, default=0.05, help="occupancy grid cell size (m)")
    args = ap.parse_args()

    mounts, rows = load_log(args.log)
    pts = wall_points(mounts, rows, args.max_range)
    print(f"{len(rows)} log lines, {len(mounts)} sensors, {len(pts)} wall points")
    end_gap = np.hypot(rows[-1, 1] - GOAL[0], rows[-1, 2] - GOAL[1])
    if end_gap > GOAL_RADIUS:
        print(f"WARNING: the run ends {end_gap:.2f} m from the maze exit at "
              f"({rows[-1, 1]:.2f}, {rows[-1, 2]:.2f}), t = {rows[-1, 0]:.1f} s. "
              "The map only covers the part of the maze the robot drove through.")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 7))

    ax1.scatter(pts[:, 0], pts[:, 1], s=2, c="k", label="ultrasonic wall points")
    ax1.plot(rows[:, 1], rows[:, 2], "b-", lw=1.5, label="robot path")
    ax1.plot(rows[0, 1], rows[0, 2], "go", ms=10, label="start")
    ax1.plot(rows[-1, 1], rows[-1, 2], "r*", ms=15, label="end")
    ax1.set_title("Maze map from ultrasonic sensors")
    ax1.set_aspect("equal"); ax1.grid(alpha=0.3); ax1.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), fontsize=8)
    ax1.set_xlabel("x [m]"); ax1.set_ylabel("y [m]")

    # occupancy grid: number of hits per cell
    xmin, ymin = pts.min(0) - 0.2
    xmax, ymax = pts.max(0) + 0.2
    nx, ny = int((xmax - xmin) / args.cell) + 1, int((ymax - ymin) / args.cell) + 1
    grid = np.zeros((ny, nx))
    ix = ((pts[:, 0] - xmin) / args.cell).astype(int)
    iy = ((pts[:, 1] - ymin) / args.cell).astype(int)
    np.add.at(grid, (iy, ix), 1)
    ax2.imshow(np.log1p(grid), origin="lower", cmap="gray_r",
               extent=[xmin, xmax, ymin, ymax])
    ax2.plot(rows[:, 1], rows[:, 2], "b-", lw=1)
    ax2.set_title(f"Occupancy grid ({args.cell * 100:.0f} cm cells)")
    ax2.set_xlabel("x [m]"); ax2.set_ylabel("y [m]")

    plt.tight_layout()
    plt.savefig(args.out, dpi=150)
    print("Map saved to", args.out)
    plt.show()


if __name__ == "__main__":
    main()
