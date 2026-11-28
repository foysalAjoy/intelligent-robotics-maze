"""Steps 6-7: drive the robot through the maze with the trained neural network
and log pose + ultrasonic readings to robot_log.txt.

AI-assisted code (Claude, Anthropic)
 Usage: open Maze.ttt in CoppeliaSim (simulation stopped), then
    python 04_autonomous_drive.py
"""
import argparse
import math
import os
import time
from collections import Counter, deque

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import cv2
import numpy as np
import tensorflow as tf

import config
from sim_utils import (connect, start_sim, step, get_handles, set_wheels,
                       command_to_wheels, get_image, preprocess)

GOAL = (2.00, 1.96)        # end of the maze (end of the last corridor)
GOAL_RADIUS = 0.35
MAX_DECISIONS = 3000
STUCK_DECISIONS = 80       # no 5 cm of progress for this many decisions (8 s) = stuck


def sensor_mounts(sim, robot, sensors):
    """(x, y, yaw) of each sensor in the robot frame; yaw = beam direction (sensor z-axis)."""
    mounts = []
    for s in sensors:
        m = sim.getObjectMatrix(s, robot)      # 3x4 row-major
        mounts.append((m[3], m[7], math.atan2(m[6], m[2])))
    return mounts


def read_distance(sim, sensor):
    res = sim.readProximitySensor(sensor)
    return res[1] if res[0] > 0 else -1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=config.MODEL_PATH)
    ap.add_argument("--log", default=config.LOG_PATH)
    ap.add_argument("--smooth", type=int, default=1, help="majority vote over last N predictions")
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    model = tf.keras.models.load_model(args.model, compile=False)
    model(np.zeros((1, config.IMG_SIZE, config.IMG_SIZE, 3), np.float32))  # warm-up

    client, sim = connect()
    if sim.getSimulationState() != sim.simulation_stopped:
        sim.stopSimulation()
        while sim.getSimulationState() != sim.simulation_stopped:
            time.sleep(0.1)

    h = get_handles(sim)
    sensors = [sim.getObject(config.ULTRASONIC_PATH.format(i)) for i in range(config.NUM_ULTRASONIC)]
    mounts = sensor_mounts(sim, h["robot"], sensors)

    log = open(args.log, "w", buffering=1)     # line-buffered: nothing lost if the run dies
    log.write("# Maze robot log - driven by neural network " + os.path.basename(args.model) + "\n")
    log.write("# sensor mounts in robot frame: index x_m y_m yaw_rad\n")
    for i, (sx, sy, syaw) in enumerate(mounts):
        log.write(f"# sensor {i} {sx:.4f} {sy:.4f} {syaw:.4f}\n")
    log.write("# columns: time x y theta " + " ".join(f"d{i}" for i in range(len(sensors))) + "\n")

    start_sim(sim)
    history = deque(maxlen=max(1, args.smooth))
    counts = Counter()
    reached = False
    end_reason = "max_decisions"
    last_pos, last_progress = None, 0
    t = 0.0
    try:
        for i in range(MAX_DECISIONS):
            x, y, _ = sim.getObjectPosition(h["robot"], -1)
            theta = sim.getObjectOrientation(h["robot"], -1)[2]
            dists = [read_distance(sim, s) for s in sensors]
            t = sim.getSimulationTime()
            log.write(f"{t:.3f} {x:.4f} {y:.4f} {theta:.4f} " + " ".join(f"{d:.4f}" for d in dists) + "\n")

            if math.dist((x, y), GOAL) < GOAL_RADIUS:
                reached = True
                end_reason = "reached_goal"
                break

            if last_pos is None or math.dist(last_pos, (x, y)) > 0.05:
                last_pos, last_progress = (x, y), i
            elif i - last_progress > STUCK_DECISIONS:
                end_reason = f"stuck at ({x:.2f}, {y:.2f})"
                break

            img = get_image(sim, h["camera"])
            probs = model(preprocess(img)[None], training=False).numpy()[0]
            history.append(int(np.argmax(probs)))
            cmd = config.CLASSES[Counter(history).most_common(1)[0][0]]
            counts[cmd] += 1

            if not args.no_show:
                view = cv2.resize(img, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
                cv2.putText(view, f"{cmd}  {probs.max():.2f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
                cv2.imshow("NN driving (q = quit)", view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    end_reason = "quit by user (q)"
                    break

            set_wheels(sim, h, *command_to_wheels(cmd))
            for _ in range(config.DECISION_STEPS):
                step(sim)
    except BaseException as e:                 # includes Ctrl+C
        end_reason = f"error: {type(e).__name__}: {e}"
        raise
    finally:
        # The last line records why the run ended, so the log shows whether it is a complete run.
        log.write(f"# end: {end_reason}  sim_time={t:.2f}s\n")
        log.close()
        try:
            set_wheels(sim, h, 0.0, 0.0)
            sim.stopSimulation()
        except Exception:
            pass                               # simulator already gone
        cv2.destroyAllWindows()
        print("Run ended:", end_reason)

    print("Reached the end of the maze!" if reached else "Did NOT reach the end of the maze.")
    print("Decisions:", dict(counts), " sim time: %.1f s" % t)
    print("Log written to", args.log)


if __name__ == "__main__":
    main()
