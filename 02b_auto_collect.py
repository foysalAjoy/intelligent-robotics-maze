"""Steps 3-4 (automated): an "expert driver" drives the robot through the maze
and records camera images labelled with the expert's command into
dataset/forward|left|right - the same format as the keyboard tool
(02_collect_data.py), where w=forward, a=left, d=right.

AI-assisted code (Claude, Anthropic)
"""
import argparse
import math
import os
import random
import time

import cv2

import config
from sim_utils import (connect, start_sim, step, get_handles, set_wheels,
                       command_to_wheels, get_image)

# Corridor centre-line of Maze.ttt (x, y) in metres, start -> end of maze.
WAYPOINTS = [
    (-1.97, -1.99), (1.95, -1.99),
    (1.95, -0.99), (-1.99, -0.99),
    (-1.99, 0.01), (2.00, 0.01),
    (2.00, 0.99), (-1.96, 0.99),
    (-1.96, 1.96), (2.00, 1.96),
]
LOOKAHEAD = 0.5            # m, pure-pursuit look-ahead distance
SEGMENT_SWITCH = 0.12      # m, switch to next segment this close to its end
TURN_THRESH = math.radians(8)
NOISE_PROB = 0.04          # chance per decision to start a perturbation
NOISE_LEN = (2, 4)         # perturbation length (decisions)
STUCK_DECISIONS = 40       # no progress for this many decisions (4 s) = stuck
MAX_DECISIONS = 2500       # safety limit per episode
TAKEOVER_AFTER = 3         # DAgger: consecutive disagreements before expert takes over
EXPERT_MIX = 0.5           # DAgger: chance the expert (not the NN) acts at each decision
TAKEOVER_LEN = 12          # DAgger: decisions the expert keeps control


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _seg_geom(k):
    (ax, ay), (bx, by) = WAYPOINTS[k], WAYPOINTS[k + 1]
    L = math.hypot(bx - ax, by - ay)
    return ax, ay, (bx - ax) / L, (by - ay) / L, L


def _seg_dist(k, x, y):
    """Distance from (x, y) to segment k and the progress s along it."""
    ax, ay, ux, uy, L = _seg_geom(k)
    s = min(max((x - ax) * ux + (y - ay) * uy, 0.0), L)
    return math.hypot(x - (ax + ux * s), y - (ay + uy * s)), s


class Expert:
    """Pure-pursuit follower of the WAYPOINTS polyline.

    The look-ahead point is measured ALONG THE PATH and continues around
    corners, so the expert starts turning ~LOOKAHEAD before a corner - at a
    moment when the opening in the side wall is still visible to the camera.
    (Turning only at the corner itself gives images where left and right
    turns look identical: just a wall ahead.)
    """

    def __init__(self):
        self.seg = 0

    def done(self):
        return self.seg >= len(WAYPOINTS) - 1

    def action(self, x, y, yaw):
        # move on to the next segment once the robot is closer to it
        while self.seg < len(WAYPOINTS) - 2:
            if _seg_dist(self.seg + 1, x, y)[0] < _seg_dist(self.seg, x, y)[0]:
                self.seg += 1
            else:
                break
        _, s = _seg_dist(self.seg, x, y)
        L = _seg_geom(self.seg)[4]
        if self.seg == len(WAYPOINTS) - 2 and L - s < SEGMENT_SWITCH:
            self.seg += 1
            return None                                  # end of the maze

        # walk LOOKAHEAD metres along the path from the projection point
        k, remaining = self.seg, LOOKAHEAD + s
        while True:
            ax, ay, ux, uy, L = _seg_geom(k)
            if remaining <= L or k == len(WAYPOINTS) - 2:
                t = min(remaining, L)
                tx, ty = ax + ux * t, ay + uy * t
                break
            remaining -= L
            k += 1

        err = wrap(math.atan2(ty - y, tx - x) - yaw)
        if err > TURN_THRESH:
            return "left"
        if err < -TURN_THRESH:
            return "right"
        return "forward"


def execute(sim, h, cmd):
    # continuous driving: set wheel speeds and keep moving (no stop)
    set_wheels(sim, h, *command_to_wheels(cmd))
    for _ in range(config.DECISION_STEPS):
        step(sim)


def wait_stopped(sim):
    while sim.getSimulationState() != sim.simulation_stopped:
        time.sleep(0.1)


def run_episode(sim, ep, show, out_dir, run_id, noise_prob, policy=None):
    h = get_handles(sim)
    start_sim(sim)
    expert = Expert()
    counts = {c: 0 for c in config.CLASSES}
    noise_left = 0
    last_progress, last_pos = 0, None
    saved = []                 # (decision index, path, label) of images saved this episode
    disagree, takeover = 0, 0

    for i in range(MAX_DECISIONS):
        x, y, _ = sim.getObjectPosition(h["robot"], -1)
        yaw = sim.getObjectOrientation(h["robot"], -1)[2]
        label = expert.action(x, y, yaw)
        if label is None:
            print(f"  episode {ep}: reached the end of the maze")
            break

        img = get_image(sim, h["camera"])
        name = f"{run_id}_ep{ep:02d}_{i:05d}.png"
        path = os.path.join(out_dir, label, name)
        cv2.imwrite(path, img)
        saved.append((i, path, label))
        counts[label] += 1

        if show:
            view = cv2.resize(img, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)
            cv2.putText(view, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                        (0, 0, 255) if noise_left else (0, 255, 0), 2)
            cv2.imshow("auto collect", view)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                raise KeyboardInterrupt

        # choose what to actually do: expert action, or a random perturbation
        if noise_left == 0 and random.random() < noise_prob:
            noise_left = random.randint(*NOISE_LEN)
            noise_cmd = random.choice(["left", "right"])
        if noise_left > 0:
            noise_left -= 1
            execute(sim, h, noise_cmd)
        elif policy is not None and takeover == 0:
            nn_cmd = policy(img)
            disagree = disagree + 1 if nn_cmd != label else 0
            if disagree >= TAKEOVER_AFTER:
                takeover, disagree = TAKEOVER_LEN, 0
            execute(sim, h, label if random.random() < EXPERT_MIX else nn_cmd)
        else:
            takeover = max(0, takeover - 1)
            execute(sim, h, label)

        # stuck detection (e.g. pushed into a wall by noise)
        if last_pos is None or math.dist(last_pos, (x, y)) > 0.05:
            last_pos, last_progress = (x, y), i
        elif i - last_progress > STUCK_DECISIONS:
            # the images recorded while stuck are useless -> delete them
            junk = [s for s in saved if s[0] > last_progress]
            for _, path, label in junk:
                os.remove(path)
                counts[label] -= 1
            print(f"  episode {ep}: stuck at ({x:.2f}, {y:.2f}), segment {expert.seg}; "
                  f"removed {len(junk)} images, ending episode early")
            break
    else:
        print(f"  episode {ep}: hit MAX_DECISIONS")

    sim.stopSimulation()
    wait_stopped(sim)
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=config.DATASET_DIR, help="dataset folder")
    ap.add_argument("--noise", type=float, default=NOISE_PROB, help="perturbation probability")
    ap.add_argument("--no-show", action="store_true", help="do not open a preview window")
    ap.add_argument("--policy", help="DAgger: let this .h5 model drive (expert still labels)")
    args = ap.parse_args()

    policy = None
    if args.policy:
        import numpy as np
        import tensorflow as tf
        from sim_utils import preprocess
        model = tf.keras.models.load_model(args.policy, compile=False)

        def policy(img):
            probs = model(preprocess(img)[None], training=False).numpy()[0]
            return config.CLASSES[int(np.argmax(probs))]

    random.seed(args.seed)
    run_id = time.strftime("%Y%m%d-%H%M%S") + ("_dagger" if args.policy else "")
    for c in config.CLASSES:
        os.makedirs(os.path.join(args.out, c), exist_ok=True)

    client, sim = connect()
    if sim.getSimulationState() != sim.simulation_stopped:
        sim.stopSimulation()
        wait_stopped(sim)

    total = {c: 0 for c in config.CLASSES}
    try:
        for ep in range(args.episodes):
            t0 = time.time()
            counts = run_episode(sim, ep, not args.no_show, args.out, run_id, args.noise, policy)
            for c in counts:
                total[c] += counts[c]
            print(f"episode {ep}: {counts}  ({time.time() - t0:.0f}s)")
    finally:
        if sim.getSimulationState() != sim.simulation_stopped:
            sim.stopSimulation()
        cv2.destroyAllWindows()
    print("Images saved this run:", total)


if __name__ == "__main__":
    main()
