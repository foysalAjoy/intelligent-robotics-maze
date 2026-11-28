"""Steps 2-4: drive the robot with the keyboard, stream the camera to Python
(OpenCV for image handling) and record (image, command) pairs into
dataset/forward|left|right.

Controls (click the "Robot camera" window first so it has keyboard focus):
    w = forward     a = left     d = right      (arrow keys also work)
    r = start / pause recording
    x = delete the last saved image (undo a bad label)
    q = quit (stops the simulation)

Hold a driving key to keep moving; release it to stop.

"""
import base64
import os
import time
import tkinter as tk

import cv2

import config
from sim_utils import connect, start_sim, step, get_handles, set_wheels, command_to_wheels, get_image

DRIVE_KEYS = {"w": "forward", "a": "left", "d": "right",
              "up": "forward", "left": "left", "right": "right"}
SCALE = 8          # 50x50 camera image shown at 400x400


def count_images():
    return {c: len(os.listdir(os.path.join(config.DATASET_DIR, c))) for c in config.CLASSES}


def drive_burst(sim, h, cmd):
    left, right = command_to_wheels(cmd)
    set_wheels(sim, h, left, right)
    steps = config.FORWARD_STEPS if cmd == "forward" else config.TURN_STEPS
    for _ in range(steps):
        step(sim)
    set_wheels(sim, h, 0.0, 0.0)


class App:
    def __init__(self, sim, h):
        self.sim, self.h = sim, h
        self.held = []                 # driving keys currently held (last = active)
        self.recording = False
        self.last_saved = None
        self.counts = count_images()
        print("Start counts:", self.counts)

        self.root = tk.Tk()
        self.root.title("Robot camera  (w/a/d drive, r record, x undo, q quit)")
        self.canvas = tk.Label(self.root)
        self.canvas.pack()
        self.status = tk.Label(self.root, font=("Helvetica", 14), anchor="w")
        self.status.pack(fill="x", padx=8, pady=4)

        self.root.bind("<KeyPress>", self.on_press)
        self.root.bind("<KeyRelease>", self.on_release)
        self.root.protocol("WM_DELETE_WINDOW", self.quit)

        # bring the window to the front and give it keyboard focus
        self.root.lift()
        self.root.attributes("-topmost", True)
        self.root.after(500, lambda: self.root.attributes("-topmost", False))
        self.root.focus_force()
        print("\n>>> Click on the 'Robot camera' window, then hold w / a / d to drive <<<\n")

    # ---------------- keyboard ----------------
    def on_press(self, event):
        k = event.keysym.lower()
        if k in DRIVE_KEYS:
            if k not in self.held:
                self.held.append(k)
        elif k == "r":
            self.recording = not self.recording
            print("Recording" if self.recording else "Paused")
        elif k == "x":
            if self.last_saved and os.path.exists(self.last_saved):
                os.remove(self.last_saved)
                print("Deleted", self.last_saved)
                self.last_saved = None
                self.counts = count_images()
        elif k == "q":
            self.quit()

    def on_release(self, event):
        k = event.keysym.lower()
        if k in self.held:
            self.held.remove(k)

    # ---------------- main loop ----------------
    def show(self, img, cmd):
        view = cv2.resize(img, None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
        ok, png = cv2.imencode(".png", view)
        self.photo = tk.PhotoImage(data=base64.b64encode(png.tobytes()))
        self.canvas.configure(image=self.photo)
        rec = "● REC" if self.recording else "PAUSED (r to record)"
        counts = "  ".join(f"{c}: {n}" for c, n in self.counts.items())
        self.status.configure(text=f"{rec}   |   {cmd or '-'}   |   {counts}",
                              fg="red" if self.recording else "black")

    def loop(self):
        img = get_image(self.sim, self.h["camera"])
        cmd = DRIVE_KEYS[self.held[-1]] if self.held else None
        self.show(img, cmd)
        if cmd:
            if self.recording:
                name = f"{cmd}_{time.time_ns()}.png"
                self.last_saved = os.path.join(config.DATASET_DIR, cmd, name)
                cv2.imwrite(self.last_saved, img)
                self.counts[cmd] += 1
            drive_burst(self.sim, self.h, cmd)
        self.root.after(10, self.loop)

    def quit(self):
        self.root.quit()

    def run(self):
        self.root.after(10, self.loop)
        self.root.mainloop()
        self.root.destroy()


def main():
    for c in config.CLASSES:
        os.makedirs(os.path.join(config.DATASET_DIR, c), exist_ok=True)

    client, sim = connect()
    h = get_handles(sim)
    start_sim(sim)
    try:
        App(sim, h).run()
    finally:
        set_wheels(sim, h, 0.0, 0.0)
        sim.stopSimulation()
        print("Final counts:", count_images())


if __name__ == "__main__":
    main()
