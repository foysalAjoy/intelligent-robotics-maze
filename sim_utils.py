"""Shared helpers for talking to CoppeliaSim through the ZMQ Remote API.

Reference: https://manual.coppeliarobotics.com/en/zmqRemoteApiOverview.htm
"""
import numpy as np
import cv2
from coppeliasim_zmqremoteapi_client import RemoteAPIClient

import config


def connect():
    """Connect to a running CoppeliaSim instance (default port 23000)."""
    client = RemoteAPIClient()
    sim = client.require("sim")
    return client, sim


def start_sim(sim):
    """Start the simulation in stepping (synchronous) mode."""
    sim.setStepping(True)
    sim.startSimulation()
    step(sim)


def step(sim):
    """Advance one simulation step.

    Maze.ttt auto-pauses the simulation shortly after start (sim time 0.15 s),
    after which sim.step() silently stops advancing. If paused, resume first.
    """
    if sim.getSimulationState() == sim.simulation_paused:
        sim.startSimulation()
    sim.step()


def get_handles(sim):
    """Look up the robot, motor and camera handles defined in config.py."""
    return {
        "robot": sim.getObject(config.ROBOT_PATH),
        "left": sim.getObject(config.LEFT_MOTOR_PATH),
        "right": sim.getObject(config.RIGHT_MOTOR_PATH),
        "camera": sim.getObject(config.CAMERA_PATH),
    }


def set_wheels(sim, h, left, right):
    sim.setJointTargetVelocity(h["left"], left)
    sim.setJointTargetVelocity(h["right"], right)


def command_to_wheels(cmd):
    """Map a command name to (left, right) wheel speeds."""
    if cmd == "forward":
        return config.FORWARD_SPEED, config.FORWARD_SPEED
    if cmd == "left":
        return config.TURN_SLOW, config.TURN_FAST
    if cmd == "right":
        return config.TURN_FAST, config.TURN_SLOW
    return 0.0, 0.0


def get_image(sim, camera):
    """Grab the vision sensor image as an OpenCV BGR uint8 array."""
    img_bytes, res = sim.getVisionSensorImg(camera)
    w, h = res
    img = np.frombuffer(img_bytes, dtype=np.uint8).reshape(h, w, 3)
    img = cv2.flip(img, 0)                     # CoppeliaSim images are upside down
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def preprocess(img_bgr):
    """Same preprocessing as in training: resize, BGR->RGB, scale to [0,1]."""
    img = cv2.resize(img_bgr, (config.IMG_SIZE, config.IMG_SIZE))
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img.astype(np.float32) / 255.0
