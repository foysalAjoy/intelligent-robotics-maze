# ---- Scene object paths ----
ROBOT_PATH = "/PioneerP3DX"
LEFT_MOTOR_PATH = "/PioneerP3DX/leftMotor"
RIGHT_MOTOR_PATH = "/PioneerP3DX/rightMotor"
CAMERA_PATH = "/PioneerP3DX/cam1"

# Pioneer P3DX built-in ultrasonic sensors (16 of them, indices 0..15).
# Their mounting pose is read from the scene at runtime in Step 7.
ULTRASONIC_PATH = "/PioneerP3DX/visible/ultrasonicSensor[{}]"
NUM_ULTRASONIC = 16

# ---- Manual driving: each key press = one short "burst" of N sim steps ----
FORWARD_STEPS = 4
TURN_STEPS = 3

# ---- Driving (wheel joint target velocities, rad/s) ----
# Turns are ARCS while still moving forward: stop-and-go driving makes the
# Pioneer's caster wheel kick the heading by ~7 deg after every turn.
FORWARD_SPEED = 3.0
TURN_FAST = 2.5    # outer wheel while turning
TURN_SLOW = -0.5   # inner wheel while turning (slightly reversed -> tight arc)

# ---- Automated / neural-network driving ----
# One decision (image -> command) every DECISION_STEPS sim steps (0.05 s each).
# The wheels are NOT stopped between decisions, so motion is continuous.
DECISION_STEPS = 2

# ---- Data / model ----
DATASET_DIR = "dataset"
CLASSES = ["forward", "left", "right"]   # order MUST match training
IMG_SIZE = 50                            # cam1 is natively 50x50; NN input is 50x50x3
MODEL_PATH = "model.h5"
LOG_PATH = "robot_log.txt"
