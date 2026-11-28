# Maze Robot: Vision-Based Navigation and Ultrasonic Mapping

Design Project Individual: Intelligent Robotics for Inspection (University of Aberdeen).

A Pioneer P3DX robot in CoppeliaSim (`Maze.ttt`) is driven through a maze by a CNN that maps the
50×50 camera image to **forward / left / right**. Its 16 built-in ultrasonic sensors are logged
during the run, and the log is turned into a map of the maze offline.

## Files and deliverables

| Deliverable | File |
|---|---|
| Keyboard control + camera stream, images saved to `forward/` (w), `left/` (a), `right/` (d) | `02_collect_data.py` |
| Dataset of images in the 3 folders | `dataset.zip` |
| Colab training notebook | `03_train_model.ipynb` |
| Trained neural network | `model.h5` |
| Neural-network navigation code | `04_autonomous_drive.py` |
| Robot pose + ultrasonic readings over time (NN driving) | `robot_log.txt` |
| Code that builds the maze map from the log | `05_build_map.py` (output: `maze_map.png`) |

Supporting files:
- `config.py`: scene object names, speeds, image size and file paths.
- `sim_utils.py`: shared helpers for connection, camera, motors and preprocessing.
- `01_test_connection.py`: tests the Python ↔ CoppeliaSim link and lists the scene objects.
- `02b_auto_collect.py`: automated data collection with an expert driver.

`02_collect_data.py` and `04_autonomous_drive.py` import `config.py` and `sim_utils.py`, so
those two files must stay in the same folder.

## Setup

1. Install **CoppeliaSim Edu** (4.10 was used) and **Python 3.11–3.13**.
2. Open a terminal in this folder and create the environment:

**macOS**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On an **Intel Mac**, TensorFlow 2.21 is not available. Use `requirements-intel-mac.txt` instead
(TensorFlow 2.16.2, Python 3.11 or 3.12):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements-intel-mac.txt
```

**Windows (PowerShell)**
```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1      # if blocked: Set-ExecutionPolicy -Scope Process Bypass
pip install -r requirements.txt
```

## Running

Before every script, open `Maze.ttt` in CoppeliaSim and **leave the simulation stopped**. The
scripts start and stop the simulation themselves through the ZMQ Remote API (port 23000).
Run every command from this folder, with the environment activated. On Windows, type `python`
where these commands use `python`, and on macOS `python` also works once the venv is active.

```bash
python 01_test_connection.py   # check the link; prints the scene objects
python 02_collect_data.py      # manual driving + recording (click the camera window first)
python 04_autonomous_drive.py  # NN drives the maze, writes robot_log.txt
python 05_build_map.py         # reads robot_log.txt, shows and saves maze_map.png
python make_submission.py      # checks the log is a complete run, writes submission.zip
```

The last line of `robot_log.txt` (`# end: ...`) records why the run ended: `reached_goal`,
`stuck`, `quit by user (q)`, `max_decisions` or an error. `make_submission.py` refuses to build
the zip unless the run reached the exit and `maze_map.png` is newer than the log.

Keyboard controls in `02_collect_data.py`:

| Key | Action |
|---|---|
| `w` / `a` / `d` | forward / left / right |
| `r` | recording on/off |
| `x` | delete the last saved image |
| `q` | quit |

## How the dataset was produced

Driving the maze by hand gave inconsistent labels, so the dataset was produced with
`02b_auto_collect.py`, an automated expert driver. It reads the true robot pose from the simulator,
follows the corridor centre-line of `Maze.ttt`, and labels each camera frame with the same three
commands as the keyboard tool. Small random steering perturbations add recovery examples.

The expert starts each turn about 0.5 m before a corner, while the opening in the side wall is still
visible to the camera. When it turned only at the corner itself, the camera showed nothing but the
wall ahead, so left-turn and right-turn frames looked identical and the network made U-turns.

The network itself receives only the camera image.

## Log format (`robot_log.txt`)

The header lines start with `#` and give each sensor's mounting pose in the robot frame
(`x y yaw`). Each data line is:

```
time  x  y  theta  d0 ... d15
```

- The final line `# end: <reason>  sim_time=<s>` says how the run finished.
- `x`, `y` are in metres and `theta` in radians, all in the world frame.
- `d_i` is the distance in metres measured by ultrasonic sensor `i`. A value of `-1` means nothing
  was detected.

## Attribution

Some of code was written with AI assistance (Claude, Anthropic). CoppeliaSim ZMQ Remote API:
https://manual.coppeliarobotics.com/en/zmqRemoteApiOverview.htm. DAgger (optional mode in
`02b_auto_collect.py`): Ross et al., 2011.
