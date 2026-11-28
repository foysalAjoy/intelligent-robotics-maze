"""Step 1: test the Python <-> CoppeliaSim connection and list the scene.
Usage: open Maze.ttt in CoppeliaSim, then run
    python 01_test_connection.py
Copy the robot / motor / camera paths it prints into config.py.
"""
from sim_utils import connect

TYPE_NAMES = {
    "sceneobject_shape": "shape",
    "sceneobject_joint": "JOINT (motor?)",
    "sceneobject_visionsensor": "VISION SENSOR (camera)",
    "sceneobject_proximitysensor": "PROXIMITY SENSOR",
    "sceneobject_dummy": "dummy",
    "sceneobject_camera": "view camera",
    "sceneobject_light": "light",
    "sceneobject_forcesensor": "force sensor",
}


def main():
    client, sim = connect()
    print("Connected to CoppeliaSim, version:", sim.getInt32Param(sim.intparam_program_full_version))

    type_lookup = {}
    for const, label in TYPE_NAMES.items():
        try:
            type_lookup[getattr(sim, const)] = label
        except Exception:
            pass

    handles = sim.getObjectsInTree(sim.handle_scene, sim.handle_all, 0)
    print(f"\n{len(handles)} objects in scene:\n")
    for h in handles:
        path = sim.getObjectAlias(h, 2)          # full path, e.g. /Robot/leftMotor
        obj_type = type_lookup.get(sim.getObjectType(h), "other")
        marker = "  <--" if obj_type.isupper() or "(" in obj_type else ""
        print(f"{path:55s} {obj_type}{marker}")

    print("\nCopy the robot, motor (joint) and camera (vision sensor) paths into config.py")


if __name__ == "__main__":
    main()
