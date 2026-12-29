"""Builds the MuJoCo scene: the Piper model, a table and the test objects parked beside it."""
import os

import mujoco
import numpy as np

from .objects import CONTACT, NAMES, OBJECTS

SCENE_FILE = "pick_scene10.xml"


def parked_position(index: int) -> tuple[float, float]:
    """Where an unused object waits, well away from the robot."""
    return 1.5, -1.0 + 0.2 * index


def write_scene(model_dir: str) -> str:
    model_dir = os.path.expanduser(model_dir)
    if not os.path.exists(os.path.join(model_dir, "scene.xml")):
        raise FileNotFoundError(f"scene.xml not found in {model_dir}")
    bodies = []
    for i, o in enumerate(OBJECTS):
        x, y = parked_position(i)
        bodies.append(f'    <body name="{o.name}" pos="{x} {y:.2f} {o.z}">\n'
                      f'      <freejoint name="{o.name}_free"/>\n'
                      f'      {o.geoms.format(c=CONTACT)}\n'
                      f'    </body>')
    meshes = "".join(f'    <mesh name="{n}" vertex="{v}"/>\n' for o in OBJECTS for n, v in o.meshes)
    xml = ('<mujoco model="piper_pick_scene10">\n'
           '  <include file="scene.xml"/>\n'
           + (f'  <asset>\n{meshes}  </asset>\n' if meshes else '') +
           '  <worldbody>\n'
           '    <body name="table" pos="0.30 0 0.0025">\n'
           '      <geom name="table_top" type="box" size="0.15 0.25 0.0025" rgba="0.6 0.4 0.2 1" '
           'friction="1 0.005 0.0001"/>\n'
           '    </body>\n'
           + "\n".join(bodies) +
           '\n  </worldbody>\n</mujoco>\n')
    path = os.path.join(model_dir, SCENE_FILE)
    with open(path, "w") as f:
        f.write(xml)
    return path


def object_geoms(model):
    """Geom ids of each object, in the order of objects.NAMES."""
    bodies = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, n) for n in NAMES]
    return [np.where(model.geom_bodyid == b)[0] for b in bodies]
