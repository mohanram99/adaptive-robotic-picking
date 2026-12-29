"""The test objects: levels 1-3 are the main set, level 4 are arbitrary shapes that test the limits.

Each entry mixes two kinds of information, kept apart on purpose:
  * ground truth (geometry, mass, crush force) - used only to build the scene and to score trials
  * class knowledge (max_grip, slow, nominal height) - what the robot may assume once it has
    recognised the class with the detector
"""
from dataclasses import dataclass

TABLE_TOP = 0.005          # height of the table surface (m)
CONTACT = ('friction="2 0.03 0.001" condim="4" solref="0.005 1" '
           'solimp="0.99 0.995 0.0005" margin="0.001"')


@dataclass(frozen=True)
class ObjectSpec:
    name: str
    level: int                  # 1 simple, 2 shape, 3 physics, 4 arbitrary shapes
    z: float                    # centre height when standing on the table
    geoms: str                  # MJCF geoms, {c} is replaced by the contact settings
    random_yaw: bool = False
    round: bool = False         # placement check ignores rotation (ball)
    axis: int = 2               # body axis that must keep its direction when placed
    crush_force: float = 0.0    # ground truth, 0 = unbreakable
    max_grip: float = 15.0      # class knowledge: never squeeze harder than this (N)
    slow: bool = False          # class knowledge: approach and carry slowly
    meshes: tuple = ()          # (name, vertices) of convex mesh parts, if the object uses any

    @property
    def height(self) -> float:
        """Nominal height of the class, used to judge whether the top surface was fully seen."""
        return 2 * self.z - TABLE_TOP


OBJECTS = [
    ObjectSpec("cube", 1, 0.025,
               '<geom type="box" size="0.02 0.02 0.02" mass="0.05" rgba="0.9 0.6 0.1 1" {c}/>'),
    ObjectSpec("can", 1, 0.035,
               '<geom type="cylinder" size="0.025 0.03" mass="0.05" rgba="0.8 0.2 0.2 1" {c}/>'),
    ObjectSpec("bottle", 1, 0.040,
               '<geom type="cylinder" size="0.022 0.035" mass="0.03" rgba="0.2 0.5 0.9 1" {c}/>'
               '<geom type="cylinder" size="0.01 0.0075" pos="0 0 0.0425" mass="0.004" rgba="0.2 0.5 0.9 1" {c}/>'
               '<geom type="cylinder" size="0.011 0.006" pos="0 0 0.056" mass="0.002" rgba="0.95 0.95 0.95 1" {c}/>'),
    ObjectSpec("marker", 2, 0.050,
               '<geom type="cylinder" size="0.012 0.045" mass="0.02" rgba="0.1 0.1 0.1 1" {c}/>', slow=True),
    ObjectSpec("ball", 2, 0.029,
               '<geom type="sphere" size="0.024" mass="0.04" rgba="0.9 0.9 0.2 1" {c}/>', round=True),
    ObjectSpec("bar", 2, 0.020,
               '<geom type="box" size="0.06 0.015 0.015" mass="0.06" rgba="0.5 0.3 0.8 1" {c}/>', random_yaw=True),
    ObjectSpec("lying_can", 2, 0.025,
               '<geom type="cylinder" size="0.02 0.05" euler="0 1.5708 0" mass="0.05" rgba="0.2 0.7 0.7 1" {c}/>',
               random_yaw=True, axis=0),
    ObjectSpec("heavy", 3, 0.0275,
               '<geom type="box" size="0.0225 0.0225 0.0225" mass="0.6" rgba="0.4 0.4 0.4 1" {c}/>'),
    # looks uniform, but a hidden insert makes one end heavy
    ObjectSpec("weighted_bar", 3, 0.025,
               '<geom type="box" size="0.07 0.015 0.02" mass="0.04" rgba="0.3 0.6 0.2 1" {c}/>'
               '<geom type="box" size="0.015 0.012 0.015" pos="0.05 0 0" mass="0.35" rgba="0.3 0.6 0.2 1" '
               'contype="0" conaffinity="0"/>', random_yaw=True),
    ObjectSpec("cup", 3, 0.040,
               '<geom type="cylinder" size="0.026 0.035" mass="0.02" rgba="0.95 0.95 0.95 1" {c}/>',
               crush_force=5.0, max_grip=4.0, slow=True),

    # ---- level 4: arbitrary shapes, from friendly to hostile, to find where adaptive grasping fails ----
    # five-pointed star, built from convex mesh parts (MuJoCo collides convex shapes only)
    ObjectSpec("star", 4, 0.015,
               '<geom type="mesh" mesh="star_core" mass="0.02" rgba="0.9 0.2 0.5 1" {c}/>'
               '<geom type="mesh" mesh="star_tip0" mass="0.02" rgba="0.9 0.2 0.5 1" {c}/>'
               '<geom type="mesh" mesh="star_tip1" mass="0.02" rgba="0.9 0.2 0.5 1" {c}/>'
               '<geom type="mesh" mesh="star_tip2" mass="0.02" rgba="0.9 0.2 0.5 1" {c}/>'
               '<geom type="mesh" mesh="star_tip3" mass="0.02" rgba="0.9 0.2 0.5 1" {c}/>'
               '<geom type="mesh" mesh="star_tip4" mass="0.02" rgba="0.9 0.2 0.5 1" {c}/>',
               random_yaw=True,
               meshes=(
                       ("star_core", "-0.0071 0.0097 -0.01 -0.0071 0.0097 0.01 -0.0114 -0.0037 -0.01 -0.0114 -0.0037 0.01 -0.0000 -0.0120 -0.01 -0.0000 -0.0120 0.01 0.0114 -0.0037 -0.01 0.0114 -0.0037 0.01 0.0071 0.0097 -0.01 0.0071 0.0097 0.01"),
                       ("star_tip0", "0.0000 0.0300 -0.01 0.0000 0.0300 0.01 0.0071 0.0097 -0.01 0.0071 0.0097 0.01 -0.0071 0.0097 -0.01 -0.0071 0.0097 0.01"),
                       ("star_tip1", "-0.0285 0.0093 -0.01 -0.0285 0.0093 0.01 -0.0071 0.0097 -0.01 -0.0071 0.0097 0.01 -0.0114 -0.0037 -0.01 -0.0114 -0.0037 0.01"),
                       ("star_tip2", "-0.0176 -0.0243 -0.01 -0.0176 -0.0243 0.01 -0.0114 -0.0037 -0.01 -0.0114 -0.0037 0.01 -0.0000 -0.0120 -0.01 -0.0000 -0.0120 0.01"),
                       ("star_tip3", "0.0176 -0.0243 -0.01 0.0176 -0.0243 0.01 -0.0000 -0.0120 -0.01 -0.0000 -0.0120 0.01 0.0114 -0.0037 -0.01 0.0114 -0.0037 0.01"),
                       ("star_tip4", "0.0285 0.0093 -0.01 0.0285 0.0093 0.01 0.0114 -0.0037 -0.01 0.0114 -0.0037 0.01 0.0071 0.0097 -0.01 0.0071 0.0097 0.01"))),
    ObjectSpec("dumbbell", 4, 0.025,
               '<geom type="capsule" fromto="-0.035 0 0 0.035 0 0" size="0.008" mass="0.02" rgba="0.3 0.3 0.35 1" {c}/>'
               '<geom type="sphere" size="0.02" pos="-0.045 0 0" mass="0.2" rgba="0.3 0.3 0.35 1" {c}/>'
               '<geom type="sphere" size="0.02" pos="0.045 0 0" mass="0.2" rgba="0.3 0.3 0.35 1" {c}/>',
               random_yaw=True),
    ObjectSpec("mug", 4, 0.040,
               '<geom type="cylinder" size="0.025 0.035" mass="0.1" rgba="0.2 0.4 0.7 1" {c}/>'
               '<geom type="box" size="0.004 0.006 0.02" pos="0.037 0 0" mass="0.01" rgba="0.2 0.4 0.7 1" {c}/>'
               '<geom type="box" size="0.008 0.006 0.004" pos="0.029 0 0.016" mass="0.005" rgba="0.2 0.4 0.7 1" {c}/>'
               '<geom type="box" size="0.008 0.006 0.004" pos="0.029 0 -0.016" mass="0.005" rgba="0.2 0.4 0.7 1" {c}/>',
               random_yaw=True),
    ObjectSpec("l_bracket", 4, 0.017,
               '<geom type="box" size="0.04 0.01 0.012" pos="0 -0.02 0" mass="0.05" rgba="0.6 0.6 0.65 1" {c}/>'
               '<geom type="box" size="0.01 0.03 0.012" pos="0.03 0.01 0" mass="0.04" rgba="0.6 0.6 0.65 1" {c}/>',
               random_yaw=True),
    ObjectSpec("rock", 4, 0.0173,
               '<geom type="mesh" mesh="rock" mass="0.15" rgba="0.5 0.45 0.4 1" {c}/>',
               random_yaw=True, meshes=(("rock", "0.0001 0.0155 -0.0076 -0.0163 -0.0064 -0.0073 0.0011 0.0192 -0.0011 -0.0154 0.0093 0.0114 0.0028 -0.0191 0.0047 0.0109 -0.0162 0.0003 -0.0178 -0.0093 -0.0067 -0.0042 -0.0175 0.0086 0.0016 -0.0014 -0.0123 -0.0207 -0.0014 0.0083 -0.0194 -0.0047 -0.0034 -0.0121 0.0122 -0.0031 -0.0007 0.0141 -0.0031 -0.0179 0.0136 0.0123"),)),
    ObjectSpec("pyramid", 4, 0.0275,
               '<geom type="mesh" mesh="pyramid" mass="0.1" rgba="0.9 0.8 0.3 1" {c}/>',
               random_yaw=True, meshes=(("pyramid", "-0.025 -0.025 -0.0225  0.025 -0.025 -0.0225  -0.025 0.025 -0.0225  "
                                                 "0.025 0.025 -0.0225  0 0 0.0225"),)),
    ObjectSpec("wedge", 4, 0.025,
               '<geom type="mesh" mesh="wedge" mass="0.1" rgba="0.4 0.7 0.3 1" {c}/>',
               random_yaw=True, meshes=(("wedge", "-0.03 -0.02 -0.02  0.03 -0.02 -0.02  -0.03 0.02 -0.02  0.03 0.02 -0.02  "
                                               "-0.03 -0.02 0.02  -0.03 0.02 0.02"),)),
    ObjectSpec("banana", 4, 0.017,
               '<geom type="capsule" fromto="-0.0106 -0.0460 0 0.0052 -0.0254 0" size="0.012" mass="0.03" rgba="0.95 0.85 0.2 1" {c}/>'
               '<geom type="capsule" fromto="0.0052 -0.0254 0 0.0108 0.0000 0" size="0.012" mass="0.03" rgba="0.95 0.85 0.2 1" {c}/>'
               '<geom type="capsule" fromto="0.0108 0.0000 0 0.0052 0.0254 0" size="0.012" mass="0.03" rgba="0.95 0.85 0.2 1" {c}/>'
               '<geom type="capsule" fromto="0.0052 0.0254 0 -0.0106 0.0460 0" size="0.012" mass="0.03" rgba="0.95 0.85 0.2 1" {c}/>',
               random_yaw=True),
    ObjectSpec("ring", 4, 0.011,
               '<geom type="capsule" fromto="0.0200 0.0000 0 0.0141 0.0141 0" size="0.006" mass="0.01" rgba="0.9 0.4 0.1 1" {c}/>'
               '<geom type="capsule" fromto="0.0141 0.0141 0 0.0000 0.0200 0" size="0.006" mass="0.01" rgba="0.9 0.4 0.1 1" {c}/>'
               '<geom type="capsule" fromto="0.0000 0.0200 0 -0.0141 0.0141 0" size="0.006" mass="0.01" rgba="0.9 0.4 0.1 1" {c}/>'
               '<geom type="capsule" fromto="-0.0141 0.0141 0 -0.0200 0.0000 0" size="0.006" mass="0.01" rgba="0.9 0.4 0.1 1" {c}/>'
               '<geom type="capsule" fromto="-0.0200 0.0000 0 -0.0141 -0.0141 0" size="0.006" mass="0.01" rgba="0.9 0.4 0.1 1" {c}/>'
               '<geom type="capsule" fromto="-0.0141 -0.0141 0 -0.0000 -0.0200 0" size="0.006" mass="0.01" rgba="0.9 0.4 0.1 1" {c}/>'
               '<geom type="capsule" fromto="-0.0000 -0.0200 0 0.0141 -0.0141 0" size="0.006" mass="0.01" rgba="0.9 0.4 0.1 1" {c}/>'
               '<geom type="capsule" fromto="0.0141 -0.0141 0 0.0200 -0.0000 0" size="0.006" mass="0.01" rgba="0.9 0.4 0.1 1" {c}/>',
               random_yaw=True),
]
NAMES = [o.name for o in OBJECTS]


def parse_selection(text: str) -> list[int]:
    """'1-3,9' -> [0, 1, 2, 8]"""
    out = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += range(int(a), int(b) + 1)
        elif part.strip():
            out.append(int(part))
    return [i - 1 for i in out if 1 <= i <= len(OBJECTS)]
