"""Wrist camera, object detectors and 3D measurement of the detected object."""
from dataclasses import dataclass

import cv2
import numpy as np
import mujoco

from .detection import Detection
from .objects import TABLE_TOP

W, H = 640, 480


@dataclass
class Measurement:
    xy: np.ndarray              # centre of the top surface (world, m)
    top: float                  # height of the top surface (m)
    long: np.ndarray            # direction of the longest side (unit, world xy)
    short: np.ndarray
    elongation: float           # ratio of long to short extent of the top surface
    width: float                # extent across the long axis (m)


class Camera:
    """RGB, depth and segmentation images from the wrist camera."""

    def __init__(self, robot, height=H, width=W):
        self.robot = robot
        self.renderer = mujoco.Renderer(robot.model, height, width)
        fovy = robot.model.cam_fovy[robot.cam_id]
        self.f = (height / 2) / np.tan(np.radians(fovy) / 2)
        m = robot.model
        self.robot_geom = np.array([m.geom_bodyid[g] in robot_bodies(robot) for g in range(m.ngeom)])

    def capture(self):
        m, d = self.robot.model, self.robot.data
        mujoco.mj_forward(m, d)
        r = self.renderer
        r.update_scene(d, camera="wrist_cam")
        rgb = r.render().copy()
        r.enable_depth_rendering()
        r.update_scene(d, camera="wrist_cam")
        depth = r.render().copy()
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        r.update_scene(d, camera="wrist_cam")
        seg = r.render().copy()
        r.disable_segmentation_rendering()
        return rgb, depth, seg

    def robot_pixels(self, seg):
        """Pixels showing the robot itself (a real system renders its own model the same way)."""
        is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        ids = np.clip(seg[..., 0], 0, len(self.robot_geom) - 1)
        return is_geom & self.robot_geom[ids]

    def to_world(self, us, vs, zs):
        d = self.robot.data
        cam = self.robot.cam_id
        pts = np.stack([(us - W / 2) / self.f * zs, -(vs - H / 2) / self.f * zs, -zs], axis=1)
        return d.cam_xpos[cam] + pts @ d.cam_xmat[cam].reshape(3, 3).T


def robot_bodies(robot):
    """All bodies of the arm (everything below the base link)."""
    m = robot.model
    base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link")
    out = set()
    for b in range(m.nbody):
        p = b
        while p > 0:
            if p == base:
                out.add(b)
                break
            p = m.body_parentid[p]
    return out


class GroundTruthDetector:
    """Reads the object pixels straight from the simulator's segmentation (the upper bound for YOLO)."""

    def __init__(self, object_geoms):
        self.object_geoms = object_geoms

    def detect(self, rgb, seg):
        out = []
        is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
        for c, geoms in enumerate(self.object_geoms):
            mask = is_geom & np.isin(seg[..., 0], geoms)
            if mask.sum() >= 40:
                ys, xs = np.nonzero(mask)
                out.append(Detection(c, 1.0, (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1), mask))
        return out


def measure(camera, det, depth, seg):
    """3D points of the detected object -> top height, centre of the top face, orientation and width.

    With a box detector (YOLO) the object points are the box pixels (with a small margin) that are
    neither robot nor table. The top face is the highest 1.2 cm of those points."""
    if det.mask is not None:
        mask = det.mask
    else:
        x0, y0, x1, y1 = det.box
        mg = int(0.15 * max(x1 - x0, y1 - y0)) + 4
        mask = np.zeros(depth.shape, bool)
        mask[max(0, y0 - mg):min(H, y1 + mg), max(0, x0 - mg):min(W, x1 + mg)] = True
        mask &= ~camera.robot_pixels(seg)
    vs, us = np.nonzero(mask)
    pts = camera.to_world(us + 0.5, vs + 0.5, depth[vs, us])
    pts = pts[pts[:, 2] > TABLE_TOP + 0.003]
    if len(pts) < 20:
        return None
    top = float(np.percentile(pts[:, 2], 99))
    band = pts[pts[:, 2] > top - 0.012]
    c = band[:, :2].mean(axis=0)
    ev, evec = np.linalg.eigh(np.cov((band[:, :2] - c).T) + 1e-9 * np.eye(2))
    long_dir = evec[:, 1]
    short_dir = np.array([-long_dir[1], long_dir[0]])
    proj = (pts[:, :2] - c) @ short_dir
    width = float(np.percentile(proj, 98) - np.percentile(proj, 2))
    return Measurement(c, top, long_dir, short_dir, float(np.sqrt(ev[1] / max(ev[0], 1e-12))), width)


@dataclass
class LearnedGrasp:
    xy: np.ndarray              # grasp centre (world, m)
    open_dir: np.ndarray        # direction in which the fingers close (unit, world xy)
    width: float                # predicted opening (m)
    quality: float              # network score 0-1
    pixel: tuple                # (u, v) in the camera image
    image_angle: float          # finger closing direction in the image (rad, y axis up)


def height_map(camera, depth, seg, centre, side, size):
    """Top-down height map (size x size pixels, side x side metres, x to the right, y up) of the scene
    around centre, built from the wrist camera's depth. The camera looks at the table at an angle;
    the network expects a view from straight above, so the 3D points are re-binned on a grid."""
    vs, us = np.nonzero(~camera.robot_pixels(seg))
    pts = camera.to_world(us + 0.5, vs + 0.5, depth[vs, us])
    res = side / size
    col = ((pts[:, 0] - centre[0] + side / 2) / res).astype(int)
    row = ((centre[1] + side / 2 - pts[:, 1]) / res).astype(int)
    ok = (col >= 0) & (col < size) & (row >= 0) & (row < size)
    hm = np.full((size, size), -1.0, np.float32)
    np.maximum.at(hm, (row[ok], col[ok]), pts[ok, 2].astype(np.float32))
    empty = (hm < 0).astype(np.uint8)
    hm[hm < 0] = TABLE_TOP
    # cells nobody saw (grid gaps, shadows behind the object): fill from the neighbours
    hm = np.where(empty > 0, cv2.dilate(hm, np.ones((5, 5), np.uint8)), hm)
    return hm, res


def learned_grasp(camera, net, det, meas, depth, seg, max_gap=0.07, relief=1.0):
    """Best GR-ConvNet grasp on the detected object, from a top-down height map around it.

    The network was trained on images where the object fills about half of the input, so the map
    covers about twice the object's size. Candidates are tried from the highest score down; a
    candidate is kept only if both fingers, fully open, come down on free table."""
    from .grasp_net import SIZE
    extent = max(meas.width, meas.width * meas.elongation)
    side = float(np.clip(2.0 * extent, 0.08, 0.30))
    hm, res = height_map(camera, depth, seg, meas.xy, side, SIZE)
    q, ang, width = net.predict(-relief * hm)                  # depth seen from above = minus height
    occupied = hm > TABLE_TOP + 0.003
    if not occupied.any():
        return None
    half = max_gap / 2
    t = np.arange(-half - 0.012, half + 0.012, res / 2)       # along the closing line
    n = np.array([-0.006, 0.0, 0.006])                       # across it (finger width)
    order = np.argsort(np.where(occupied, q, -1.0), axis=None)[::-1]
    for k in order:
        r, c = divmod(int(k), SIZE)
        if not occupied[r, c]:
            break
        a = float(ang[r, c])
        d = np.array([np.cos(a), -np.sin(a)])                # (col, row) direction; rows grow downwards
        nd = np.array([d[1], -d[0]])
        cols = (c + (t[:, None] * d[0] + n[None, :] * nd[0]) / res).round().astype(int)
        rows = (r + (t[:, None] * d[1] + n[None, :] * nd[1]) / res).round().astype(int)
        inside = (cols >= 0) & (cols < SIZE) & (rows >= 0) & (rows < SIZE)
        occ = np.zeros_like(inside)
        occ[inside] = occupied[rows[inside], cols[inside]]
        occ = occ.any(axis=1)
        landing = np.abs(t) > half - 0.004
        if occ[landing].any():
            continue                                         # a finger would land on the object
        span = t[occ]
        xy = meas.xy + np.array([(c + 0.5) * res - side / 2, side / 2 - (r + 0.5) * res])
        # image rows point down and world y up: the closing direction in the world is (cos a, sin a)
        return LearnedGrasp(xy, np.array([np.cos(a), np.sin(a)]), float(span.max() - span.min()),
                            float(q[r, c]), (c, r), a)
    return None
