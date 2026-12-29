"""Video of the trials: a side view of the robot with a top-down grasp view as an inset.

The grasp view shows the object from above (height map from the wrist camera), the planned grasp
centre and the two fingers closing onto the object: blue for the analytic grasp, orange for GR-ConvNet."""
import cv2
import mujoco
import numpy as np

from .objects import TABLE_TOP

FPS = 8
PANEL_W, PANEL_H, MAP = 240, 180, 180
COLOURS = {"analytic": (173, 95, 31), "learned": (30, 100, 200)}   # BGR: blue, orange


class Recorder:
    def __init__(self, robot, path):
        self.robot = robot
        self.text = ["", ""]
        self.grasp = None                   # set by show_grasp() once the grasp is planned
        self.view = mujoco.Renderer(robot.model, 480, 640)
        self.cam = mujoco.MjvCamera()
        self.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self.cam.lookat[:] = [0.25, 0.0, 0.10]
        self.cam.distance, self.cam.azimuth, self.cam.elevation = 0.85, 140, -25
        self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (640, 480))
        self.last = -1.0
        robot.step_hooks.append(self.capture)

    def show_grasp(self, top_view, xy, close_dir, width, max_gap, method, label):
        """top_view = (height map, centre, side, top height) from the scan; close_dir None = any angle,
        then the fingers' current direction is drawn."""
        hm, centre, side, top = top_view
        norm = np.clip((hm - TABLE_TOP) / max(top - TABLE_TOP, 0.01), 0, 1)
        img = cv2.resize((45 + 190 * norm).astype(np.uint8), (MAP, MAP), interpolation=cv2.INTER_LINEAR)
        self.grasp = dict(img=cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), centre=np.asarray(centre), side=side,
                          xy=np.asarray(xy), dir=None if close_dir is None else np.asarray(close_dir, float),
                          width=width, max_gap=max_gap, colour=COLOURS[method], label=label)

    def _px(self, g, p):
        s = MAP / g["side"]
        return np.array([(p[0] - g["centre"][0] + g["side"] / 2) * s, (g["centre"][1] + g["side"] / 2 - p[1]) * s])

    def _panel(self):
        panel = np.full((PANEL_H, PANEL_W, 3), 32, np.uint8)
        g = self.grasp
        if g is None:
            cv2.putText(panel, "grasp view", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(panel, "scanning ...", (12, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            return panel
        m = g["img"].copy()
        d = g["dir"]
        if d is None:                                    # compact object: fingers keep their current angle
            d = (self.robot.tcp()[1] @ self.robot.OPEN)[:2]
        d = d / (np.linalg.norm(d) + 1e-9)
        n = np.array([-d[1], d[0]])
        c = self._px(g, g["xy"])
        s = MAP / g["side"]
        dm = np.array([d[0], -d[1]])                     # image rows grow downwards
        nm = np.array([n[0], -n[1]])
        col = g["colour"]
        open_r, touch_r = g["max_gap"] / 2 * s, g["width"] / 2 * s
        pad = 0.006 * s
        cv2.line(m, tuple((c - dm * open_r).astype(int)), tuple((c + dm * open_r).astype(int)), col, 1, cv2.LINE_AA)
        for sign in (-1, 1):
            f = c + sign * dm * open_r
            t = c + sign * dm * touch_r
            cv2.line(m, tuple((f - nm * pad).astype(int)), tuple((f + nm * pad).astype(int)), col, 4, cv2.LINE_AA)
            cv2.arrowedLine(m, tuple(f.astype(int)), tuple(t.astype(int)), col, 2, cv2.LINE_AA, tipLength=0.35)
        cv2.circle(m, tuple(c.astype(int)), 4, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(m, tuple(c.astype(int)), 4, col, 1, cv2.LINE_AA)
        x0 = (PANEL_W - MAP) // 2
        panel[:, x0:x0 + MAP] = m
        cv2.rectangle(panel, (0, 0), (PANEL_W - 1, 22), (32, 32, 32), -1)
        cv2.putText(panel, g["label"], (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        return panel

    def capture(self):
        d = self.robot.data
        if d.time < self.last:              # simulation was reset for a new trial
            self.last = -1.0
        if d.time - self.last < 1 / FPS:
            return
        self.last = d.time
        self.view.update_scene(d, camera=self.cam)
        frame = cv2.cvtColor(self.view.render(), cv2.COLOR_RGB2BGR)
        frame[300:480, 400:640] = self._panel()
        cv2.rectangle(frame, (400, 300), (639, 479), (255, 255, 255), 2)
        cv2.putText(frame, self.text[0], (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(frame, self.text[1], (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        self.writer.write(frame)

    def close(self):
        self.writer.release()
