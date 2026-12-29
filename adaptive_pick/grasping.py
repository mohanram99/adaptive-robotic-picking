"""Adaptive pick-and-place of one object.

Stages
  1. look     : scan with the wrist camera, detect and classify the object, measure it in 3D
  2. plan     : grasp height from the measured top, gripper angle from the object's shape
  3. grip     : close, test-lift 2 cm, weigh with the force/torque sensor, squeeze harder if it slips
  4. balance  : torque during the test lift shows where the mass is; re-grasp closer to it
  5. lift     : full lift, with a second slip check
  6. place    : carry 8 cm, put down, release
"""
import time
from dataclasses import dataclass, asdict, replace

import numpy as np
import mujoco

from .objects import OBJECTS, NAMES, TABLE_TOP
from .perception import height_map, learned_grasp, measure
from .robot import TCP_UP, joint_id, body_id
from .scene import object_geoms, parked_position

G = 9.81
HOVER, TEST_LIFT, LIFT = 0.07, 0.02, 0.09
SLIP_LIMIT = 0.006          # m of object movement in the fingers that counts as slipping
GRIP_FACTOR = 6             # grip force = 6x the measured weight (margin for the carry)
MIN_LOAD = 0.12             # N; less than this after a test lift means the object was not really lifted
COM_LIMIT = 0.012           # m between grasp point and centre of mass before re-grasping


@dataclass
class Settings:
    start_force: float = 1.0        # first grip force (N)
    fixed_force: float = 0.0        # > 0 turns force adaptation off
    use_com: bool = True            # centre-of-mass re-grasp
    place: bool = True
    clearance: float = 0.001        # lowest fingertip height above the table (m)
    scan_z: float = 0.0             # > 0 forces the scan height (m)


@dataclass
class TrialResult:
    trial: int
    object: str
    level: int
    predicted: str = ""
    confidence: float = 0.0
    xy_error_mm: float = float("nan")
    top_cm: float = float("nan")
    elongated: bool = False
    grasp_height_cm: float = float("nan")
    grip_n: float = 0.0
    mass_g: float = float("nan")
    true_mass_g: float = float("nan")
    com_offset_cm: float = float("nan")
    regrasp: bool = False
    picked: bool = False
    placed: bool = False
    crushed: bool = False
    failure: str = ""
    seconds: float = 0.0
    grasp: str = "analytic"        # which planner chose the grasp point

    def row(self):
        return asdict(self)


class AdaptivePicker:
    def __init__(self, robot, camera, detector, settings: Settings, recorder=None, grasp_net=None):
        self.robot, self.camera, self.detector, self.s = robot, camera, detector, settings
        self.grasp_net = grasp_net          # GR-ConvNet; None = analytic grasp only
        self.recorder = recorder
        m = robot.model
        self.body = [body_id(m, n) for n in NAMES]
        self.geoms = object_geoms(m)
        self.qpos = [m.jnt_qposadr[joint_id(m, n + "_free")] for n in NAMES]
        self.min_grasp_z = TABLE_TOP + settings.clearance + TCP_UP
        self.views, self.scan_z = robot.scan_poses(heights=(settings.scan_z,)) if settings.scan_z else robot.scan_poses()
        self._target = None
        self.peak_force = 0.0
        robot.step_hooks.append(self._watch_finger_force)

    # ---------- helpers ----------
    def _watch_finger_force(self):
        if self._target is not None:
            self.peak_force = max(self.peak_force, self.robot.finger_force(self.geoms[self._target]))

    def _say(self, line):
        if self.recorder:
            self.recorder.text[1] = line

    def _object_in_gripper(self, i):
        """Simulated tactile slip sensor: where the object sits relative to the fingers."""
        p, R = self.robot.tcp()
        return R.T @ (self.robot.data.xpos[self.body[i]] - p)

    def _reset_scene(self, i, rng):
        r = self.robot
        mujoco.mj_resetData(r.model, r.data)
        for c, o in enumerate(OBJECTS):
            x, y = parked_position(c)
            r.data.qpos[self.qpos[c]:self.qpos[c] + 7] = [x, y, o.z, 1, 0, 0, 0]
        o = OBJECTS[i]
        x = rng.uniform(0.23, 0.31)
        y = rng.choice([-1, 1]) * rng.uniform(0.08, 0.12)
        yaw = rng.uniform(0, np.pi) if o.random_yaw else 0.0
        r.data.qpos[self.qpos[i]:self.qpos[i] + 7] = [x, y, o.z, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        mujoco.mj_forward(r.model, r.data)

    # ---------- 1. look ----------
    def look(self):
        """Scan from the main view and, if the top surface is not fully visible, from the side views."""
        r = self.robot
        best, q_view = None, self.views[0]
        r.move(r.home, q_view, 1.0, 1.0, 2.0)
        r.hold(q_view, 1.0, 0.8)
        for k, qv in enumerate(self.views):
            if k > 0:
                r.move(q_view, qv, 1.0, 1.0, 1.5)
                r.hold(qv, 1.0, 0.5)
                q_view = qv
            rgb, depth, seg = self.camera.capture()
            dets = self.detector.detect(rgb, seg)
            if not dets:
                continue
            det = max(dets, key=lambda d: d.conf)
            meas = measure(self.camera, det, depth, seg)
            if meas and (best is None or meas.top > best[1].top):
                g = (learned_grasp(self.camera, self.grasp_net, det, meas, depth, seg, r.max_gap)
                     if self.grasp_net else None)    # computed now, while the camera is at this view
                top_view = None
                if self.recorder:                      # for the video's grasp view only
                    extent = max(meas.width, meas.width * meas.elongation)
                    side = float(np.clip(2.0 * extent, 0.08, 0.30))
                    hm, _ = height_map(self.camera, depth, seg, meas.xy, side, 160)
                    top_view = (hm, meas.xy.copy(), side, meas.top)
                best = (det, meas, rgb, g, top_view)
            if best and best[1].top > 0.9 * OBJECTS[best[0].cls].height - 0.004:
                break                     # top of the recognised class fully seen
        return best, q_view

    # ---------- the trial ----------
    def run(self, i, trial_no, rng) -> TrialResult:
        t_start = time.time()
        r, o = self.robot, OBJECTS[i]
        res = TrialResult(trial_no, o.name, o.level, true_mass_g=1000 * float(r.model.body_subtreemass[self.body[i]]))
        self._reset_scene(i, rng)
        if self.recorder:
            self.recorder.text[:] = [f"{trial_no}. level {o.level}: {o.name}", "scanning"]
            self.recorder.grasp = None
        self._target, self.peak_force = i, 0.0
        r.set_grip_force(self.s.fixed_force or self.s.start_force)
        r.hold(r.home, 1.0, 0.5)
        try:
            self._pick_and_place(i, res)
        finally:
            res.crushed = bool(o.crush_force and self.peak_force > o.crush_force)
            if res.crushed:
                res.placed = False
                res.failure = res.failure or "crushed"
            res.seconds = time.time() - t_start
            self._target = None
        return res

    def _pick_and_place(self, i, res):
        r, o = self.robot, OBJECTS[i]
        seen, q_view = self.look()
        if seen is None:
            res.failure = "not_seen"
            print(f"{res.trial}. {o.name}: not seen")
            return
        det, meas, _, learned, top_view = seen
        prior = OBJECTS[det.cls]                    # what the robot assumes about the recognised class
        res.predicted, res.confidence = prior.name, det.conf
        if self.recorder:
            self.recorder.text[0] = f"{res.trial}. recognised: {prior.name} ({det.conf:.2f})"
        res.xy_error_mm = 1000 * float(np.linalg.norm(meas.xy - r.data.xpos[self.body[i]][:2]))
        res.top_cm = 100 * meas.top

        # ---- 2. plan from what was seen ----
        elongated = meas.elongation > 1.6
        res.elongated = elongated
        open_dir = np.append(meas.short, 0.0) if elongated else None
        gz = float(np.clip(0.4 * meas.top + 0.005, self.min_grasp_z, max(self.min_grasp_z, meas.top - 0.01)))
        res.grasp_height_cm = 100 * gz
        print(f"{res.trial}. {o.name} (level {o.level}): seen as {prior.name} ({det.conf:.2f}), top {meas.top*100:.1f} cm, "
              f"width {meas.width*100:.1f} cm, {'elongated' if elongated else 'compact'}, grasp at {gz*100:.1f} cm, "
              f"xy error {res.xy_error_mm:.1f} mm")
        if self.grasp_net is not None:
            if learned is None:
                print("   learned grasp: no candidate with both fingers on free table, using the analytic grasp")
            else:
                print(f"   learned grasp (GR-ConvNet): quality {learned.quality:.2f}, "
                      f"{1000 * np.linalg.norm(learned.xy - meas.xy):.0f} mm from the analytic point, "
                      f"object {learned.width * 100:.1f} cm between the fingers")
                d = learned.open_dir
                meas = replace(meas, xy=learned.xy, short=d, long=np.array([-d[1], d[0]]), width=learned.width)
                open_dir = np.append(d, 0.0)
                res.grasp = "learned"
        if self.recorder and top_view is not None:
            if res.grasp == "learned":
                label = f"GR-ConvNet grasp, q {learned.quality:.2f}"
            elif self.grasp_net is not None:
                label = "analytic grasp (fallback)"
            else:
                label = "analytic grasp"
            self.recorder.show_grasp(top_view, meas.xy, None if open_dir is None else open_dir[:2], meas.width,
                                     r.max_gap, "learned" if res.grasp == "learned" else "analytic", label)
        if meas.width > r.max_gap - 0.008:
            res.failure = "too_wide"
            print("   skip: wider than the gripper")
            return
        if open_dir is not None and (r.tcp()[1] @ r.OPEN) @ open_dir < 0:
            open_dir = -open_dir                    # the closer of the two equivalent finger directions
        base_speed = r.speed
        if prior.slow:
            r.speed = base_speed * 0.6
        try:
            self._grasp_lift_place(i, res, meas, prior, open_dir, gz, q_view)
        finally:
            r.speed = base_speed

    def _grasp_lift_place(self, i, res, meas, prior, open_dir, gz, q_view):
        r, o = self.robot, OBJECTS[i]
        hover = max(gz + HOVER, meas.top + 0.02 + TCP_UP)   # fingertips pass 2 cm above the top
        tare = None

        def approach(x, y, q_from):
            nonlocal tare
            qs, err = r.plan([(x, y, hover), (x, y, gz), (x, y, gz + TEST_LIFT)], q_from, open_dir, tol_last=0.01)
            if qs is None:
                return None
            r.move(q_from, qs[0], 1.0, 1.0, 2.0)
            tare = r.tare(qs[0])                    # zero the sensor while nothing touches the gripper
            r.move(qs[0], qs[1], 1.0, 1.0, 1.5)
            r.hold(qs[1], 1.0, 0.6)
            return qs

        def close_and_test(q_down, q_test):
            r.move(q_down, q_down, 1.0, 0.0, 1.0)
            r.hold(q_down, 0.0, 0.6)
            ref = self._object_in_gripper(i)
            r.move(q_down, q_test, 0.0, 0.0, 0.8)
            f1, t1 = r.wrench_settled(q_test, 0.0)
            slip = np.linalg.norm(self._object_in_gripper(i) - ref)
            return slip, r.object_wrench(tare, f1, t1)

        gx, gy = meas.xy
        qs = approach(gx, gy, q_view)
        if qs is None:
            res.failure = "ik"
            print("   no reachable grasp")
            return
        q_above, q_down, q_test = qs

        # ---- 3. grip force adaptation ----
        force = self.s.fixed_force or self.s.start_force
        cap = min(r.grip_max, prior.max_grip)
        for _ in range(4):
            r.set_grip_force(force)
            slip, (df, dt) = close_and_test(q_down, q_test)
            self._say(f"grip {force:.1f} N | load {abs(df[2]) / G * 1000:.0f} g | slip {slip * 1000:.0f} mm")
            if abs(df[2]) < MIN_LOAD:
                slip = max(slip, SLIP_LIMIT)            # the sensor carries no weight: not really lifted
                print(f"   no load on the sensor ({abs(df[2]) / G * 1000:.0f} g): not really lifted")
            if slip < SLIP_LIMIT:
                weight = abs(df[2])
                if not self.s.fixed_force and GRIP_FACTOR * weight > force:
                    force = min(cap, GRIP_FACTOR * weight)
                    print(f"   weight {weight:.2f} N -> put down, grip again at {force:.1f} N")
                    r.move(q_test, q_down, 0.0, 0.0, 0.8)           # squeeze harder only while it rests on the table
                    r.set_grip_force(force)
                    r.hold(q_down, 0.0, 0.5)
                    r.move(q_down, q_test, 0.0, 0.0, 0.8)
                    f1, t1 = r.wrench_settled(q_test, 0.0)
                    df, dt = r.object_wrench(tare, f1, t1)
                break
            if self.s.fixed_force or force >= cap:
                print(f"   slipping at {force:.1f} N, no stronger grip allowed")
                break
            force = min(cap, force * 2.5)
            print(f"   slip {slip * 1000:.0f} mm -> squeeze harder: {force:.1f} N")
            r.move(q_test, q_down, 0.0, 0.0, 0.8)
            r.move(q_down, q_down, 0.0, 1.0, 0.6)
        res.grip_n = force
        if slip >= SLIP_LIMIT:
            res.failure = "slip"
            print("   pick failed: object slips")
            return

        # ---- 4. centre of mass from the torque of the test lift ----
        for attempt in range(2):
            off = r.load_point(df, dt) - r.tcp()[0][:2]
            shift = float(off @ meas.long) * meas.long if open_dir is not None else off
            res.mass_g = 1000 * abs(df[2]) / G
            res.com_offset_cm = 100 * float(np.linalg.norm(shift))
            print(f"   force/torque: mass {res.mass_g:.0f} g, centre of mass {res.com_offset_cm:.1f} cm from the grasp point")
            if not self.s.use_com or res.com_offset_cm <= 100 * COM_LIMIT or attempt == 1:
                break
            res.regrasp = True
            print(f"   re-grasp {res.com_offset_cm:.1f} cm closer to the centre of mass")
            self._say(f"centre of mass off by {res.com_offset_cm:.1f} cm -> re-grasp")
            r.move(q_test, q_down, 0.0, 0.0, 0.8)
            r.move(q_down, q_down, 0.0, 1.0, 0.6)
            r.move(q_down, q_above, 1.0, 1.0, 0.8)
            gx, gy = gx + shift[0], gy + shift[1]
            qs = approach(gx, gy, q_above)
            if qs is None:
                res.failure = "ik"
                return
            q_above, q_down, q_test = qs
            r.set_grip_force(force)
            _, (df, dt) = close_and_test(q_down, q_test)

        # ---- 5. lift, with a second slip check ----
        q_lift, err, _ = r.solve_ik([gx, gy, gz + LIFT], q_test, open_dir)
        if err > 0.03:
            q_lift = q_test
        for _ in range(3):
            ref = self._object_in_gripper(i)
            r.move(q_test, q_lift, 0.0, 0.0, 1.5)
            r.hold(q_lift, 0.0, 0.5)
            slip = np.linalg.norm(self._object_in_gripper(i) - ref)
            if slip < 0.008 or self.s.fixed_force or force >= cap:
                break
            force = min(cap, force * 2.5)
            print(f"   slipped {slip * 1000:.0f} mm while lifting -> put down, grip {force:.1f} N, lift again")
            r.move(q_lift, q_down, 0.0, 0.0, 1.5)
            r.move(q_down, q_down, 0.0, 1.0, 0.6)
            r.set_grip_force(force)
            r.move(q_down, q_down, 1.0, 0.0, 1.0)
            r.move(q_down, q_test, 0.0, 0.0, 0.8)
        res.grip_n = force
        rise = r.data.xpos[self.body[i]][2] - o.z
        res.picked = rise > 0.04 and r.finger_force(self.geoms[i]) > 0.05
        print(f"   {'PICK SUCCESS' if res.picked else 'PICK FAILED'} (rose {rise * 100:.1f} cm, peak finger force {self.peak_force:.1f} N)")
        if not res.picked:
            res.failure = "lift"
            return
        if not self.s.place:
            return

        # ---- 6. place ----
        self._say("placing")
        px = gx + (0.08 if gx < 0.27 else -0.08)
        offset = r.data.xpos[self.body[i]][:2] - r.tcp()[0][:2]
        start_dir = r.data.xmat[self.body[i]].reshape(3, 3)[:, o.axis].copy()
        qs, _ = r.plan([(px, gy, gz + LIFT), (px, gy, gz), (px, gy, hover)], q_lift, open_dir, tol=0.03)
        if qs is None:
            res.failure = "place_ik"
            print("   place not reachable, object stays in the gripper")
            return
        q_carry = qs[0]
        r.move(q_lift, q_carry, 0.0, 0.0, 4.0)
        q_lower = self._lower_until_supported(px, gy, gz, q_carry, open_dir, tare, res)
        r.move(q_lower, q_lower, 0.0, 1.0, 1.6)        # open slowly so round objects are not flicked
        r.hold(q_lower, 1.0, 0.3)
        self._target = None
        q_retreat = self._retreat_up(q_lower, open_dir, hover)
        r.hold(q_retreat, 1.0, 0.5)
        end = r.data.xpos[self.body[i]]
        end_dir = r.data.xmat[self.body[i]].reshape(3, 3)[:, o.axis]
        cosang = abs(end_dir @ start_dir) if o.axis != 2 else end_dir @ start_dir
        tilt = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
        dist = np.linalg.norm(end[:2] - (np.array([px, gy]) + offset))
        res.placed = dist < 0.03 and (tilt < 15 or o.round) and end[2] < o.z + 0.01
        if not res.placed:
            res.failure = "place"
        print(f"   {'PLACE SUCCESS' if res.placed else 'PLACE FAILED'} (off target {dist * 100:.1f} cm, tilt {tilt:.0f} deg)")

    def _retreat_up(self, q_from, open_dir, z_end):
        """Move the open gripper straight up in small steps, so the fingers do not sweep
        sideways and push the object that was just put down."""
        r = self.robot
        x, y, z = r.tcp()[0]
        q_prev = q_from
        while z < z_end:
            z = min(z_end, z + 0.01)
            q, _, _ = r.solve_ik([x, y, z], q_prev, open_dir, restarts=0)
            r.move(q_prev, q, 1.0, 1.0, 0.15)
            q_prev = q
        return q_prev

    def _lower_until_supported(self, x, y, gz, q_from, open_dir, tare, res):
        """Guarded move: go down in small steps until the force/torque sensor shows the table
        carrying most of the object's weight, then stop (no drop, no push into the table)."""
        r = self.robot
        weight = G * res.mass_g / 1000 if res.mass_g == res.mass_g else 0.0
        q_prev = q_from
        z = gz + 0.015
        lowest = self.min_grasp_z - 0.002
        while True:
            q, err, _ = r.solve_ik([x, y, z], q_prev, open_dir, restarts=0)
            r.move(q_prev, q, 0.0, 0.0, 0.25 if q_prev is not q_from else 1.5)
            r.hold(q, 0.0, 0.15)
            q_prev = q
            f, t = r.wrench()
            load = abs(r.object_wrench(tare, f, t)[0][2])
            if weight > 0 and load < 0.5 * weight and z <= gz + 0.005:
                break
            if z <= lowest:
                break
            z = max(lowest, z - 0.003)
        r.hold(q_prev, 0.0, 0.3)
        return q_prev
