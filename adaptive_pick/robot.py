"""Piper arm in MuJoCo: wrist camera, wrist force/torque sensor, inverse kinematics and motion."""
import numpy as np
import mujoco

DOWN = np.array([0.0, 0.0, -1.0])
TCP_UP = 0.015              # grasp point = 1.5 cm up from the fingertips
GRIP_KP = 2000.0            # gripper servo stiffness (N/m)


def body_id(m, name):
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name)


def joint_id(m, name):
    return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, name)


class Robot:
    def __init__(self, xml_path: str, speed: float = 1.6, seed: int = 0):
        self.speed = speed
        self.rng = np.random.default_rng(seed)      # random restarts of the IK solver
        self.step_hooks = []                         # called after every control step (video, monitors)
        self._measure_gripper(xml_path)
        self._build(xml_path)

    # ---------- model set-up ----------
    def _measure_gripper(self, xml_path):
        """Find the gripper's pointing axis, finger direction and fingertip from the model itself."""
        m = mujoco.MjModel.from_xml_path(xml_path)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        ee, f7, f8 = body_id(m, "link6"), body_id(m, "link7"), body_id(m, "link8")
        if min(ee, f7, f8) < 0:
            raise ValueError("bodies link6 / link7 / link8 not found in the model")
        R = d.xmat[ee].reshape(3, 3)
        v = R.T @ ((d.xipos[f7] + d.xipos[f8]) / 2 - d.xpos[ee])
        k = int(np.argmax(np.abs(v)))
        self.axis_index = k
        self.AX = np.zeros(3)
        self.AX[k] = np.sign(v[k]) or 1.0           # gripper pointing direction (wrist frame)
        tip = 0.0
        for g in range(m.ngeom):                    # fingertip = finger geometry farthest along AX
            if m.geom_bodyid[g] in (f7, f8) and (m.geom_contype[g] | m.geom_conaffinity[g]):
                cen, half = m.geom_aabb[g][:3], m.geom_aabb[g][3:]
                Rg = d.geom_xmat[g].reshape(3, 3)
                for corner in np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).T.reshape(-1, 3):
                    p = d.geom_xpos[g] + Rg @ (cen + half * corner)
                    tip = max(tip, float(self.AX @ (R.T @ (p - d.xpos[ee]))))
        self.tip = tip
        self.tcp_offset = (tip if tip > 0.02 else abs(v[k]) + 0.03) - TCP_UP
        op = R.T @ (d.xipos[f7] - d.xipos[f8])
        op -= self.AX * (op @ self.AX)
        self.OPEN = op / (np.linalg.norm(op) + 1e-12)   # direction the fingers move
        self.SIDE = np.cross(self.AX, self.OPEN)

    def _build(self, xml_path):
        spec = mujoco.MjSpec.from_file(xml_path)
        try:
            link6 = spec.body("link6")
        except Exception:
            link6 = spec.find_body("link6")
        up = np.zeros(3)
        up[(self.axis_index + 1) % 3] = 1.0
        zc, yc = -self.AX, up
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, np.column_stack([np.cross(yc, zc), yc, zc]).flatten())
        link6.add_camera(name="wrist_cam", pos=list(self.AX * 0.02 + up * 0.05), quat=list(quat), fovy=105)
        link6.add_site(name="ft_site")
        for name, kind in (("wrist_force", mujoco.mjtSensor.mjSENS_FORCE),
                           ("wrist_torque", mujoco.mjtSensor.mjSENS_TORQUE)):
            spec.add_sensor(name=name, type=kind, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="ft_site")
        m = spec.compile()
        # elliptic friction cones and a high impratio keep grasped objects from creeping (MuJoCo manipulation advice)
        m.opt.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        m.opt.impratio = 10
        if hasattr(mujoco.mjtEnableBit, "mjENBL_MULTICCD"):   # MuJoCo 3.x; default in 4.x
            m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_MULTICCD)
        self.model, self.data = m, mujoco.MjData(m)
        self._ik_data = mujoco.MjData(m)
        self.cam_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")
        self.site_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, "ft_site")
        self.ee = body_id(m, "link6")

        joints = [joint_id(m, f"joint{i}") for i in range(1, 7)]
        self.qadr = [m.jnt_qposadr[j] for j in joints]
        self.dadr = [m.jnt_dofadr[j] for j in joints]
        self.lo, self.hi = m.jnt_range[joints, 0], m.jnt_range[joints, 1]
        self.arm_act = [self._actuator_for(j) for j in joints]
        if any(a is None for a in self.arm_act):
            raise ValueError("an arm joint has no actuator")
        self.grip = []                              # (actuator, fully-open command)
        for n in ("joint7", "joint8"):
            j = joint_id(m, n)
            a = self._actuator_for(j)
            if a is not None:
                r = m.jnt_range[j]
                self.grip.append((a, r[0] if abs(r[0]) > abs(r[1]) else r[1]))
        # The model's gripper servo is soft (kp 40 N/m): on a 4 cm object it presses with less than 1 N,
        # so the force limit from set_grip_force would never be reached. A stiff servo makes that limit
        # the real squeeze force, like the current limit of a gripper motor.
        for a, _ in self.grip:
            m.actuator_gainprm[a, 0] = GRIP_KP
            m.actuator_biasprm[a, 1] = -GRIP_KP
        self.grip_max = float(min(abs(m.actuator_forcerange[a][1]) if m.actuator_forcelimited[a] else 30.0
                                  for a, _ in self.grip))
        self.max_gap = 2 * max(abs(ov) for _, ov in self.grip)

        fingers = {body_id(m, "link7"), body_id(m, "link8")}
        finger_bodies = set()
        for b in range(m.nbody):                    # fingers and anything attached to them
            p = b
            while p > 0:
                if p in fingers:
                    finger_bodies.add(b)
                    break
                p = m.body_parentid[p]
        self.finger_geom = np.array([m.geom_bodyid[g] in finger_bodies for g in range(m.ngeom)])
        mujoco.mj_resetData(m, self.data)
        mujoco.mj_forward(m, self.data)
        self.home = self.arm_q()

    def _actuator_for(self, joint):
        a = np.where(self.model.actuator_trnid[:, 0] == joint)[0]
        return int(a[0]) if len(a) else None

    # ---------- state ----------
    def arm_q(self):
        return np.array([self.data.qpos[a] for a in self.qadr])

    def tcp(self, d=None):
        """Grasp point (world) and wrist rotation."""
        d = self.data if d is None else d
        R = d.xmat[self.ee].reshape(3, 3)
        return d.xpos[self.ee] + R @ (self.AX * self.tcp_offset), R

    # ---------- inverse kinematics ----------
    def _orientation_error(self, R, open_dir):
        """Rotation (rad) still needed: gripper pointing down, and optionally fingers along open_dir."""
        if open_dir is None:
            ax = R @ self.AX
            c = np.cross(ax, DOWN)
            sn = np.linalg.norm(c)
            if sn < 1e-9:
                c, sn = np.array([1.0, 0, 0]), 1.0
            return c / sn * np.arctan2(sn, float(ax @ DOWN))
        Rd = (np.column_stack([DOWN, open_dir, np.cross(DOWN, open_dir)])
              @ np.column_stack([self.AX, self.OPEN, self.SIDE]).T)
        q = np.zeros(4)
        mujoco.mju_mat2Quat(q, (Rd @ R.T).flatten())
        w = np.zeros(3)
        mujoco.mju_quat2Vel(w, q, 1.0)
        return w

    def _ik_from(self, target, q0, open_dir, iters=250):
        """Damped least squares from one start configuration."""
        m, d = self.model, self._ik_data
        q = np.array(q0, float)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        for _ in range(iters):
            for k, a in enumerate(self.qadr):
                d.qpos[a] = q[k]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            p, R = self.tcp(d)
            e_pos = target - p
            e_ori = self._orientation_error(R, open_dir)
            if np.linalg.norm(e_pos) < 1e-3 and np.linalg.norm(e_ori) < 0.03:
                break
            mujoco.mj_jac(m, d, jp, jr, p, self.ee)
            J = np.vstack([jp[:, self.dadr], 0.5 * jr[:, self.dadr]])
            err = np.concatenate([e_pos, 0.5 * e_ori])
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), err)
            q = np.clip(q + np.clip(dq, -0.1, 0.1), self.lo, self.hi)
        return q, np.linalg.norm(e_pos), np.linalg.norm(e_ori)

    def solve_ik(self, target, q_prev, open_dir=None, restarts=12):
        """Best of: start at q_prev, plus random restarts. Prefers solutions close to q_prev."""
        best = None
        starts = [q_prev] + [self.rng.uniform(self.lo, self.hi) for _ in range(restarts)]
        for i, q0 in enumerate(starts):
            q, ep, eo = self._ik_from(np.asarray(target, float), q0, open_dir)
            cost = ep + 0.05 * eo + 0.005 * np.linalg.norm(q - q_prev)
            if best is None or cost < best[0]:
                best = (cost, q, ep, eo)
            if i == 0 and ep < 1e-3 and eo < 0.05:
                break
        return best[1], best[2], best[3]

    def plan(self, points, q_start, open_dir=None, tol=0.01, tol_last=0.03):
        """IK for a chain of waypoints; None if any is unreachable."""
        qs, q_prev = [], q_start
        for i, pt in enumerate(points):
            q, ep, eo = self.solve_ik(pt, q_prev, open_dir)
            if ep > (tol_last if i == len(points) - 1 else tol) or eo > 0.2:
                return None, ep
            qs.append(q)
            q_prev = q
        return qs, 0.0

    def scan_poses(self, heights=(0.40, 0.33, 0.26, 0.20, 0.14, 0.10), x=0.30, extra_x=(0.20, 0.40)):
        """Highest reachable top-down view over the table, plus side views at the same height."""
        for z in heights:
            q, ep, eo = self.solve_ik([x, 0.0, z], self.home)
            if ep < 0.02 and eo < 0.1:
                poses = [q]
                for sx in extra_x:
                    q2, ep2, eo2 = self.solve_ik([sx, 0.0, z], q)
                    if ep2 < 0.02 and eo2 < 0.1:
                        poses.append(q2)
                return poses, z
        raise RuntimeError("no reachable top-down scan pose")

    # ---------- motion ----------
    def set_gripper(self, opening):
        """0 = closed, 1 = fully open."""
        for a, ov in self.grip:
            self.data.ctrl[a] = ov * opening

    def set_grip_force(self, force):
        for a, _ in self.grip:
            self.model.actuator_forcelimited[a] = 1
            self.model.actuator_forcerange[a] = [-force, force]

    def move(self, qa, qb, g0, g1, duration):
        """Smooth joint-space move from qa to qb while the gripper goes from g0 to g1."""
        duration /= self.speed
        t0 = self.data.time
        while self.data.time - t0 < duration:
            s = min((self.data.time - t0) / duration, 1.0)
            s_smooth = s * s * (3 - 2 * s)
            for a, val in zip(self.arm_act, qa + s_smooth * (qb - qa)):
                self.data.ctrl[a] = val
            self.set_gripper(g0 + s * (g1 - g0))
            for _ in range(10):
                mujoco.mj_step(self.model, self.data)
            for hook in self.step_hooks:
                hook()

    def hold(self, q, gripper, duration):
        self.move(q, q, gripper, gripper, duration)

    # ---------- force/torque sensing ----------
    def wrench(self):
        """Force and torque at the wrist sensor, in world coordinates."""
        R = self.data.site_xmat[self.site_id].reshape(3, 3)
        return (R @ self.data.sensor("wrist_force").data.copy(),
                R @ self.data.sensor("wrist_torque").data.copy())

    def wrench_settled(self, q, gripper):
        """Hold still, then average the sensor over 0.2 s."""
        self.hold(q, gripper, 0.8)
        fs, ts = [], []
        for _ in range(10):
            self.hold(q, gripper, 0.02 * self.speed)
            f, t = self.wrench()
            fs.append(f)
            ts.append(t)
        return np.mean(fs, axis=0), np.mean(ts, axis=0)

    def gripper_com(self):
        """Centre of mass of wrist + fingers relative to the sensor (moves when the fingers close)."""
        return self.data.subtree_com[self.ee] - self.data.site_xpos[self.site_id]

    def tare(self, q):
        f, t = self.wrench_settled(q, 1.0)
        return f, t, self.gripper_com()

    def object_wrench(self, tare, f1, t1):
        """Force and torque caused by the held object only: the shift of the gripper's own weight
        (fingers closing) is predicted from the robot model and removed."""
        f0, t0, c0 = tare
        df = f1 - f0
        dt = (t1 - t0) - (np.cross(self.gripper_com(), f0) - np.cross(c0, f0))
        return df, dt

    def load_point(self, df, dt):
        """Horizontal position where the measured load acts (world), from torque = r x F."""
        r = np.cross(df, dt) / max(df @ df, 1e-9)
        return self.data.site_xpos[self.site_id][:2] + r[:2]

    def finger_force(self, geoms):
        """Mean normal force between the fingers and the given geoms (N)."""
        total, f6 = 0.0, np.zeros(6)
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            g1, g2 = int(c.geom1), int(c.geom2)
            if (self.finger_geom[g1] and g2 in geoms) or (self.finger_geom[g2] and g1 in geoms):
                mujoco.mj_contactForce(self.model, self.data, i, f6)
                total += abs(f6[0])
        return total / 2
