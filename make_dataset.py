#!/usr/bin/env python3
"""Generate a labelled YOLO dataset of the test objects, seen from the wrist camera at the scan poses.

Each image holds 0-3 objects at random positions (elongated ones at random angles) with small colour,
lighting and pose variation. Labels come from the simulator's segmentation image, so nothing is labelled
by hand. Uses the same robot, camera and scan poses as run_trials.py.

  python make_dataset.py --model-dir ~/piper_ws/src/agilex_piper_mujoco/models/agilex_piper
  yolo detect train data=dataset/data.yaml model=yolov8n.pt epochs=40 imgsz=320 device=cpu
"""
import argparse
import os

import cv2
import mujoco
import numpy as np

from adaptive_pick.objects import NAMES, OBJECTS
from adaptive_pick.perception import H, W, Camera
from adaptive_pick.robot import Robot, joint_id
from adaptive_pick.scene import object_geoms, parked_position, write_scene

BOX_COLOURS = [(255, 120, 0), (0, 200, 255), (0, 255, 0), (255, 0, 255), (0, 255, 255),
               (255, 255, 0), (128, 128, 255), (200, 200, 200), (0, 128, 255), (255, 128, 128)]


def render_sample(robot, camera, views, geoms, rng):
    m, d = robot.model, robot.data
    mujoco.mj_resetData(m, d)
    view = views[0] if rng.random() < 0.7 else views[rng.integers(len(views))]
    q = np.clip(view + rng.normal(0, 0.03, 6), robot.lo, robot.hi)
    for a, v in zip(robot.qadr, q):
        d.qpos[a] = v
    for a, open_value in robot.grip:
        d.qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]] = open_value * rng.uniform(0.6, 1.0)
    qpos = [m.jnt_qposadr[joint_id(m, n + "_free")] for n in NAMES]
    for c, o in enumerate(OBJECTS):
        x, y = parked_position(c)
        d.qpos[qpos[c]:qpos[c] + 7] = [x, y, o.z, 1, 0, 0, 0]

    shown, spots = [], []
    n = int(rng.choice([0, 1, 2, 3], p=[0.06, 0.54, 0.28, 0.12]))
    for c in rng.permutation(len(OBJECTS))[:n]:
        for _ in range(60):
            x, y = rng.uniform(0.20, 0.36), rng.choice([-1, 1]) * rng.uniform(0.05, 0.15)
            if all(np.hypot(x - px, y - py) > 0.12 for px, py in spots):
                break
        else:
            continue
        spots.append((x, y))
        shown.append(int(c))
        yaw = rng.uniform(0, 2 * np.pi) if OBJECTS[c].random_yaw else 0.0
        d.qpos[qpos[c]:qpos[c] + 7] = [x, y, OBJECTS[c].z, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

    m.geom_rgba[:] = render_sample.base_rgba
    for c in range(len(OBJECTS)):                       # each class keeps its colour, slightly varied
        for g in geoms[c]:
            m.geom_rgba[g, :3] = np.clip(render_sample.base_rgba[g, :3] + rng.normal(0, 0.06, 3), 0, 1)
    m.geom_rgba[render_sample.table] = [*rng.uniform(0.25, 0.9, 3), 1]
    m.cam_fovy[robot.cam_id] = rng.uniform(100, 110)

    rgb, _, seg = camera.capture()
    is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    boxes = []
    for c in shown:
        mask = is_geom & np.isin(seg[..., 0], geoms[c])
        if mask.sum() >= 60:
            ys, xs = np.nonzero(mask)
            boxes.append((c, int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
    img = rgb.astype(np.float32) * rng.uniform(0.7, 1.3) + rng.uniform(-25, 25)
    img = np.clip(img + rng.normal(0, 4, img.shape), 0, 255).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR), boxes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.environ.get("PIPER_MODEL_DIR"), required=not os.environ.get("PIPER_MODEL_DIR"))
    ap.add_argument("--out", default="dataset")
    ap.add_argument("--n-train", type=int, default=1500)
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scan-z", type=float, default=0.0, help="force the scan height (m)")
    args = ap.parse_args()

    robot = Robot(write_scene(args.model_dir), seed=args.seed)
    camera = Camera(robot)
    views, z = robot.scan_poses(heights=(args.scan_z,)) if args.scan_z else robot.scan_poses()
    print(f"scan height {z:.2f} m, {len(views)} views")
    geoms = object_geoms(robot.model)
    render_sample.base_rgba = robot.model.geom_rgba.copy()
    render_sample.table = mujoco.mj_name2id(robot.model, mujoco.mjtObj.mjOBJ_GEOM, "table_top")
    rng = np.random.default_rng(args.seed)

    for split in ("train", "val"):
        os.makedirs(f"{args.out}/images/{split}", exist_ok=True)
        os.makedirs(f"{args.out}/labels/{split}", exist_ok=True)
    os.makedirs(f"{args.out}/preview", exist_ok=True)
    for split, total in (("train", args.n_train), ("val", args.n_val)):
        counts = [0] * len(NAMES)
        for i in range(total):
            img, boxes = render_sample(robot, camera, views, geoms, rng)
            name = f"{split}_{i:05d}"
            cv2.imwrite(f"{args.out}/images/{split}/{name}.jpg", img)
            with open(f"{args.out}/labels/{split}/{name}.txt", "w") as f:
                for c, x0, y0, x1, y1 in boxes:
                    f.write(f"{c} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}\n")
                    counts[c] += 1
            if split == "train" and i < 12:
                for c, x0, y0, x1, y1 in boxes:
                    cv2.rectangle(img, (x0, y0), (x1, y1), BOX_COLOURS[c % len(BOX_COLOURS)], 2)
                    cv2.putText(img, NAMES[c], (x0, max(14, y0 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, BOX_COLOURS[c % len(BOX_COLOURS)], 2)
                cv2.imwrite(f"{args.out}/preview/preview_{i:02d}.jpg", img)
            if (i + 1) % 100 == 0:
                print(f"{split}: {i + 1}/{total}", flush=True)
        print(f"{split}: objects per class", dict(zip(NAMES, counts)))

    with open(f"{args.out}/data.yaml", "w") as f:
        f.write(f"path: {os.path.abspath(args.out)}\ntrain: images/train\nval: images/val\nnames:\n")
        for i, n in enumerate(NAMES):
            f.write(f"  {i}: {n}\n")
    print("done:", args.out)


if __name__ == "__main__":
    main()
