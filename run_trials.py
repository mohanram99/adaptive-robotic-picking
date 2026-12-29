#!/usr/bin/env python3
"""Run pick-and-place trials and save the results.

Examples
  python run_trials.py --model-dir ~/piper_ws/src/agilex_piper_mujoco/models/agilex_piper --objects 1-3
  python run_trials.py ... --detector yolo --repeats 3 --name yolo
  python run_trials.py ... --objects 8 --fixed-force 1 --name fixed_1N        (force adaptation off)
  python run_trials.py ... --objects 1-19 --grasp grconvnet --name learned        (learned grasp)
  python run_trials.py ... --objects 11-19 --name shapes                       (level 4: arbitrary shapes)
"""
import argparse
import os

import numpy as np

from adaptive_pick.objects import NAMES, parse_selection


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=os.environ.get("PIPER_MODEL_DIR"), required=not os.environ.get("PIPER_MODEL_DIR"))
    ap.add_argument("--objects", default="1-10", help="e.g. 1-3, 8-10 or 2,9")
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--detector", choices=["gt", "yolo"], default="gt",
                    help="gt = simulator ground truth, yolo = trained model")
    ap.add_argument("--weights", default="models/object_detector.pt")
    ap.add_argument("--grasp", choices=["analytic", "grconvnet"], default="analytic",
                    help="analytic = centre of the top surface, grconvnet = learned grasp (GR-ConvNet)")
    ap.add_argument("--grasp-weights", default="models/grconvnet_jacquard_d.pt")
    ap.add_argument("--speed", type=float, default=1.6)
    ap.add_argument("--start-force", type=float, default=1.0)
    ap.add_argument("--fixed-force", type=float, default=0.0, help="> 0 turns force adaptation off")
    ap.add_argument("--no-com", action="store_true", help="turn the centre-of-mass re-grasp off")
    ap.add_argument("--no-place", action="store_true")
    ap.add_argument("--clearance", type=float, default=0.001, help="lowest fingertip height above the table (m)")
    ap.add_argument("--scan-z", type=float, default=0.0, help="force the scan height (m)")
    ap.add_argument("--name", default="", help="label for the output files (default: detector name)")
    ap.add_argument("--out", default="results")
    ap.add_argument("--video", action="store_true", help="record results/<name>.mp4")
    args = ap.parse_args()

    name = args.name or args.detector
    yolo = None
    if args.detector == "yolo":
        # PyTorch is loaded before MuJoCo is imported (see adaptive_pick/detection.py)
        from adaptive_pick.detection import YoloDetector
        yolo = YoloDetector(args.weights)
        names = [yolo.model.names[k] for k in sorted(yolo.model.names)]
        if names != NAMES[:len(names)]:
            raise SystemExit(f"YOLO classes {names} do not match the objects {NAMES}")
        unknown = [NAMES[i] for i in parse_selection(args.objects) if i >= len(names)]
        if unknown:
            raise SystemExit(f"the YOLO model was not trained on {unknown}: use --detector gt, "
                             "or retrain it with make_dataset.py")
    grasp_net = None
    if args.grasp == "grconvnet":
        from adaptive_pick.grasp_net import GraspNet          # also PyTorch, also before MuJoCo
        grasp_net = GraspNet(args.grasp_weights)
    from adaptive_pick.evaluation import save_csv, summary
    from adaptive_pick.grasping import AdaptivePicker, Settings
    from adaptive_pick.perception import Camera, GroundTruthDetector
    from adaptive_pick.robot import Robot
    from adaptive_pick.scene import object_geoms, write_scene
    from adaptive_pick.video import Recorder

    robot = Robot(write_scene(args.model_dir), speed=args.speed, seed=args.seed)
    camera = Camera(robot)
    picker_settings = Settings(args.start_force, args.fixed_force, not args.no_com, not args.no_place,
                               args.clearance, args.scan_z)
    os.makedirs(args.out, exist_ok=True)
    recorder = Recorder(robot, os.path.join(args.out, f"{name}.mp4")) if args.video else None

    detector = yolo or GroundTruthDetector(object_geoms(robot.model))
    picker = AdaptivePicker(robot, camera, detector, picker_settings, recorder, grasp_net)

    print(f"fingertip {robot.tip * 100:.1f} cm from the wrist | scan height {picker.scan_z:.2f} m, "
          f"{len(picker.views)} views | gripper max {robot.grip_max:.0f} N, opening {robot.max_gap * 100:.1f} cm")
    print(f"detector {args.detector} | force {'fixed %.1f N' % args.fixed_force if args.fixed_force else 'adaptive'} "
          f"| centre-of-mass re-grasp {'off' if args.no_com else 'on'} | grasp {args.grasp}")

    results = []
    trial = 0
    for rep in range(args.repeats):
        for i in parse_selection(args.objects):
            trial += 1
            rng = np.random.default_rng([args.seed, rep, i])     # same object poses for every configuration
            results.append(picker.run(i, trial, rng))

    if recorder:
        recorder.close()
    csv_path = os.path.join(args.out, f"{name}.csv")
    save_csv(results, csv_path)
    print("=" * 90)
    print(summary(results))
    print("saved:", csv_path)


if __name__ == "__main__":
    main()
