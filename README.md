# Adaptive robotic picking with YOLO, learned grasping and force feedback

A simulated AgileX PIPER arm recognises 19 different objects with its wrist camera, decides **where** to grasp
them, and uses a wrist force/torque sensor to decide **how hard** to hold them.

![Star, dumbbell and L-bracket being picked and placed](docs/demo.gif)

*Star and dumbbell with the analytic grasp, L-bracket with GR-ConvNet. MuJoCo simulation, 3x speed.*

| Objects | Recognised by YOLO | Placed, analytic grasp | Placed, GR-ConvNet |
|---|---|---|---|
| 19 | 126 / 126 | **50 / 57 (88 %)** | 43 / 57 (75 %) |

**Skills shown:** synthetic data generation, object detection, RGB-D perception and 3D localisation, classical and
learned grasp planning, force/torque feedback, inverse kinematics, experiment design and failure analysis.

**Tools:** Python, PyTorch, Ultralytics YOLOv8, MuJoCo, OpenCV, NumPy.

## How it works

```mermaid
flowchart LR
    A[Wrist camera<br/>RGB + depth] --> B[YOLOv8<br/>class + box]
    B --> C[3D localisation<br/>from depth]
    C --> D[Grasp planner<br/>analytic or GR-ConvNet]
    D --> E[Grip + test lift]
    E --> F[Force/torque sensor<br/>weight, slip, centre of mass]
    F -->|slip| E
    F -->|off centre| D
    F --> G[Carry and place]
```

1. **Recognise:** YOLOv8n gives the class and box. The class also sets limits, such as a gentle grip for the cup.
2. **Localise:** depth pixels inside the box become 3D points in the robot frame.
3. **Plan the grasp:** two planners are compared on identical trials.
   - **Analytic:** centre of the top surface, gripper angle from PCA.
   - **GR-ConvNet** (Kumra et al., IROS 2020): scores every pixel of a top-down height map. Pretrained weights,
     not retrained.
4. **Adapt the grip:** lift 2 cm, weigh the object, grip with 6x its weight up to the limit, squeeze harder if it
   slips, re-grasp if the centre of mass is more than 1.2 cm off.
5. **Place:** lower until the sensor shows the table carrying the weight, then open.

## Detector

Trained only on synthetic images that the simulator labels automatically.

| Training images | Validation images | Classes | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|---|---|
| 2,500 | 400 | 19 | 0.984 | 0.916 | 0.98 | 0.96 |

## Results

19 objects x 3 positions, YOLO detection, the same positions for both planners.

| | Analytic | GR-ConvNet |
|---|---|---|
| Picked | 54 / 57 (95 %) | 45 / 57 (79 %) |
| **Placed upright** | **50 / 57 (88 %)** | **43 / 57 (75 %)** |
| Placed, simple objects | 27 / 30 (90 %) | 22 / 30 (73 %) |
| Placed, arbitrary shapes | 23 / 27 (85 %) | 21 / 27 (78 %) |
| Cycle time, simulated (ground-truth detection) | 23.6 s | 28.6 s |

**Force feedback compared with a fixed grip**

| Object | Fixed grip | Adaptive grip |
|---|---|---|
| Heavy block (600 g) | 1 N: 0 / 3 picked | 3 / 3 placed |
| Fragile cup | 10 N: over the force limit 3 / 3 | 3 / 3 placed |

**Why trials failed**

- **Analytic:** round objects rolled after release (lying can, dumbbell), the top centre was a poor grasp point
  (L-bracket, wedge), and one bottle was out of reach.
- **GR-ConvNet:** it often grasps near an edge, and on round objects the fingers slip off.

## Conclusion

- **The simple geometric planner was better overall** (88 % against 75 % placed). A pretrained grasp network was not
  automatically better on objects it had never seen.
- **The planners fail on different objects.** GR-ConvNet was better on the wedge, the analytic planner on round
  objects and the star. Choosing the planner by object class is the obvious next step.
- **Vision alone is not enough.** The cube and the heavy block look alike; only the force sensor tells them apart.
- **Targets:** success of at least 85 % was reached. A cycle time under 15 s was not, mainly because of the settling
  and weighing steps.

With 57 trials per planner, the difference is an indication, not a statistical proof.

## Limitations and next steps

- Simulation only. YOLO has seen only synthetic images, and slip is read from the simulator, not a tactile sensor.
- One object at a time, grasped from above, three positions per object.
- Next: a hybrid planner, faster cycles, ROS 2 integration, and randomised mass and friction.

## Run it

You need the PIPER model from the `agilex_piper_mujoco` repository (not included).

```bash
pip install -r requirements.txt
export PIPER_MODEL_DIR=/path/to/agilex_piper_mujoco/models/agilex_piper
python run_trials.py --objects 1-19 --repeats 3 --detector yolo --weights models/object_detector.pt --name analytic --video
python run_trials.py --objects 1-19 --repeats 3 --detector yolo --weights models/object_detector.pt --grasp grconvnet --name learned --video
```

## My contribution

- Defined the project: adaptive picking with YOLO, from simple objects to arbitrary shapes
- Set up the simulation environment (Ubuntu, MuJoCo, PIPER model)
- Generated the synthetic dataset and trained the 19-class YOLO detector
- Ran the experiments: both grasp planners, 57 trials each, and the fixed-force comparisons
- Checked the results and compared where each planner fails
- Directed AI-assisted development of the code, and tested and verified it

## Credits and licence

- GR-ConvNet: S. Kumra, S. Joshi, F. Sahin, "Antipodal Robotic Grasping using Generative Residual Convolutional
  Neural Network", IROS 2020, https://github.com/skumra/robotic-grasping. Licence in `third_party/`.
- Ultralytics YOLOv8 and MuJoCo.
- AI assistance: Claude (Anthropic) wrote most of the simulation code. The code was run, tested and verified, and
  all results come from my own simulation runs.
- Licence: AGPL-3.0, see `LICENSE`.
