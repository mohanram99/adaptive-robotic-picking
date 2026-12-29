"""Object detections, and the YOLO detector.

This module does not import MuJoCo: PyTorch has to finish loading before MuJoCo's OpenGL renderer
starts, otherwise the two can clash over shared libraries and crash."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Detection:
    cls: int                    # class index (see objects.NAMES)
    conf: float
    box: tuple                  # x0, y0, x1, y1 in pixels
    mask: np.ndarray = None     # exact object pixels if the detector provides them


class YoloDetector:
    """Trained YOLO model on the RGB image only."""

    def __init__(self, weights, conf=0.25, imgsz=320):
        from ultralytics import YOLO
        self.model = YOLO(weights)
        self.conf, self.imgsz = conf, imgsz
        # one prediction now, so PyTorch finishes loading before the MuJoCo renderer starts
        self.model.predict(np.zeros((480, 640, 3), np.uint8), imgsz=imgsz, verbose=False)

    def detect(self, rgb, seg=None):
        bgr = np.ascontiguousarray(rgb[..., ::-1])
        r = self.model.predict(bgr, imgsz=self.imgsz, conf=self.conf, verbose=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy().astype(int)
        return [Detection(int(c), float(p), tuple(int(v) for v in b)) for b, p, c in zip(boxes, confs, classes)]
