# Ball + person detector for CVAT auto-annotation.
#
# Runs a COCO-pretrained Ultralytics YOLO model once on the full frame
# (person + sports ball), then again on overlapping tiles for the ball class
# only, because a football in a wide venue camera is often < 15 px and gets
# lost when the whole frame is downscaled. Results are merged with NMS.

import os

import numpy as np
import torch
from torchvision.ops import batched_nms
from ultralytics import YOLO

COCO_PERSON = 0
COCO_SPORTS_BALL = 32
LABELS = {COCO_PERSON: "person", COCO_SPORTS_BALL: "ball"}


def _tile_origins(length, tile, stride):
    if length <= tile:
        return [0]
    origins = list(range(0, length - tile, stride))
    origins.append(length - tile)
    return origins


class ModelHandler:
    def __init__(self):
        self.imgsz = int(os.environ.get("IMGSZ", "1280"))
        self.tile = int(os.environ.get("BALL_TILE", "640"))  # 0 disables tiling
        self.tile_imgsz = int(os.environ.get("BALL_TILE_IMGSZ", "960"))
        self.overlap = float(os.environ.get("BALL_TILE_OVERLAP", "0.25"))
        self.max_balls = int(os.environ.get("MAX_BALLS", "0"))  # 0 = keep all
        self.device = 0 if torch.cuda.is_available() else "cpu"
        self.half = torch.cuda.is_available()
        self.model = YOLO(os.environ.get("MODEL_WEIGHTS", "yolo26x.pt"))

    def _predict(self, source, imgsz, classes, conf):
        return self.model.predict(
            source,
            imgsz=imgsz,
            classes=classes,
            conf=conf,
            device=self.device,
            half=self.half,
            max_det=300,
            verbose=False,
        )

    def detect(self, bgr, threshold):
        """Returns (boxes xyxy, scores, coco class ids) as numpy arrays."""
        h, w = bgr.shape[:2]
        full = self._predict(bgr, self.imgsz, [COCO_PERSON, COCO_SPORTS_BALL], threshold)[0].boxes
        boxes, scores, classes = [full.xyxy], [full.conf], [full.cls]

        if self.tile > 0 and max(h, w) > self.tile:
            stride = max(1, int(self.tile * (1 - self.overlap)))
            crops, offsets = [], []
            for y in _tile_origins(h, self.tile, stride):
                for x in _tile_origins(w, self.tile, stride):
                    crops.append(np.ascontiguousarray(bgr[y : y + self.tile, x : x + self.tile]))
                    offsets.append((x, y))
            tiled = self._predict(crops, self.tile_imgsz, [COCO_SPORTS_BALL], threshold)
            for res, (x, y) in zip(tiled, offsets):
                b = res.boxes
                boxes.append(b.xyxy + b.xyxy.new_tensor([x, y, x, y]))
                scores.append(b.conf)
                classes.append(b.cls)

        boxes = torch.cat(boxes).float()
        scores = torch.cat(scores).float()
        classes = torch.cat(classes).long()
        keep = batched_nms(boxes, scores, classes, 0.5)
        boxes, scores, classes = boxes[keep], scores[keep], classes[keep]

        if self.max_balls > 0:
            ball_idx = torch.nonzero(classes == COCO_SPORTS_BALL).flatten()
            drop = ball_idx[torch.argsort(scores[ball_idx], descending=True)[self.max_balls :]]
            mask = torch.ones_like(scores, dtype=torch.bool)
            mask[drop] = False
            boxes, scores, classes = boxes[mask], scores[mask], classes[mask]

        return boxes.cpu().numpy(), scores.cpu().numpy(), classes.cpu().numpy()

    def infer(self, image, threshold):
        """PIL RGB image -> CVAT detector results."""
        bgr = np.ascontiguousarray(np.asarray(image)[:, :, ::-1])
        h, w = bgr.shape[:2]
        boxes, scores, classes = self.detect(bgr, threshold)

        results = []
        for (x1, y1, x2, y2), score, cls in zip(boxes, scores, classes):
            results.append(
                {
                    "confidence": str(float(score)),
                    "label": LABELS[int(cls)],
                    "points": [
                        max(int(round(x1)), 0),
                        max(int(round(y1)), 0),
                        min(int(round(x2)), w),
                        min(int(round(y2)), h),
                    ],
                    "type": "rectangle",
                }
            )
        return results
