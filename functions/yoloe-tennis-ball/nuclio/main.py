import base64
import io
import json
import math
import os

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLOE

MODEL_PATH = "/opt/nuclio/yoloe-26x-seg.pt"
PROMPT_PATH = "/opt/nuclio/tennis_ball_prompt.npz"

# Tiled inference at native resolution: 4K full-court frames contain 5-30 px balls that vanish
# when the whole frame is downscaled to the network input size.
TILE = int(os.environ.get("TB_TILE", 640))
IMGSZ = int(os.environ.get("TB_IMGSZ", 640))
OVERLAP = float(os.environ.get("TB_OVERLAP", 0.25))
BATCH = int(os.environ.get("TB_BATCH", 16))
RAW_MIN = float(os.environ.get("TB_RAW_MIN", 0.01))
DEFAULT_THRESHOLD = 0.5

# Regions to skip, as fractions of the frame size: the roof strip at the top and the burned-in
# BINABOLA overlay (minimap panel and logo), whose coloured circles look like balls to the model.
# Set TB_EXCLUDE='[]' for footage without the overlay.
SKIP_TOP = float(os.environ.get("TB_SKIP_TOP", 160 / 2160))
EXCLUDE = json.loads(
    os.environ.get(
        "TB_EXCLUDE",
        json.dumps(
            [
                [3360 / 3840, 920 / 2160, 3785 / 3840, 1810 / 2160],
                [3070 / 3840, 1905 / 2160, 3705 / 3840, 2015 / 2160],
            ]
        ),
    )
)

# Maps raw YOLOE scores to the probability that a box is a real ball. Logistic fit on
# ln(score) against 85 hand-verified detections from task 24; p = 0.5 at raw ~= 0.034.
CAL_A, CAL_B = 2.653, 8.948


def calibrate(raw):
    return 1.0 / (1.0 + math.exp(-(CAL_A * math.log(max(raw, 1e-6)) + CAL_B)))


def init_context(context):
    context.logger.info("Init context...  0%")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = YOLOE(MODEL_PATH)
    model.load_prompt_embeddings(PROMPT_PATH)
    model.to(device)
    # warm-up so the first real request does not pay for CUDA initialisation
    model.predict(np.zeros((TILE, TILE, 3), dtype=np.uint8), imgsz=IMGSZ, verbose=False,
                  quantize=16 if device == "cuda" else None)
    context.user_data.model = model
    context.user_data.quantize = 16 if device == "cuda" else None
    context.logger.info(f"Init context...100% (device: {device})")


def _axis_origins(length, start, tile, stride):
    if length - start <= tile:
        return [start]
    origins = list(range(start, length - tile + 1, stride))
    if origins[-1] != length - tile:
        origins.append(length - tile)
    return origins


def _suppress(boxes, scores, iomin=0.5):
    """Greedy NMS on intersection-over-smaller-box, which also removes nested duplicates."""
    order = np.argsort(-scores)
    keep = []
    for i in order:
        x1, y1, x2, y2 = boxes[i]
        area_i = (x2 - x1) * (y2 - y1)
        duplicate = False
        for j in keep:
            ix = min(x2, boxes[j][2]) - max(x1, boxes[j][0])
            iy = min(y2, boxes[j][3]) - max(y1, boxes[j][1])
            if ix > 0 and iy > 0:
                area_j = (boxes[j][2] - boxes[j][0]) * (boxes[j][3] - boxes[j][1])
                if ix * iy / max(min(area_i, area_j), 1e-6) > iomin:
                    duplicate = True
                    break
        if not duplicate:
            keep.append(i)
    return keep


def detect(model, quantize, rgb):
    h, w = rgb.shape[:2]
    bgr = np.ascontiguousarray(rgb[:, :, ::-1])
    stride = max(1, int(TILE * (1 - OVERLAP)))
    y0 = int(round(SKIP_TOP * h))
    origins = [(x, y) for y in _axis_origins(h, y0, TILE, stride) for x in _axis_origins(w, 0, TILE, stride)]
    excluded = [(fx1 * w, fy1 * h, fx2 * w, fy2 * h) for fx1, fy1, fx2, fy2 in EXCLUDE]

    boxes, scores = [], []
    for i in range(0, len(origins), BATCH):
        batch = origins[i:i + BATCH]
        tiles = [np.ascontiguousarray(bgr[y:y + TILE, x:x + TILE]) for x, y in batch]
        preds = model.predict(tiles, imgsz=IMGSZ, conf=RAW_MIN, verbose=False, max_det=100,
                              quantize=quantize)
        for (ox, oy), pred in zip(batch, preds):
            th, tw = pred.orig_shape
            for (x1, y1, x2, y2), s in zip(pred.boxes.xyxy.tolist(), pred.boxes.conf.tolist()):
                # a box cut by an interior tile edge is seen whole by the overlapping neighbour
                if (x1 < 3 and ox > 0) or (y1 < 3 and oy > y0) or \
                   (x2 > tw - 3 and ox + tw < w) or (y2 > th - 3 and oy + th < h):
                    continue
                x1, y1, x2, y2 = x1 + ox, y1 + oy, x2 + ox, y2 + oy
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                if any(ex1 <= cx <= ex2 and ey1 <= cy <= ey2 for ex1, ey1, ex2, ey2 in excluded):
                    continue
                boxes.append([x1, y1, x2, y2])
                scores.append(s)

    if not boxes:
        return []
    boxes, scores = np.array(boxes), np.array(scores)
    return [(boxes[k].tolist(), calibrate(float(scores[k]))) for k in _suppress(boxes, scores)]


def handler(context, event):
    context.logger.info("Run YOLOE-26x tennis ball detector")
    data = event.body
    image = Image.open(io.BytesIO(base64.b64decode(data["image"]))).convert("RGB")
    threshold = float(data.get("threshold") or DEFAULT_THRESHOLD)

    results = []
    for (x1, y1, x2, y2), prob in detect(context.user_data.model, context.user_data.quantize,
                                         np.asarray(image)):
        if prob >= threshold:
            results.append(
                {
                    "confidence": f"{prob:.3f}",
                    "label": "tennis_ball",
                    "points": [x1, y1, x2, y2],
                    "type": "rectangle",
                    "attributes": [{"name": "review_status", "value": "needs review"}],
                }
            )

    return context.Response(
        body=json.dumps(results), headers={}, content_type="application/json", status_code=200
    )
