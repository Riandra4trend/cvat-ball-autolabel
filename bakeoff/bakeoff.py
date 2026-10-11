# Compare ball-detection setups on frames from a real venue video.
# usage: python bakeoff.py <video> <out_dir> [n_frames]
import os
import sys
import time

import cv2

sys.path.insert(0, "/work/functions/yolo-ball")
from model_handler import COCO_SPORTS_BALL, ModelHandler  # noqa: E402

video, out_dir = sys.argv[1], sys.argv[2]
n_frames = int(sys.argv[3]) if len(sys.argv) > 3 else 10
os.makedirs(out_dir, exist_ok=True)

cap = cv2.VideoCapture(video)
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
frames = []
for i in range(n_frames):
    idx = int((i + 0.5) * total / n_frames)
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, f = cap.read()
    if ok:
        frames.append((idx, f))
        cv2.imwrite(os.path.join(out_dir, f"frame_{idx:06d}.jpg"), f)
print(f"video {total} frames, {frames[0][1].shape[1]}x{frames[0][1].shape[0]}, sampled {len(frames)}")

SETUPS = {
    "yolo26x_640_notile": dict(MODEL_WEIGHTS="yolo26x.pt", IMGSZ="640", BALL_TILE="0"),
    "yolo26x_1280_notile": dict(MODEL_WEIGHTS="yolo26x.pt", IMGSZ="1280", BALL_TILE="0"),
    "yolo26x_1280_tiled": dict(MODEL_WEIGHTS="yolo26x.pt", IMGSZ="1280", BALL_TILE="640"),
    "yolo11x_1280_tiled": dict(MODEL_WEIGHTS="yolo11x.pt", IMGSZ="1280", BALL_TILE="640"),
}
THRESH = 0.1

for name, env in SETUPS.items():
    os.environ.update(env)
    h = ModelHandler()
    h.detect(frames[0][1], THRESH)  # warm-up
    t0 = time.time()
    lines = []
    for idx, f in frames:
        boxes, scores, classes = h.detect(f, THRESH)
        ball = sorted(
            [s for s, c in zip(scores, classes) if c == COCO_SPORTS_BALL], reverse=True
        )
        persons = int((classes != COCO_SPORTS_BALL).sum())
        lines.append(f"  frame {idx:6d}: persons={persons:3d} balls={[round(float(s), 2) for s in ball[:5]]}")
        vis = f.copy()
        for (x1, y1, x2, y2), s, c in zip(boxes.astype(int), scores, classes):
            color, thick = ((0, 0, 255), 3) if c == COCO_SPORTS_BALL else ((0, 200, 0), 1)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, thick)
            if c == COCO_SPORTS_BALL:
                cv2.putText(vis, f"{s:.2f}", (x1, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        cv2.imwrite(os.path.join(out_dir, f"{name}_{idx:06d}.jpg"), vis)
    dt = (time.time() - t0) / len(frames)
    print(f"{name}: {dt * 1000:.0f} ms/frame")
    print("\n".join(lines))
    del h
