# YOLOE-26x tennis ball detector (tiled 4K)

Nuclio detector for CVAT that finds tennis balls in fixed full-court 4K footage.

- Model: Ultralytics YOLOE-26x (open-vocabulary), prompted with the text "tennis ball".
  The prompt embedding is precomputed in `nuclio/tennis_ball_prompt.npz`, so the container
  does not need the CLIP text encoder.
- Balls are 5-30 px in a 3840x2160 frame, so the frame is cut into 640 px tiles (25 % overlap)
  and each tile is run at native resolution; boxes are merged across tiles.
- The top roof strip and the burned-in BINABOLA minimap/logo are skipped (the minimap's coloured
  circles otherwise score as balls).
- Output label `tennis_ball` (rectangle) with attribute `review_status = needs review`; the
  calibrated probability is returned as each detection's `confidence`.

## CVAT caveats

- CVAT's lambda manager only accepts integer `number` attributes. A task whose `confidence`
  attribute is `0..1` with step `0.001` makes automatic annotation fail
  (`invalid literal for int() with base 10: '0.001'`) if the function maps an attribute onto it,
  so the function does not declare `confidence`. To store scores in that attribute, insert the
  results server-side (as was done for task 24 / job 62).
- Tasks created from the share (`/home/django/share`) need the share mounted in
  `cvat_worker_annotation` as well, otherwise automatic annotation fails with
  `FileNotFoundError` (see `docker-compose.override.yml`).

## Accuracy

Measured on 13 frames of task 24 (72 hand-verified balls, candidates pooled from five detectors):

| Detector (tiled) | Recall | Precision |
|---|---|---|
| YOLOE-26x "tennis ball", 640 tiles @ 640 (this function, p >= 0.4) | 0.83 | 0.98 |
| YOLO26x Objects365 `tennis ball` class | 0.75 | 0.95 |
| YOLO26x COCO `sports ball` | 0.72 | 0.88 |
| YOLO11x COCO `sports ball` | 0.72 | 0.87 |

Typical misses: balls held in a hand, balls inside a bucket, motion-blurred balls in flight.
Speed: ~1.4 s per 4K frame on an RTX 2060.

## Threshold

`confidence` is calibrated: p = 1 / (1 + exp(-(2.653 ln(raw) + 8.948))), fit on the verified
detections above. The CVAT default threshold 0.5 corresponds to a raw YOLOE score of ~0.034;
use 0.3-0.4 for more recall.

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `TB_TILE` / `TB_IMGSZ` | 640 / 640 | tile size in pixels / network input size |
| `TB_OVERLAP` | 0.25 | tile overlap |
| `TB_SKIP_TOP` | 0.074 | fraction of the frame height skipped at the top |
| `TB_EXCLUDE` | BINABOLA minimap + logo | JSON list of `[x1, y1, x2, y2]` boxes as fractions of the frame; `[]` for footage without the overlay |

## Deploy

```bash
./deploy.sh /path/to/nuctl-1.16.3-linux-amd64
```

`deploy.sh` runs `nuctl` inside the `nuclio` dashboard container, so it works from Git Bash on
Windows. On Linux, running `serverless/deploy_gpu.sh <path to this folder>` from your CVAT checkout
works as well.
