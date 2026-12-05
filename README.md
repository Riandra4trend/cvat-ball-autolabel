# CVAT ball auto-labelling integration

Private integration source for running tiled ball detectors as CVAT Nuclio functions. `functions/yolo-ball/` contains the ball/person handler and GPU function configuration; `functions/yoloe-tennis-ball/` is a YOLOE-26x tennis ball detector for 4K court footage with its own README and `deploy.sh`; `bakeoff/bakeoff.py` compares detection settings against locally supplied video frames.

CVAT, Nuclio, Ultralytics, and pretrained models are third-party projects. This repository does not contain or claim authorship of the upstream CVAT application. Review their licences before commercial use or redistribution.

## Prerequisites and local setup

Use Docker with Docker Compose, a separate upstream CVAT checkout with serverless components, and NVIDIA GPU support for the supplied GPU function. Follow the [CVAT automatic-annotation installation guide](https://docs.cvat.ai/docs/administration/community/advanced/installation_automatic_annotation/) for the compatible serverless/Nuclio setup.

The current PowerShell scripts contain a workstation-specific `$cvat` path. Set that path in `start-cvat.ps1` and `deploy-models.ps1` to your separate CVAT checkout before running them. The start script expects these three files in that checkout:

- `docker-compose.yml`
- `components/serverless/docker-compose.serverless.yml`
- `docker-compose.override.yml` containing your local port/host overrides

The current script prints `http://localhost:8180`; your compose override must configure that port, or use the port configured in your own checkout. Authentication/accounts must be configured in CVAT itself.

Download the appropriate Windows `nuctl` executable from the [official Nuclio releases](https://github.com/nuclio/nuclio/releases), matching your Nuclio runtime, and place it at `bin/nuctl.exe`. Verify the release artefact before use. That downloaded executable is intentionally excluded from Git.

From this project directory, in PowerShell:

```powershell
.\start-cvat.ps1
.\deploy-models.ps1 ball
```

The function image build downloads the configured YOLO26x model using Ultralytics. It requires network access and enough GPU memory; downloaded weights and generated images stay outside Git. `deploy-models.ps1 yolov7` instead references the YOLOv7 function in your separate upstream CVAT checkout. Deployment here is to your local Docker/Nuclio instance, not a hosted service.

To stop the local stack while keeping its Docker volumes:

```powershell
.\start-cvat.ps1 stop
```

## Benchmark source

`bakeoff/bakeoff.py` expects `python bakeoff.py <video> <out_dir> [n_frames]` inside an environment with its OpenCV/Ultralytics dependencies and the integration mounted at `/work`. It is an environment-specific benchmark, not a standalone packaged CLI. Supply only video you are authorised to process, and keep input footage and output frames private.

## Excluded files

`bin/`, `weights/`, caches, real environment files, runtime databases/uploads, signing keys, model weights and generated build output are excluded. Only integration source, documentation and configuration templates are intended for publication.
