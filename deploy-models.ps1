# Deploy auto-annotation models to CVAT's Nuclio (CVAT must be running first).
# Usage:  .\deploy-models.ps1            -> YOLO26x ball model (GPU) + YOLOv7 (from tutorial)
#         .\deploy-models.ps1 ball       -> only the YOLO26x ball model
#         .\deploy-models.ps1 yolov7     -> only YOLOv7
param([ValidateSet('all', 'ball', 'yolov7')] [string]$Model = 'all')

$root = $PSScriptRoot
$nuctl = "$root\bin\nuctl.exe"
$cvat = 'C:\Users\riand\Project\AI\cvat'

& $nuctl get project cvat --platform local *> $null
if ($LASTEXITCODE -ne 0) { & $nuctl create project cvat --platform local }

function Deploy($path, $file) {
    & $nuctl deploy --project-name cvat --path $path --file $file --platform local `
        --env CVAT_FUNCTIONS_REDIS_HOST=cvat_redis_ondisk `
        --env CVAT_FUNCTIONS_REDIS_PORT=6666 `
        --platform-config '{\"attributes\": {\"network\": \"cvat_cvat\"}}'
    if ($LASTEXITCODE -ne 0) { throw "Deploy failed: $file" }
}

if ($Model -in 'all', 'ball') {
    Deploy "$root\functions\yolo-ball" "$root\functions\yolo-ball\function-gpu.yaml"
}
if ($Model -in 'all', 'yolov7') {
    $y7 = "$cvat\serverless\onnx\WongKinYiu\yolov7\nuclio"
    Deploy $y7 "$y7\function.yaml"
}

& $nuctl get function --platform local
