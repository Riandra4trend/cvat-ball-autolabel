# Start CVAT with serverless (auto-annotation) support.
# UI: http://localhost:8180  (8080/8090 = cctv-vision, 8081 = Finly expo)
# Usage:  .\start-cvat.ps1          -> start
#         .\start-cvat.ps1 stop     -> stop (data is kept in Docker volumes)
param([ValidateSet('up', 'stop')] [string]$Action = 'up')

$cvat = 'C:\Users\riand\Project\AI\cvat'
$files = @(
    '-f', "$cvat\docker-compose.yml",
    '-f', "$cvat\components\serverless\docker-compose.serverless.yml",
    '-f', "$cvat\docker-compose.override.yml"
)

if ($Action -eq 'up') {
    docker compose --project-directory $cvat @files up -d
    Write-Host 'CVAT: http://localhost:8180'
} else {
    docker compose --project-directory $cvat @files stop
}
