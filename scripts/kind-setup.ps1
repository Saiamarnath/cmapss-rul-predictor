# Build the image, create a kind cluster, deploy. Safe to run again.
# powershell -ExecutionPolicy Bypass -File scripts/kind-setup.ps1
$ErrorActionPreference = "Stop"
$Cluster = "ada"
$Image = "ada-ops:0.1.0"

# Windows PowerShell doesn't stop when a native command fails, so check each one.
function Invoke-Step([string]$Command) {
    Write-Host "> $Command" -ForegroundColor Cyan
    Invoke-Expression $Command
    if ($LASTEXITCODE -ne 0) { throw "Failed: $Command" }
}

Invoke-Step "docker build -t $Image ."
if (-not (kind get clusters | Select-String -SimpleMatch -Quiet $Cluster)) {
    Invoke-Step "kind create cluster --name $Cluster --config scripts/kind-config.yaml"
}
Invoke-Step "kind load docker-image $Image --name $Cluster"
Invoke-Step "kubectl --context kind-$Cluster apply -f k8s/"
Invoke-Step "kubectl --context kind-$Cluster -n ada rollout status deployment/ada-api --timeout=300s"
Write-Host "Ready. Next: kubectl -n ada port-forward svc/ada-api 8000:80" -ForegroundColor Green
