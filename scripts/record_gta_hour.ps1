param(
    [Parameter(Mandatory=$true)] [int]$RegionLeft,
    [Parameter(Mandatory=$true)] [int]$RegionTop,
    [Parameter(Mandatory=$true)] [int]$RegionWidth,
    [Parameter(Mandatory=$true)] [int]$RegionHeight,
    [string]$Mapping = "controller.local.json",
    [string]$OutputFolder = "recordings/gta_hour",
    [int]$ControllerIndex = 0,
    [int]$Segments = 12,
    [int]$SecondsPerSegment = 300
)

New-Item -ItemType Directory -Force -Path $OutputFolder | Out-Null

Write-Host "Starting GTA-style dataset collection..." -ForegroundColor Cyan
Write-Host "Output folder: $OutputFolder"
Write-Host "Segments: $Segments"
Write-Host "Seconds per segment: $SecondsPerSegment"
Write-Host "Total planned minutes: $([math]::Round(($Segments * $SecondsPerSegment) / 60, 1))"
Write-Host ""

for ($i = 1; $i -le $Segments; $i++) {
    $name = "drive{0:D2}.npz" -f $i
    $path = Join-Path $OutputFolder $name

    Write-Host "============================================================" -ForegroundColor DarkGray
    Write-Host "Recording segment $i of $Segments -> $name" -ForegroundColor Yellow
    Write-Host "Press Ctrl+C inside the recorder if you need to stop early." -ForegroundColor DarkYellow

    remoteplay record $path `
        --region $RegionLeft $RegionTop $RegionWidth $RegionHeight `
        --seconds $SecondsPerSegment `
        --mapping $Mapping `
        --index $ControllerIndex

    if ($i -lt $Segments) {
        Write-Host "Short pause before the next segment..." -ForegroundColor Cyan
        Start-Sleep -Seconds 3
    }
}

Write-Host "All planned recording segments are complete." -ForegroundColor Green
