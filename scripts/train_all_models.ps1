param(
    [string]$DatasetFolder = "recordings/gta_hour",
    [string]$RunsFolder = "runs",
    [int]$Epochs = 10,
    [int]$Batch = 32,
    [string]$Device = "auto"
)

New-Item -ItemType Directory -Force -Path $RunsFolder | Out-Null

Write-Host "Training history-only model..." -ForegroundColor Cyan
remoteplay train $DatasetFolder "$RunsFolder/history" --model history --epochs $Epochs --batch $Batch --device $Device

Write-Host "Training CNN model..." -ForegroundColor Cyan
remoteplay train $DatasetFolder "$RunsFolder/cnn" --model cnn --epochs $Epochs --batch $Batch --device $Device

Write-Host "Training ViT model..." -ForegroundColor Cyan
remoteplay train $DatasetFolder "$RunsFolder/vit" --model vit --epochs $Epochs --batch $Batch --device $Device

Write-Host "Finished training the three main model variants." -ForegroundColor Green
