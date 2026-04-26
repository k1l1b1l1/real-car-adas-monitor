# Скачивает файлы DMS в каталог models/ (SSD Caffe + Haar из репозитория OpenCV).
# Запуск из корня проекта:  powershell -ExecutionPolicy Bypass -File scripts/fetch_dms_models.ps1

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$models = Join-Path $root "models"
New-Item -ItemType Directory -Force -Path $models | Out-Null

$files = @(
    @{
        Uri  = "https://raw.githubusercontent.com/opencv/opencv/4.x/samples/dnn/face_detector/deploy.prototxt"
        Path = "deploy.prototxt"
    },
    @{
        Uri  = "https://raw.githubusercontent.com/opencv/opencv_3rdparty/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel"
        Path = "res10_300x300_ssd_iter_140000.caffemodel"
    },
    @{
        Uri  = "https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/haarcascade_eye.xml"
        Path = "haarcascade_eye.xml"
    }
)

foreach ($f in $files) {
    $out = Join-Path $models $f.Path
    Write-Host "Downloading $($f.Path) ..."
    Invoke-WebRequest -Uri $f.Uri -OutFile $out -UseBasicParsing
}

Write-Host "OK: $models"
