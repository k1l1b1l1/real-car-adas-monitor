Param(
  [string]$CarlaRoot = "C:\Users\User\Desktop\monday\WindowsNoEditor",
  [string]$Python = "py -3.7",
  [int]$ObdHz = 10,
  [int]$CarlaPort = 2000,
  [int]$WaitCarlaSeconds = 45,
  [int]$WaitCsvSeconds = 40,
  [int]$PygameResX = 920,
  [int]$PygameResY = 880,
  [int]$PygameWinX = 0,
  [int]$PygameWinY = 100
)

$ErrorActionPreference = "Stop"

$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$carlaExe = Join-Path $CarlaRoot "CarlaUE4.exe"
$manualControl = Join-Path $CarlaRoot "PythonAPI\examples\manual_control.py"
$obdOut = Join-Path $repoRoot "data\obd_assignment_carla.csv"
$monitorExe = Join-Path $repoRoot "build\Release\RealCarMonitor.exe"

Write-Host "Repo:  $repoRoot"
Write-Host "CARLA: $carlaExe"
Write-Host "Py:    $Python"
Write-Host "MC:    $manualControl"
Write-Host "CSV:   $obdOut"
Write-Host "HUD:   $monitorExe"
Write-Host ""

if (!(Test-Path $carlaExe)) { throw "CARLA exe not found: $carlaExe" }
if (!(Test-Path $manualControl)) { throw "manual_control.py not found: $manualControl" }
if (!(Test-Path $monitorExe)) { throw "RealCarMonitor.exe not found: $monitorExe (build Release first)" }

New-Item -ItemType Directory -Force -Path (Split-Path $obdOut) | Out-Null

try {
  if (Test-Path $obdOut) {
    Remove-Item -Force $obdOut
  }
} catch {
  Write-Host "Warning: cannot delete existing CSV (maybe open in Excel): $obdOut"
}

$q = Read-Host "CARLA quality? (low/medium/high) [medium]"
if ([string]::IsNullOrWhiteSpace($q)) { $q = "medium" }
$q = $q.ToLower()
$qualityArg = "-quality-level=Epic"
if ($q -eq "low") { $qualityArg = "-quality-level=Low" }
elseif ($q -eq "high") { $qualityArg = "-quality-level=Epic" }
elseif ($q -eq "medium") { $qualityArg = "-quality-level=Epic" }

$rhi = Read-Host "CARLA renderer? (dx11/dx12) [dx11]"
if ([string]::IsNullOrWhiteSpace($rhi)) { $rhi = "dx11" }
$rhi = $rhi.ToLower()
$rhiArg = "-dx11"
if ($rhi -eq "dx12") { $rhiArg = "-dx12" }

Write-Host "Starting CARLA..."
Start-Process -FilePath $carlaExe -ArgumentList @($qualityArg, $rhiArg) -WorkingDirectory $CarlaRoot | Out-Null
Write-Host "Waiting for CARLA RPC port 127.0.0.1:$CarlaPort ..."
$deadlineCarla = (Get-Date).AddSeconds($WaitCarlaSeconds)
while ((Get-Date) -lt $deadlineCarla) {
  try {
    if (Test-NetConnection -ComputerName "127.0.0.1" -Port $CarlaPort -InformationLevel Quiet) { break }
  } catch {
  }
  Start-Sleep -Milliseconds 500
}
if (-not (Test-NetConnection -ComputerName "127.0.0.1" -Port $CarlaPort -InformationLevel Quiet)) {
  Write-Host "Warning: CARLA RPC port is still not open; manual_control may keep retrying."
} else {
  Write-Host "CARLA RPC port is open."
}

$winPos = "$PygameWinX,$PygameWinY"
Write-Host "Starting pygame (manual_control) on the LEFT: ${PygameResX}x${PygameResY} at ($winPos)"
$mcCmd = "set SDL_VIDEO_WINDOW_POS=$winPos && $Python `"$manualControl`" --host 127.0.0.1 --port $CarlaPort --res ${PygameResX}x${PygameResY} --obd-out `"$obdOut`" --obd-hz $ObdHz"
$mcProc = Start-Process -FilePath "cmd.exe" -ArgumentList "/k", $mcCmd -WorkingDirectory (Split-Path $manualControl) -PassThru
Start-Sleep -Milliseconds 1200
if ($mcProc.HasExited) {
  throw "manual_control process exited immediately. Check the opened console for the error."
}

$deadline = (Get-Date).AddSeconds($WaitCsvSeconds)
Write-Host "Waiting for CSV to appear and get data rows (so monitor starts on live telemetry)..."
$deadline = (Get-Date).AddSeconds($WaitCsvSeconds)
while ((Get-Date) -lt $deadline) {
  if (Test-Path $obdOut) {
    try {
      $lineCount = (Get-Content -Path $obdOut -ErrorAction Stop | Measure-Object -Line).Lines
      if ($lineCount -ge 6) { break }  
    } catch {
    }
  }
  Start-Sleep -Milliseconds 400
}

Write-Host "Starting monitor..."
$hudProc = Start-Process -FilePath $monitorExe -ArgumentList @("$obdOut") -WorkingDirectory $repoRoot -PassThru
Start-Sleep -Milliseconds 1200
if ($hudProc.HasExited) {
  Write-Host "Warning: RealCarMonitor exited immediately. Run it manually to see output:"
  Write-Host "  cd `"$repoRoot`""
  Write-Host "  .\build\Release\RealCarMonitor.exe `"$obdOut`""
}

Write-Host "Started: CARLA + manual_control + RealCarMonitor."
Write-Host "Close windows to stop. If CSV is locked, close Excel."

