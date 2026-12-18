$ErrorActionPreference = 'Stop'
$py = "$env:LOCALAPPDATA\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Local\RubricRobotRL\venv\Scripts\python.exe"
if (!(Test-Path $py)) { $py = "$env:LOCALAPPDATA\RubricRobotRL\venv\Scripts\python.exe" }
$out = Join-Path $PSScriptRoot 'outputs\baselines_10k'
New-Item -ItemType Directory -Force -Path $out | Out-Null
foreach ($i in 0..3) {
    $prefix = "$out\worker$i"
    if ((Test-Path "$prefix.pid") -and (Get-Process -Id (Get-Content "$prefix.pid") -ErrorAction SilentlyContinue)) {continue}
    $process = Start-Process -FilePath $py -ArgumentList '-u','baselines.py',"$i" -WorkingDirectory $PSScriptRoot -WindowStyle Hidden -PassThru -RedirectStandardOutput "$prefix.log" -RedirectStandardError "$prefix.err"
    $process.Id | Set-Content "$prefix.pid"
    Write-Output "Worker $i PID $($process.Id)"
}
