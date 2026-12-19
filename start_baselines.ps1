param(
    [ValidateSet("C1", "C2")][string]$Group = "C1",
    [ValidateRange(1, 10)][int]$Workers = 4,
    [int[]]$Seeds = @(),
    [string]$Python
)
$ErrorActionPreference = "Stop"
if (-not $Python) {
    $Python = @(
        "$PSScriptRoot\.venv\Scripts\python.exe"
        "$env:LOCALAPPDATA\RubricRobotRL\venv\Scripts\python.exe"
        "$env:LOCALAPPDATA\Packages\OpenAI.Codex_2p2nqsd0c76g0\LocalCache\Local\RubricRobotRL\venv\Scripts\python.exe"
    ) | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
}
if (-not $Python) { $Python = "python" }
$selection = if ($Seeds.Count) { @("--seeds") + $Seeds } else { @("--all") }
& $Python -X utf8 -u "$PSScriptRoot\baselines.py" --group $Group --workers $Workers @selection
if ($LASTEXITCODE -ne 0) { throw "Training exited with code $LASTEXITCODE" }
