$ErrorActionPreference = "SilentlyContinue"
$serviceRoot = (Resolve-Path $PSScriptRoot).Path
$pidFile = Join-Path $serviceRoot ".runtime\pid.json"
if (Test-Path -LiteralPath $pidFile) {
    $entry = Get-Content -Raw -LiteralPath $pidFile | ConvertFrom-Json
    # 防止 PID 被系统回收后误杀别的进程（比如火绒），先确认它确实是 vite 的 node 进程
    $process = Get-CimInstance Win32_Process -Filter "ProcessId = $($entry.pid)" -ErrorAction SilentlyContinue
    if ($process -and $process.Name -eq "node.exe" -and $process.CommandLine -like "*vite*") {
        Stop-Process -Id $entry.pid -Force -ErrorAction SilentlyContinue
        Write-Host "Stopped admin frontend ($($entry.pid))"
    } else {
        Write-Host "PID $($entry.pid) is not a vite node process; removed stale pid file."
    }
    Remove-Item -LiteralPath $pidFile -Force
}
