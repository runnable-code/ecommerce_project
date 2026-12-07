param([switch]$SkipInstall)

$ErrorActionPreference = "Stop"
$processPath = $env:Path
Remove-Item Env:Path -ErrorAction SilentlyContinue
$env:Path = $processPath
$serviceRoot = (Resolve-Path $PSScriptRoot).Path
Set-Location $serviceRoot
if (-not (Test-Path -LiteralPath ".env")) {
    Copy-Item -LiteralPath ".env.example" -Destination ".env"
}
if (-not $SkipInstall) { npm install }

$runtimeDir = Join-Path $serviceRoot ".runtime"
$logsDir = Join-Path $serviceRoot "logs"
New-Item -ItemType Directory -Force -Path $runtimeDir, $logsDir | Out-Null
$pidFile = Join-Path $runtimeDir "pid.json"
if (Test-Path -LiteralPath $pidFile) {
    $old = Get-Content -Raw -LiteralPath $pidFile | ConvertFrom-Json
    # 只检查 PID 会被系统回收的 PID 误判，同时确认 5173 端口确实是这个进程在监听
    $listener = Get-NetTCPConnection -LocalPort 5173 -State Listen -ErrorAction SilentlyContinue
    if ($listener -and ($listener.OwningProcess -contains [int]$old.pid)) {
        Write-Host "User frontend is already running (PID $($old.pid))."
        exit 0
    }
    Remove-Item -LiteralPath $pidFile -Force
}

$nodePath = (Get-Command node).Source
# 使用相对路径：Start-Process 不会给参数自动加引号，绝对路径里的空格会被拆开
$vitePath = "node_modules\vite\bin\vite.js"
$process = Start-Process -WindowStyle Hidden -FilePath $nodePath `
    -ArgumentList @($vitePath, "--host", "0.0.0.0", "--port", "5173") `
    -WorkingDirectory $serviceRoot -RedirectStandardOutput (Join-Path $logsDir "frontend.out.log") `
    -RedirectStandardError (Join-Path $logsDir "frontend.err.log") -PassThru
@{ name = "user-frontend"; pid = $process.Id } | ConvertTo-Json | `
    Set-Content -Encoding UTF8 -LiteralPath $pidFile
Write-Host "User frontend started: http://127.0.0.1:5173"
