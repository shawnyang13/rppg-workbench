$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
    py -3.11 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw '请先安装 Python 3.11（64 位）' }
}
& ./.venv/Scripts/python.exe -m pip install -r requirements-windows.lock.txt
if ($LASTEXITCODE -ne 0) { throw '依赖安装失败' }
& ./.venv/Scripts/python.exe -m pip install -e '.[test]'
if ($LASTEXITCODE -ne 0) { throw '依赖安装失败' }
& ./.venv/Scripts/python.exe -m heartbeat.model
if ($LASTEXITCODE -ne 0) { throw '模型下载失败，请检查网络后重试' }
$taskShell = New-Object -ComObject WScript.Shell
$taskShortcut = $taskShell.CreateShortcut((Join-Path $PSScriptRoot 'Video Heart Beat.lnk'))
$taskShortcut.TargetPath = Join-Path $PSScriptRoot '.venv\Scripts\pythonw.exe'
$taskShortcut.Arguments = '-m heartbeat'
$taskShortcut.WorkingDirectory = $PSScriptRoot
$taskShortcut.Description = '启动 Video Heart Beat 心率监测'
$taskShortcut.Save()
Write-Host '安装完成。双击 Video Heart Beat.lnk 启动，或运行 .\run-windows.ps1。'
