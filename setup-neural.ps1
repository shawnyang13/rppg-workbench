$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath '.venv-neural/Scripts/python.exe')) {
    py -3.11 -m venv .venv-neural
    if ($LASTEXITCODE -ne 0) { throw '请先安装 Python 3.11（64 位）' }
}
& ./.venv-neural/Scripts/python.exe -m pip install --upgrade pip
if ($LASTEXITCODE -ne 0) { throw 'pip 安装失败' }
if (Test-Path -LiteralPath 'requirements-neural.lock.txt') {
    & ./.venv-neural/Scripts/python.exe -m pip install -r requirements-neural.lock.txt
} else {
    & ./.venv-neural/Scripts/python.exe -m pip install 'open-rppg==0.1.1' 'setuptools<81'
}
if ($LASTEXITCODE -ne 0) { throw '神经网络依赖安装失败' }
& ./.venv-neural/Scripts/python.exe -m heartbeat.neural_service TSCAN.pure --check
if ($LASTEXITCODE -ne 0) { throw '模型加载失败，请查看上方错误' }
Write-Host '神经网络环境已就绪。启动主程序，选择 TSCAN.pure 或其他模型。'
