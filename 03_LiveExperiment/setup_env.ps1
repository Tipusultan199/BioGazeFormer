# setup_env.ps1 -- makes .venv (next to this file): the environment of the decoder, the session, the trials, the
# dashboard and the analysis. Run once:   powershell -ExecutionPolicy Bypass -File setup_env.ps1
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$venv = Join-Path $root ".venv"
$py = Join-Path $venv "Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "creating $venv (Python 3.12)"
    py -3.12 -m venv $venv
}
& $py -m pip install --disable-pip-version-check "torch==2.13.0" --index-url https://download.pytorch.org/whl/cpu
& $py -m pip install --disable-pip-version-check -r (Join-Path $root "requirements.txt")
& $py -c "import numpy, pandas, scipy, sklearn, torch, openpyxl, psutil, av; from pupil_labs.realtime_api import Device; print('main environment OK: torch', torch.__version__)"
