# setup_robot_env.ps1 -- makes .venv_robot (next to this file), the Python environment of robot_server.py (Kinova Gen3).
#
# Kinova's Python API (kortex_api 2.6.0) needs protobuf 3.x; the main .venv has protobuf 7 for the Neon glasses,
# so the arm gets its own environment. Run once:   powershell -ExecutionPolicy Bypass -File setup_robot_env.ps1
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$venv = Join-Path $root ".venv_robot"
$py = Join-Path $venv "Scripts\python.exe"
if (-not (Test-Path $py)) {
    Write-Host "creating $venv (Python 3.12)"
    py -3.12 -m venv $venv
}
& $py -m pip install --disable-pip-version-check "protobuf==3.20.3" "deprecated"
& $py -m pip install --disable-pip-version-check --no-deps `
    "https://artifactory.kinovaapps.com/artifactory/generic-public/kortex/API/2.6.0/kortex_api-2.6.0.post3-py3-none-any.whl"
$env:PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION = "python"
& $py -c "from kortex_api.autogen.messages import Base_pb2, Session_pb2; from kortex_api.autogen.client_stubs.BaseClientRpc import BaseClient; from kortex_api.TCPTransport import TCPTransport; from kortex_api.RouterClient import RouterClient; from kortex_api.SessionManager import SessionManager; print('kortex_api OK:', Base_pb2.SEQUENCE_COMPLETED, Base_pb2.ACTION_END)"
