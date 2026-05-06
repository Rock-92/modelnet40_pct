$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

python -m py_compile .\pct.py .\src\pct.py
python .\tools\inspect_data.py --data_dir .\data
