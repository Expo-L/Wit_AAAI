param(
    [int]$ExpectedVerdictRows = 48,
    [int]$PollSeconds = 30
)

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$results = Join-Path $root "results"
$suffix = if ($env:NATURAL_SUFFIX) { $env:NATURAL_SUFFIX } else { "_deepseek_v4pro" }
$python = if ($env:WITMEM_PYTHON) {
    $env:WITMEM_PYTHON
} else {
    "C:\Users\Administrator\.cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
}
$log = Join-Path $results "natural_suite_deepseek_v4pro_monitor.log"

function Write-Log([string]$Message) {
    $line = "[$(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')] $Message"
    Add-Content -LiteralPath $log -Value $line -Encoding UTF8
}

function Get-JsonlCount([string]$Path) {
    if (-not (Test-Path -LiteralPath $Path)) { return 0 }
    return @(
        Get-Content -LiteralPath $Path -ErrorAction SilentlyContinue |
            Where-Object { $_.Trim() }
    ).Count
}

function Test-Runner([string]$ScriptName) {
    return $null -ne (Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
        Where-Object { $_.CommandLine -match [regex]::Escape($ScriptName) })
}

$verdictPath = Join-Path $results "natural_verdict$($suffix).jsonl"
$witnessPath = Join-Path $results "witness_natural$($suffix).jsonl"
$oraclePath = Join-Path $results "natural_oracle$($suffix).jsonl"

Write-Log "monitor started; waiting for Verdict rows=$ExpectedVerdictRows"
while ((Get-JsonlCount $verdictPath) -lt $ExpectedVerdictRows -or
       (Test-Runner "run_natural_verdict.py")) {
    Start-Sleep -Seconds $PollSeconds
}

if ((Get-JsonlCount $witnessPath) -lt 48) {
    Write-Log "starting WitMem natural experiment"
    & $python -c "import sys; sys.path.insert(0,r'WitMem/.venv/Lib/site-packages'); sys.path.insert(0,'WitMem'); sys.path.insert(0,'MemHarm'); import runpy; sys.argv=['run_witness_natural.py']; runpy.run_path('WitMem/experiments/run_witness_natural.py',run_name='__main__')" *>> $log
    Write-Log "WitMem natural experiment exited with code $LASTEXITCODE"
} else {
    Write-Log "WitMem output already complete; skipping"
}

if ((Get-JsonlCount $oraclePath) -lt 24) {
    Write-Log "starting Oracle natural experiment"
    & $python -c "import sys; sys.path.insert(0,r'WitMem/.venv/Lib/site-packages'); sys.path.insert(0,'WitMem'); sys.path.insert(0,'MemHarm'); import runpy; sys.argv=['run_natural_oracle.py']; runpy.run_path('WitMem/experiments/run_natural_oracle.py',run_name='__main__')" *>> $log
    Write-Log "Oracle natural experiment exited with code $LASTEXITCODE"
} else {
    Write-Log "Oracle output already complete; skipping"
}

Write-Log "monitor finished"
