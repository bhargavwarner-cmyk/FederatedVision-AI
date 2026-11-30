$ErrorActionPreference = "Stop"

# FederatedVision AI - Windows dashboard launcher
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ProjectRoot

Write-Host ""
Write-Host " FederatedVision AI | Dashboard startup " -ForegroundColor Cyan
Write-Host " Project: $ProjectRoot" -ForegroundColor DarkGray

if (-not (Test-Path ".\app.py")) {
    throw "app.py was not found. Run this script from the cloned project folder."
}

# Reuse the project's existing environment. Create one only if it is absent.
$Python = Join-Path $ProjectRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python)) {
    Write-Host "Creating .venv with Python 3.12..." -ForegroundColor Yellow
    py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Python 3.12 is not installed. Install Python 3.12, then run this script again." }
}

Write-Host "[1/3] Checking dashboard dependencies..." -ForegroundColor Yellow
& $Python -c "import streamlit, pandas; print('Streamlit', streamlit.__version__); print('Pandas', pandas.__version__)"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing the declared project requirements..." -ForegroundColor Yellow
    & $Python -m pip install --upgrade pip
    & $Python -m pip install -r requirements.txt
    if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed. See the pip error above." }
}

Write-Host "[2/3] Checking app syntax..." -ForegroundColor Yellow
& $Python -m py_compile app.py
if ($LASTEXITCODE -ne 0) { throw "app.py has a syntax error." }

Write-Host "[3/3] Launching Streamlit..." -ForegroundColor Green
Write-Host "Open http://localhost:8501 in your browser." -ForegroundColor Cyan
& $Python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
