$workspace = if ($PSScriptRoot) { $PSScriptRoot } else { "c:\Users\HP\Desktop\RepoMind" }

Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "  RepoMind - Launching Backend and Frontend Servers" -ForegroundColor Cyan
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host ""

Write-Host "Starting FastAPI Backend on http://localhost:8000 ..." -ForegroundColor Green
Start-Process powershell -WorkingDirectory $workspace -ArgumentList "-NoExit", "-Command", "python run_backend.py"

Write-Host "Starting Vite Frontend on http://localhost:5173 ..." -ForegroundColor Green
Start-Process powershell -WorkingDirectory $workspace -ArgumentList "-NoExit", "-Command", "npm run dev --prefix frontend"

Write-Host ""
Write-Host "========================================================" -ForegroundColor Cyan
Write-Host "  Servers are starting in separate terminal windows!" -ForegroundColor Yellow
Write-Host "  Frontend App: http://localhost:5173/" -ForegroundColor Yellow
Write-Host "  Backend API:  http://localhost:8000/" -ForegroundColor Yellow
Write-Host "  Swagger Docs: http://localhost:8000/docs" -ForegroundColor Yellow
Write-Host "========================================================" -ForegroundColor Cyan

Start-Sleep -Seconds 3
Start-Process "http://localhost:5173/"
