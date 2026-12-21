@echo off
echo ========================================================
echo   RepoMind - Launching Backend and Frontend Servers
echo ========================================================
echo.

echo Starting FastAPI Backend on http://localhost:8000 ...
start "RepoMind Backend" cmd /k "python run_backend.py"

echo Starting Vite Frontend on http://localhost:5173 ...
start "RepoMind Frontend" cmd /k "npm run dev --prefix frontend"

echo.
echo ========================================================
echo   Servers are starting in separate windows!
echo   Frontend App: http://localhost:5173/
echo   Backend API:  http://localhost:8000/
echo   Swagger Docs: http://localhost:8000/docs
echo ========================================================
ping 127.0.0.1 -n 4 >nul
start http://localhost:5173/
