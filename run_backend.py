import os
import sys
from pathlib import Path
from typing import Any
import uvicorn

# Add backend directory to sys.path
backend_path = Path(__file__).resolve().parent / "backend"
if str(backend_path) not in sys.path:
    sys.path.insert(0, str(backend_path))


def _is_truthy(value: str | None) -> bool:
    return (value or "").strip().lower() in {"1", "true", "yes", "on"}


def build_uvicorn_config(
    argv: list[str] | None = None,
    env: dict[str, str] | None = None,
) -> dict[str, Any]:
    """
    Builds safe Uvicorn runner settings.
    Auto-reload is disabled by default so StatReload never restarts active
    background jobs (ingestion, indexing, batch triage, architecture snapshots)
    or leaves orphaned child processes on Windows. Opt in via `--reload` or
    `REPOMIND_RELOAD=true`.
    """
    args = list(sys.argv[1:] if argv is None else argv)
    environ = os.environ if env is None else env

    reload_enabled = (
        "--reload" in args
        or _is_truthy(environ.get("REPOMIND_RELOAD"))
        or _is_truthy(environ.get("UVICORN_RELOAD"))
    )
    host = (environ.get("REPOMIND_HOST") or "127.0.0.1").strip() or "127.0.0.1"
    raw_port = (environ.get("REPOMIND_PORT") or "8000").strip()
    try:
        port = int(raw_port)
    except ValueError:
        port = 8000

    config: dict[str, Any] = {
        "app": "app.main:app",
        "host": host,
        "port": port,
        "reload": reload_enabled,
    }
    if reload_enabled:
        config["reload_dirs"] = [str(backend_path / "app")]
        config["reload_excludes"] = [
            "*.db",
            "*.db-*",
            "*.sqlite*",
            "*.log",
            "backups/*",
            "scratch/*",
            "venv/*",
        ]
    else:
        config["workers"] = 1
    return config


if __name__ == "__main__":
    cfg = build_uvicorn_config()
    print(f"Starting RepoMind FastAPI Server on http://{cfg['host']}:{cfg['port']} (reload={cfg['reload']})...")
    print("API Docs: http://localhost:8000/docs")
    print("Frontend: http://localhost:8000/app/")
    uvicorn.run(**cfg)
