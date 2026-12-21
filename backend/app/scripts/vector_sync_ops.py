"""
Operator CLI for inspecting vector-sync backlog/alert metrics and safely replaying
DEAD_LETTER outbox items cleanly.

Usage (from `backend/` or with `PYTHONPATH=backend`):
    python -m app.scripts.vector_sync_ops --status
    python -m app.scripts.vector_sync_ops --replay-dead-letter
"""

from __future__ import annotations

import argparse
import json
import sys

from app.database import SessionLocal
from app.services.vector_store.outbox_service import (
    get_vector_sync_backlog_stats,
    replay_dead_letter_outbox_ops,
)


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RepoMind vector-sync backlog & dead-letter operator CLI.")
    p.add_argument("--status", action="store_true", help="Print sanitized vector-sync backlog & schedule metrics.")
    p.add_argument("--replay-dead-letter", action="store_true", help="Reset DEAD_LETTER outbox rows back to PENDING.")
    p.add_argument("--repo-id", type=int, default=None, help="Optional repository ID filter for dead-letter replay.")
    p.add_argument("--limit", type=int, default=500, help="Max DEAD_LETTER rows to replay (default: 500).")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    db = SessionLocal()
    try:
        if args.replay_dead_letter:
            replayed = replay_dead_letter_outbox_ops(db, repository_id=args.repo_id, limit=args.limit)
            status_after = get_vector_sync_backlog_stats(db)
            print(json.dumps({"replayed_dead_letter_ops": replayed, "sync_status": status_after}, indent=2))
            return 0
        if args.status:
            print(json.dumps(get_vector_sync_backlog_stats(db), indent=2))
            return 0
        print("Specify --status or --replay-dead-letter", file=sys.stderr)
        return 2
    finally:
        db.close()


if __name__ == "__main__":
    raise SystemExit(main())
