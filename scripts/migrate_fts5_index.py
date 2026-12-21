"""
Phase 2.5.8C-3: SQLite FTS5 Index Migration Utility.

Creates the SQLite FTS5 external content table `code_chunks_fts` and synchronization triggers
for the RepoMind code corpus, and optionally rebuilds the index.

Usage:
    python scripts/migrate_fts5_index.py [--db-path PATH] [--dry-run] [--no-rebuild]
"""

import argparse
import os
import sqlite3
import sys
import time

# Ensure backend modules can be imported
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "backend")))

from sqlalchemy import create_engine, text
from app.config import settings
from app.database import init_fts_index


def main():
    parser = argparse.ArgumentParser(description="Initialize SQLite FTS5 index for RepoMind")
    parser.add_argument(
        "--db-path",
        default=None,
        help="Path to SQLite database (defaults to repomind.db configured in settings)",
    )
    parser.add_argument(
        "--no-rebuild",
        action="store_true",
        help="Create FTS table and triggers only without populating index from existing chunks",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Inspect database without executing DDL or index rebuild",
    )
    args = parser.parse_args()

    db_path = args.db_path
    if not db_path:
        db_url = settings.DATABASE_URL
        if db_url.startswith("sqlite:///"):
            db_path = db_url.replace("sqlite:///", "")
        else:
            print(f"Non-SQLite DATABASE_URL detected: {db_url}. FTS5 migration is only applicable to SQLite.")
            return

    db_path = os.path.abspath(db_path)
    if not os.path.exists(db_path):
        print(f"Error: Target database does not exist: {db_path}")
        sys.exit(1)

    initial_size_mb = os.path.getsize(db_path) / (1024 * 1024)
    print("=" * 60)
    print("RepoMind SQLite FTS5 Migration Utility")
    print("=" * 60)
    print(f"Target Database:    {db_path}")
    print(f"Initial Size:       {initial_size_mb:.2f} MB")

    # Pre-check database integrity
    print("\nRunning database integrity check...")
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    integrity = c.execute("PRAGMA integrity_check").fetchone()[0]
    if integrity != "ok":
        print(f"Integrity check failed: {integrity}")
        conn.close()
        sys.exit(1)
    print("✓ PRAGMA integrity_check: ok")

    # Count existing code chunks
    total_chunks = c.execute("SELECT count(*) FROM code_chunks").fetchone()[0]
    print(f"Total Code Chunks:  {total_chunks:,}")

    # Check if FTS already exists
    fts_exists = bool(c.execute(
        "SELECT count(*) FROM sqlite_master WHERE type='table' AND name='code_chunks_fts'"
    ).fetchone()[0])
    print(f"Existing FTS Index: {'Yes' if fts_exists else 'No'}")
    conn.close()

    if args.dry_run:
        print("\n[DRY RUN] Inspection complete. No changes made.")
        return

    print("\nInitializing FTS5 index and triggers...")
    engine = create_engine(f"sqlite:///{db_path}")
    t0 = time.perf_counter()
    rebuild = not args.no_rebuild
    success = init_fts_index(engine, rebuild=rebuild)
    elapsed = time.perf_counter() - t0

    if not success:
        print("FTS5 initialization was not executed (dialect mismatch or error).")
        sys.exit(1)

    final_size_mb = os.path.getsize(db_path) / (1024 * 1024)
    overhead_mb = final_size_mb - initial_size_mb

    # Verify FTS count
    conn = sqlite3.connect(db_path)
    c = conn.cursor()
    fts_count = c.execute("SELECT count(*) FROM code_chunks_fts").fetchone()[0]
    triggers = c.execute(
        "SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='code_chunks'"
    ).fetchall()
    trigger_names = [t[0] for t in triggers]
    conn.close()

    print("\n" + "=" * 60)
    print("MIGRATION COMPLETED SUCCESSFULLY")
    print("=" * 60)
    print(f"Execution Time:     {elapsed:.2f} seconds")
    print(f"Final DB Size:      {final_size_mb:.2f} MB (+{overhead_mb:.2f} MB / +{(overhead_mb/initial_size_mb)*100:.1f}%)")
    print(f"FTS Chunks Count:   {fts_count:,} / {total_chunks:,}")
    print(f"Triggers Installed: {', '.join(trigger_names)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
