"""
Qdrant collection snapshot backup and reconciled restore helper for RepoMind.

Guarantees:
- Never modifies SQLite during snapshot creation.
- Records JSON manifest with SHA-256, point count, collection, and embedding version.
- Supports API-key headers and HTTPS/custom-CA verification cleanly via `httpx`.
- Enforces post-restore reconciliation (`DriftReconciler.reconcile_all(include_pass3=True)`
  + `OutboxDrainWorker.drain_once`) so restored Qdrant state converges cleanly with SQLite.

Usage (from `backend/` or with `PYTHONPATH=backend`):
    python -m app.scripts.qdrant_snapshot --create --output-dir backups/qdrant
    python -m app.scripts.qdrant_snapshot --restore backups/qdrant/<col>/<file>.snapshot --collection <target>
"""

from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import httpx

from app.config import settings
from app.database import SessionLocal
from app.models.code_chunk import CodeChunk
from app.services.vector_store import MiniLMEmbedder, VectorStoreProtocol, get_minilm_embedder
from app.services.vector_store.outbox_service import OutboxDrainWorker
from app.services.vector_store.qdrant_store import QdrantVectorStore, redact_qdrant_secrets
from app.services.vector_store.reconciler import DriftReconciler


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _qdrant_http_client_kwargs(
    *,
    api_key: str | None = None,
    verify_tls: bool | None = None,
    ca_cert_path: str | None = None,
    timeout_seconds: float = 30.0,
) -> dict[str, Any]:
    headers: dict[str, str] = {}
    key = api_key if api_key is not None else settings.QDRANT_API_KEY
    if isinstance(key, str) and key.strip():
        headers["api-key"] = key.strip()
    ca = ca_cert_path if ca_cert_path is not None else settings.QDRANT_CA_CERT_PATH
    v_tls = verify_tls if verify_tls is not None else settings.QDRANT_VERIFY_TLS
    verify: bool | str = ca.strip() if isinstance(ca, str) and ca.strip() else bool(v_tls)
    return {
        "headers": headers,
        "verify": verify,
        "timeout": max(5.0, float(timeout_seconds)),
    }


async def create_qdrant_snapshot(
    *,
    qdrant_url: str | None = None,
    collection_name: str | None = None,
    output_dir: str | Path = "backups/qdrant",
    session_factory=SessionLocal,
    api_key: str | None = None,
    verify_tls: bool | None = None,
    ca_cert_path: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    base_url = (qdrant_url or settings.QDRANT_URL).rstrip("/")
    col = (collection_name or settings.QDRANT_COLLECTION).strip()
    out_root = Path(output_dir).resolve() / col
    out_root.mkdir(parents=True, exist_ok=True)

    client_kw = _qdrant_http_client_kwargs(
        api_key=api_key,
        verify_tls=verify_tls,
        ca_cert_path=ca_cert_path,
        timeout_seconds=120.0,
    )
    if transport is not None:
        client_kw["transport"] = transport

    async with httpx.AsyncClient(**client_kw) as client:
        info_resp = await client.get(f"{base_url}/collections/{col}")
        info_resp.raise_for_status()
        points_count = int(
            (info_resp.json().get("result") or {}).get("points_count") or 0
        )

        snap_resp = await client.post(f"{base_url}/collections/{col}/snapshots?wait=true")
        snap_resp.raise_for_status()
        snap_name = str((snap_resp.json().get("result") or {}).get("name") or "").strip()
        if not snap_name:
            raise RuntimeError("Qdrant snapshot endpoint did not return a snapshot name")

        dl_path = out_root / snap_name
        tmp_path = out_root / f".{snap_name}.tmp"
        try:
            async with client.stream(
                "GET", f"{base_url}/collections/{col}/snapshots/{snap_name}"
            ) as stream:
                stream.raise_for_status()
                with tmp_path.open("wb") as fh:
                    async for chunk in stream.aiter_bytes(1024 * 256):
                        fh.write(chunk)
            tmp_path.replace(dl_path)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    db = session_factory()
    try:
        sqlite_code_chunks = int(
            db.query(CodeChunk).filter(CodeChunk.source_type == "code").count()
        )
    finally:
        db.close()

    digest = _sha256_file(dl_path)
    manifest = {
        "collection_name": col,
        "embedding_version": settings.QDRANT_COLLECTION_VERSION,
        "snapshot_name": snap_name,
        "snapshot_path": str(dl_path),
        "size_bytes": dl_path.stat().st_size,
        "sha256": digest,
        "qdrant_points_count": points_count,
        "sqlite_code_chunks_at_snapshot": sqlite_code_chunks,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest_path = dl_path.with_suffix(dl_path.suffix + ".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    manifest["manifest_path"] = str(manifest_path)
    return manifest


async def restore_qdrant_snapshot(
    *,
    snapshot_path: str | Path,
    qdrant_url: str | None = None,
    collection_name: str | None = None,
    reconcile: bool = True,
    session_factory=SessionLocal,
    vector_store: VectorStoreProtocol | None = None,
    embedder: MiniLMEmbedder | None = None,
    api_key: str | None = None,
    verify_tls: bool | None = None,
    ca_cert_path: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> dict[str, Any]:
    snap_file = Path(snapshot_path).resolve()
    if not snap_file.exists() or not snap_file.is_file():
        raise FileNotFoundError(f"Snapshot file not found: {snap_file}")

    manifest_path = snap_file.with_suffix(snap_file.suffix + ".manifest.json")
    if manifest_path.exists():
        manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
        expected_sha = str(manifest_data.get("sha256") or "").lower()
        actual_sha = _sha256_file(snap_file).lower()
        if expected_sha and expected_sha != actual_sha:
            raise ValueError(
                f"Snapshot SHA-256 mismatch: expected {expected_sha}, got {actual_sha}"
            )

    base_url = (qdrant_url or settings.QDRANT_URL).rstrip("/")
    col = (collection_name or settings.QDRANT_COLLECTION).strip()

    client_kw = _qdrant_http_client_kwargs(
        api_key=api_key,
        verify_tls=verify_tls,
        ca_cert_path=ca_cert_path,
        timeout_seconds=120.0,
    )
    if transport is not None:
        client_kw["transport"] = transport

    async with httpx.AsyncClient(**client_kw) as client:
        with snap_file.open("rb") as fh:
            files = {"snapshot": (snap_file.name, fh, "application/octet-stream")}
            resp = await client.post(
                f"{base_url}/collections/{col}/snapshots/upload?wait=true&priority=snapshot",
                files=files,
            )
            resp.raise_for_status()

        info_resp = await client.get(f"{base_url}/collections/{col}")
        info_resp.raise_for_status()
        restored_points = int((info_resp.json().get("result") or {}).get("points_count") or 0)

    reconcile_summary: dict[str, Any] | None = None
    drain_summary: dict[str, Any] | None = None
    if reconcile:
        owned_store = False
        store = vector_store
        if store is None:
            store = QdrantVectorStore(
                url=base_url,
                collection_name=col,
                api_key=api_key,
                verify_tls=verify_tls,
                ca_cert_path=ca_cert_path,
            )
            owned_store = True
        try:
            reconciler = DriftReconciler(
                session_factory=session_factory,
                vector_store=store,
                embedding_version=settings.QDRANT_COLLECTION_VERSION,
            )
            reconcile_summary = await reconciler.reconcile_all(include_pass3=True)
            worker = OutboxDrainWorker(
                session_factory=session_factory,
                vector_store=store,
                embedder=embedder or get_minilm_embedder(),
                embedding_version=settings.QDRANT_COLLECTION_VERSION,
            )
            drain_summary = await worker.drain_once(batch_limit=500)
        finally:
            if owned_store:
                store.close()

    return {
        "collection_name": col,
        "snapshot_path": str(snap_file),
        "restored_points_before_reconcile": restored_points,
        "reconcile": reconcile_summary,
        "drain": drain_summary,
    }


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Qdrant snapshot create and reconciled restore utility.")
    p.add_argument("--create", action="store_true", help="Create and download a Qdrant collection snapshot.")
    p.add_argument("--restore", type=str, default=None, help="Restore a Qdrant snapshot file into collection.")
    p.add_argument("--collection", type=str, default=None, help="Override Qdrant collection name.")
    p.add_argument("--url", type=str, default=None, help="Override Qdrant URL.")
    p.add_argument("--output-dir", type=str, default="backups/qdrant", help="Snapshot storage directory.")
    p.add_argument("--no-reconcile", action="store_true", help="Skip DriftReconciler after restore.")
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        if args.create:
            out = asyncio.run(
                create_qdrant_snapshot(
                    qdrant_url=args.url,
                    collection_name=args.collection,
                    output_dir=args.output_dir,
                )
            )
        elif args.restore:
            out = asyncio.run(
                restore_qdrant_snapshot(
                    snapshot_path=args.restore,
                    qdrant_url=args.url,
                    collection_name=args.collection,
                    reconcile=not args.no_reconcile,
                )
            )
        else:
            print("Specify --create or --restore <snapshot_path>", file=sys.stderr)
            return 2
    except Exception as exc:
        print(
            redact_qdrant_secrets(f"Snapshot command failed: {exc}", settings.QDRANT_API_KEY),
            file=sys.stderr,
        )
        return 1

    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
