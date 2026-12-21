import os
import secrets
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent.parent.parent
DEFAULT_JWT_SECRET_FILE = BASE_DIR / ".env.jwt_secret"
_INSECURE_JWT_PLACEHOLDERS = frozenset({
    "",
    "replace-with-a-random-secure-secret-key-32-chars-minimum",
    "repomind-insecure-dev-secret-change-me",
    "changeme",
    "secret",
    "your-secret-key",
    "jwt-secret",
})


def load_or_create_persistent_jwt_secret(secret_file: Path | None = None) -> str:
    """
    Returns a stable JWT signing key across backend restarts when JWT_SECRET_KEY is not
    configured in environment variables or .env.
    Never silently regenerates or rotates an existing secret file if it cannot be read.
    """
    target = secret_file or DEFAULT_JWT_SECRET_FILE
    if target.exists():
        try:
            existing = target.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError) as exc:
            raise RuntimeError(
                f"Persistent JWT secret file '{target}' exists but could not be read."
            ) from exc
        if len(existing) < 32 or existing.lower() in _INSECURE_JWT_PLACEHOLDERS:
            raise RuntimeError(
                f"Persistent JWT secret file '{target}' contains an empty or invalid secret."
            )
        return existing

    generated = secrets.token_urlsafe(48)
    try:
        with target.open("x", encoding="utf-8") as fh:
            fh.write(generated)
        try:
            os.chmod(target, 0o600)
        except OSError:
            pass
        return generated
    except FileExistsError:
        try:
            existing = target.read_text(encoding="utf-8").strip()
        except (OSError, UnicodeDecodeError) as exc:
            raise RuntimeError(
                f"Persistent JWT secret file '{target}' exists but could not be read."
            ) from exc
        if len(existing) < 32 or existing.lower() in _INSECURE_JWT_PLACEHOLDERS:
            raise RuntimeError(
                f"Persistent JWT secret file '{target}' contains an empty or invalid secret."
            )
        return existing
    except OSError as exc:
        raise RuntimeError(
            f"Unable to persist JWT secret file at '{target}'."
        ) from exc


class Settings(BaseSettings):
    DATABASE_URL: str = "sqlite:///./repomind.db"
    SQLITE_WAL_ENABLED: bool = True
    SQLITE_BUSY_TIMEOUT_MS: int = 5000
    JWT_SECRET_KEY: str = Field(default_factory=load_or_create_persistent_jwt_secret, repr=False)
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 30
    AUTH_RATE_LIMIT_WINDOW_SECONDS: int = 60
    AUTH_LOGIN_RATE_LIMIT_PER_IP: int = 15
    AUTH_LOGIN_RATE_LIMIT_PER_ACCOUNT: int = 5
    AUTH_REGISTER_RATE_LIMIT_PER_IP: int = 10
    GITHUB_TOKEN: str | None = None
    CORS_ORIGINS: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ]

    # LLM Providers (Google Gemini Primary + Local Ollama Fallback)
    LLM_PRIMARY_PROVIDER: str = "gemini"
    LLM_FALLBACK_PROVIDER: str = "ollama"
    LLM_EXTERNAL_FALLBACK_ENABLED: bool = True

    OLLAMA_BASE_URL: str = "http://localhost:11434"
    OLLAMA_MODEL: str = "llama3.2"

    GEMINI_API_KEY: str | None = None
    GEMINI_MODEL: str = "gemini-3.5-flash-lite"

    # Embeddings & Vector Storage
    EMBEDDING_PROVIDER: str = "local"  # "local", "hybrid", "ollama", "gemini"
    EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"

    # Recursive Chunking
    CHUNK_SIZE: int = 1000
    CHUNK_OVERLAP: int = 150

    # RAG Retrieval
    RAG_TOP_K: int = 5
    RAG_SIMILARITY_THRESHOLD: float = 0.20

    # Resilience & Timeouts
    LLM_TIMEOUT_SECONDS: int = 180
    LLM_MAX_RETRIES: int = 1

    # Optional Qdrant Vector Store & MiniLM Semantic Embeddings (disabled by default)
    QDRANT_ENABLED: bool = False
    QDRANT_URL: str = "http://localhost:6333"
    QDRANT_GRPC_PORT: int = 6334
    QDRANT_PREFER_GRPC: bool = True
    QDRANT_API_KEY: str | None = Field(default=None, repr=False)
    QDRANT_HTTPS: bool | None = None
    QDRANT_VERIFY_TLS: bool = True
    QDRANT_CA_CERT_PATH: str | None = None
    QDRANT_COLLECTION: str = "repomind_chunks_minilm_384d_v3"
    QDRANT_COLLECTION_VERSION: str = "minilm-384d-v3"
    QDRANT_VECTOR_SIZE: int = 384
    QDRANT_TIMEOUT_SECONDS: float = 2.0
    QDRANT_RETRIEVAL_MODE: Literal["disabled", "shadow", "vector_only"] = "shadow"
    QDRANT_SHADOW_TIMEOUT_SECONDS: float = 2.5
    QDRANT_SEARCH_PREFETCH_K: int = 150
    QDRANT_CIRCUIT_BREAKER_THRESHOLD: int = 3
    QDRANT_CIRCUIT_BREAKER_COOLDOWN_SECONDS: float = 30.0
    MINILM_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
    MINILM_WINDOW_MAX_TOKENS: int = 256
    MINILM_WINDOW_OVERLAP_TOKENS: int = 48
    FASTEMBED_CACHE_PATH: str | None = None
    VECTOR_SYNC_ENABLED: bool = True
    VECTOR_OUTBOX_MAX_PENDING: int = 2000
    VECTOR_OUTBOX_MAX_GLOBAL_PENDING: int = 50000
    VECTOR_PASS3_ENABLED: bool = True
    VECTOR_PASS3_SWEEP_INTERVAL_SECONDS: float = 900.0
    VECTOR_PASS3_RETRY_COOLDOWN_SECONDS: float = 60.0
    VECTOR_PASS3_LEASE_TTL_SECONDS: float = 300.0

    # Legacy & Optional settings preserved for backwards compatibility
    OPENAI_API_KEY: str | None = None
    OPENAI_EMBEDDING_MODEL: str = "text-embedding-3-small"
    OPENAI_CHAT_MODEL: str = "gpt-4o-mini"
    MAX_INDEXED_FILES_PER_REPO: int = 150
    MAX_FILE_SIZE_BYTES: int = 250000
    CODE_CHUNK_SIZE_LINES: int = 60
    CODE_CHUNK_OVERLAP_LINES: int = 10

    # Repository Architecture Intelligence (isolated feature flag)
    ARCHITECTURE_INTELLIGENCE_ENABLED: bool = True
    ARCHITECTURE_MAX_FILES: int = 180
    ARCHITECTURE_MAX_NODES_PER_DIAGRAM: int = 45

    model_config = SettingsConfigDict(
        env_file=str(BASE_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @model_validator(mode="after")
    def _validate_window_settings(self) -> "Settings":
        if self.MINILM_WINDOW_MAX_TOKENS < 32 or self.MINILM_WINDOW_MAX_TOKENS > 256:
            raise ValueError(
                f"MINILM_WINDOW_MAX_TOKENS must be in [32, 256]; got {self.MINILM_WINDOW_MAX_TOKENS}"
            )
        if self.MINILM_WINDOW_OVERLAP_TOKENS < 0 or self.MINILM_WINDOW_OVERLAP_TOKENS >= self.MINILM_WINDOW_MAX_TOKENS - 16:
            raise ValueError(
                "MINILM_WINDOW_OVERLAP_TOKENS must be >= 0 and < MINILM_WINDOW_MAX_TOKENS - 16; "
                f"got overlap={self.MINILM_WINDOW_OVERLAP_TOKENS}, max={self.MINILM_WINDOW_MAX_TOKENS}"
            )
        return self

    @model_validator(mode="after")
    def _validate_qdrant_transport_security(self) -> "Settings":
        raw_url = (self.QDRANT_URL or "").strip()
        if not raw_url:
            raise ValueError("QDRANT_URL must be non-empty")

        parsed = urlsplit(raw_url)
        scheme = (parsed.scheme or "").lower()
        if scheme not in {"http", "https"}:
            raise ValueError(f"QDRANT_URL must use http or https scheme; got {scheme!r}")
        if parsed.username is not None or parsed.password is not None:
            raise ValueError("QDRANT_URL must not contain embedded userinfo credentials")

        if self.QDRANT_HTTPS is True and scheme == "http":
            raise ValueError("QDRANT_HTTPS=True conflicts with http:// QDRANT_URL")
        if self.QDRANT_HTTPS is False and scheme == "https":
            raise ValueError("QDRANT_HTTPS=False conflicts with https:// QDRANT_URL")

        is_https = (scheme == "https") or (self.QDRANT_HTTPS is True)
        hostname = (parsed.hostname or "").lower()
        is_loopback = hostname in {"localhost", "127.0.0.1", "::1"}
        is_private_compose_dns = hostname in {"qdrant", "repomind-qdrant"}
        has_api_key = bool(isinstance(self.QDRANT_API_KEY, str) and self.QDRANT_API_KEY.strip())

        if has_api_key and not is_https and not is_loopback:
            raise ValueError("QDRANT_API_KEY requires HTTPS for non-loopback QDRANT_URL")

        if self.QDRANT_ENABLED and not (is_loopback or is_private_compose_dns):
            if not is_https:
                raise ValueError("Non-local Qdrant connections require HTTPS when QDRANT_ENABLED=True")
            if not has_api_key:
                raise ValueError("Non-local Qdrant connections require QDRANT_API_KEY when QDRANT_ENABLED=True")

        if self.QDRANT_ENABLED and self.QDRANT_CA_CERT_PATH:
            ca_path = self.QDRANT_CA_CERT_PATH.strip()
            if not os.path.isfile(ca_path):
                raise ValueError(f"QDRANT_CA_CERT_PATH does not point to an existing file: {ca_path!r}")

        return self

    @model_validator(mode="after")
    def _validate_jwt_secret_fallback(self) -> "Settings":
        # Empty string from environment (`JWT_SECRET_KEY=`) falls back to persistent local secret
        if not isinstance(self.JWT_SECRET_KEY, str) or not self.JWT_SECRET_KEY.strip():
            self.JWT_SECRET_KEY = load_or_create_persistent_jwt_secret()
        return self

    def validate_jwt_secret(self) -> str | None:
        """Returns a sanitized warning string if JWT_SECRET_KEY is missing, a placeholder, or weak."""
        raw = (self.JWT_SECRET_KEY or "").strip()
        if raw.lower() in _INSECURE_JWT_PLACEHOLDERS:
            return (
                "JWT_SECRET_KEY is set to an insecure placeholder value. "
                "Generate a strong random 32+ character secret in .env."
            )
        if len(raw) < 32:
            return (
                f"JWT_SECRET_KEY is shorter than the recommended 32 characters (length={len(raw)}). "
                "Generate a longer random secret in .env."
            )
        return None

    @property
    def effective_qdrant_retrieval_mode(self) -> Literal["disabled", "shadow", "vector_only"]:
        if not self.QDRANT_ENABLED:
            return "disabled"
        return self.QDRANT_RETRIEVAL_MODE


settings = Settings()
