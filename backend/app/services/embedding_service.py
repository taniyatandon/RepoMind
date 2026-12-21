from contextvars import ContextVar
from functools import lru_cache
import hashlib
import logging
import math
import re
from typing import Any
import unicodedata
import httpx
from app.config import settings

logger = logging.getLogger(__name__)

# Dimension for the deterministic local/hybrid embedding vector
EMBEDDING_DIM = 128

HASH_PROVIDERS = frozenset({"local", "hybrid"})
SEMANTIC_PROVIDERS = frozenset({"ollama", "gemini", "fastembed", "sentence-transformers", "onnx", "openai"})

REPRESENTATION_HASH = "sha256_hash"
REPRESENTATION_SEMANTIC = "semantic"
REPRESENTATION_UNKNOWN = "unknown"

HASH_EMBEDDING_MODEL = "hybrid-sha256-128d"
HASH_EMBEDDING_VERSION = "1.0"
SEMANTIC_EMBEDDING_VERSION = "1.0"

LEGACY_HASH_MODEL_ALIASES = frozenset({"", "hybrid-sha256-128d", "local-hash-128d", "all-minilm-l6-v2"})

KNOWN_MODEL_DIMENSIONS: dict[str, int] = {
    "hybrid-sha256-128d": 128,
    "local-hash-128d": 128,
    "all-minilm-l6-v2": 384,
    "sentence-transformers/all-minilm-l6-v2": 384,
    "bge-small-en-v1.5": 384,
    "bge-base-en-v1.5": 768,
    "bge-large-en-v1.5": 1024,
    "bge-m3": 1024,
    "nomic-embed-text": 768,
    "mxbai-embed-large": 1024,
    "text-embedding-004": 768,
    "models/text-embedding-004": 768,
    "text-embedding-3-small": 1536,
    "text-embedding-3-large": 3072,
}

# Per-async-task metadata for the most recent get_embedding() call on an EmbeddingService instance.
# Keeps get_embedding() -> list[float] backwards-compatible with existing mocks/spies while exposing
# accurate fallback provenance without cross-coroutine races.
_LAST_EMBEDDING_CONTEXT: ContextVar[tuple[int, int, dict[str, Any]] | None] = ContextVar(
    "_LAST_EMBEDDING_CONTEXT", default=None
)


def _normalize_model_key(model_name: str | None) -> str:
    clean = (model_name or "").strip().lower()
    if ":" in clean and "/" not in clean.split(":", 1)[1]:
        # Strip Ollama image tags like "nomic-embed-text:latest"
        clean = clean.split(":", 1)[0]
    return clean


def infer_model_dimension(model_name: str | None, provider: str | None = None) -> int | None:
    """Returns known vector dimensionality for a provider/model pair, or None if unknown."""
    norm_provider = (provider or "").strip().lower()
    if norm_provider in HASH_PROVIDERS:
        return EMBEDDING_DIM
    model_key = _normalize_model_key(model_name)
    if model_key in KNOWN_MODEL_DIMENSIONS:
        return KNOWN_MODEL_DIMENSIONS[model_key]
    if norm_provider == "gemini":
        return 768
    return None


def classify_stored_embedding(
    provider: str | None,
    model: str | None,
    dim: int | None,
    version: str | None = None,
    vector: list[float] | tuple[float, ...] | None = None,
) -> dict[str, Any]:
    """
    Classifies a stored embedding record without trusting model names alone.

    Specifically ensures 128D SHA-256 hash vectors (including legacy rows stamped
    with `embedding_model='all-MiniLM-L6-v2'` and `embedding_dim=128`) are never
    misidentified as genuine MiniLM semantic embeddings.
    """
    actual_dim = len(vector) if isinstance(vector, (list, tuple)) and len(vector) > 0 else dim
    norm_provider = (provider or "local").strip().lower()
    raw_model = (model or "").strip()
    norm_model = _normalize_model_key(raw_model)
    norm_version = (version or HASH_EMBEDDING_VERSION).strip()

    is_minilm_name = "minilm" in norm_model
    expected_known_dim = KNOWN_MODEL_DIMENSIONS.get(norm_model)

    if norm_provider in HASH_PROVIDERS:
        representation = REPRESENTATION_HASH
        effective_model = HASH_EMBEDDING_MODEL if norm_model in LEGACY_HASH_MODEL_ALIASES else raw_model
        is_genuine_minilm = False
        is_mislabelled = is_minilm_name
    elif actual_dim == EMBEDDING_DIM and (norm_model in ("hybrid-sha256-128d", "local-hash-128d", "") or is_minilm_name):
        # 128D vectors stamped with a MiniLM label or hash alias cannot be genuine MiniLM semantic vectors
        representation = REPRESENTATION_HASH if not is_minilm_name else REPRESENTATION_UNKNOWN
        effective_model = HASH_EMBEDDING_MODEL if not is_minilm_name else raw_model
        is_genuine_minilm = False
        is_mislabelled = is_minilm_name
    elif (
        norm_provider in ("fastembed", "sentence-transformers", "onnx", "huggingface")
        and is_minilm_name
        and actual_dim == 384
    ):
        representation = REPRESENTATION_SEMANTIC
        effective_model = raw_model or "sentence-transformers/all-MiniLM-L6-v2"
        is_genuine_minilm = True
        is_mislabelled = False
    elif norm_provider in SEMANTIC_PROVIDERS and actual_dim is not None and actual_dim > 0:
        if expected_known_dim is not None and actual_dim != expected_known_dim:
            representation = REPRESENTATION_UNKNOWN
            effective_model = raw_model
            is_genuine_minilm = False
            is_mislabelled = True
        else:
            representation = REPRESENTATION_SEMANTIC
            effective_model = raw_model
            is_genuine_minilm = is_minilm_name and actual_dim == 384
            is_mislabelled = False
    else:
        representation = REPRESENTATION_UNKNOWN
        effective_model = raw_model
        is_genuine_minilm = False
        is_mislabelled = False

    return {
        "provider": norm_provider,
        "raw_model": raw_model or None,
        "effective_model": effective_model or None,
        "dim": actual_dim,
        "version": norm_version,
        "representation": representation,
        "is_hash": representation == REPRESENTATION_HASH,
        "is_semantic": representation == REPRESENTATION_SEMANTIC,
        "is_genuine_minilm": is_genuine_minilm,
        "is_mislabelled": is_mislabelled,
    }


def is_genuine_minilm_embedding(
    provider: str | None,
    model: str | None,
    dim: int | None,
    version: str | None = None,
    vector: list[float] | tuple[float, ...] | None = None,
) -> bool:
    """Returns True only when metadata and vector dimensionality independently identify MiniLM 384D."""
    return bool(classify_stored_embedding(provider, model, dim, version, vector)["is_genuine_minilm"])

SEMANTIC_SYNONYMS = {
    "auth": ["authenticate", "authentication", "auth", "authorize", "authorization", "login", "oauth", "oauth2", "credentials", "token", "jwt", "security", "bearer", "password"],
    "db": ["database", "db", "query", "sql", "models", "session", "store", "table", "schema", "orm", "repository", "crud"],
    "diff": ["diff", "diffs", "patch", "patchset", "changes", "additions", "deletions", "commits", "pr"],
    "validate": ["valid", "validate", "validation", "validator", "verify", "verification", "check", "parse"],
    "err": ["error", "exception", "traceback", "fault", "fail", "failure", "bug", "issue", "crash", "keyerror", "valueerror"],
    "url": ["url", "urls", "uri", "link", "endpoint", "route", "router"],
    "repo": ["repo", "repos", "repository", "repositories", "github"],
    "pr": ["pr", "pull", "request", "merge", "diff"],
}

CONCEPT_MAP: dict[str, str] = {}
for concept, words in SEMANTIC_SYNONYMS.items():
    for w in words:
        CONCEPT_MAP[w.lower()] = concept


def split_code_identifiers(text: str) -> list[str]:
    """
    Tokenizes code into individual words, identifiers, sub-tokens, and semantic concepts.
    Splits camelCase and snake_case (e.g., 'getUserProfile' -> 'get', 'user', 'profile').
    """
    tokens: list[str] = []
    words = re.findall(r"[a-zA-Z0-9_]+", text)
    for word in words:
        wl = word.lower()
        tokens.append(wl)
        if wl in CONCEPT_MAP:
            tokens.append(f"__concept_{CONCEPT_MAP[wl]}__")

        # Split by underscore
        parts = word.split("_")
        for p in parts:
            if p:
                pl = p.lower()
                tokens.append(pl)
                if pl in CONCEPT_MAP:
                    tokens.append(f"__concept_{CONCEPT_MAP[pl]}__")

                # Split camelCase
                camel_parts = re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?=[A-Z][a-z]|\d|\W|$)|\d+", p)
                for cp in camel_parts:
                    if len(cp) > 1:
                        cpl = cp.lower()
                        tokens.append(cpl)
                        if cpl in CONCEPT_MAP:
                            tokens.append(f"__concept_{CONCEPT_MAP[cpl]}__")

        # 3-gram and 4-gram character subwords for morphologically related terms
        if len(wl) >= 3 and not wl.startswith("__"):
            for n in (3, 4):
                for i in range(len(wl) - n + 1):
                    tokens.append(f"__sub_{wl[i:i+n]}__")

    return tokens


@lru_cache(maxsize=32768)
def _hybrid_token_contribution(token: str, dim: int) -> tuple[int, float]:
    """Deterministic, thread-safe cached bucket index and signed weight for a token."""
    h = int(hashlib.sha256(token.encode("utf-8")).hexdigest(), 16)
    idx = h % dim
    sign = 1.0 if ((h >> 8) & 1) == 0 else -1.0

    if token.startswith("__concept_"):
        weight = 2.2
    elif token.startswith("__sub_"):
        weight = 0.8
    elif len(token) >= 3:
        weight = 1.3
    else:
        weight = 0.5
    return idx, sign * weight


class HybridEmbeddingProvider:
    """
    Built-in, zero-dependency, deterministic embedding provider.
    Uses subword feature hashing with L2-normalized vector space.
    Produces repeatable, normalized vectors suitable for cosine similarity.
    """
    def __init__(self, dim: int = EMBEDDING_DIM):
        self.dim = dim

    def embed_text(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = split_code_identifiers(text)
        if not tokens:
            return vec

        dim = self.dim
        for token in tokens:
            idx, contribution = _hybrid_token_contribution(token, dim)
            vec[idx] += contribution

        # L2 unit normalization
        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0:
            vec = [x / norm for x in vec]

        return vec


class EmbeddingService:
    def __init__(
        self,
        provider: str | None = None,
        model: str | None = None,
        ollama_base_url: str | None = None,
        version: str | None = None,
    ):
        raw_provider = (provider or settings.EMBEDDING_PROVIDER or "local").strip().lower()
        configured_model = model if model is not None else settings.EMBEDDING_MODEL

        self.provider = raw_provider
        self.configured_model = configured_model
        self.ollama_base_url = ollama_base_url or settings.OLLAMA_BASE_URL
        self.local_provider = HybridEmbeddingProvider(dim=EMBEDDING_DIM)
        self._observed_dim: int | None = None

        if self.provider in HASH_PROVIDERS:
            self.representation = REPRESENTATION_HASH
            clean_custom = (model or "").strip()
            # Never stamp local 128D SHA-256 hash vectors with "all-MiniLM-L6-v2"
            if not clean_custom or _normalize_model_key(clean_custom) in LEGACY_HASH_MODEL_ALIASES:
                self.model = HASH_EMBEDDING_MODEL
            else:
                self.model = clean_custom
            self.version = (version or HASH_EMBEDDING_VERSION).strip()
        else:
            self.representation = REPRESENTATION_SEMANTIC if self.provider in SEMANTIC_PROVIDERS else REPRESENTATION_UNKNOWN
            if self.provider == "gemini":
                self.model = (model or "text-embedding-004").strip()
            elif self.provider == "ollama":
                self.model = (configured_model or "nomic-embed-text").strip()
            else:
                self.model = (configured_model or "").strip() or HASH_EMBEDDING_MODEL
            self.version = (version or SEMANTIC_EMBEDDING_VERSION).strip()

    @property
    def dimension(self) -> int | None:
        if self.provider in HASH_PROVIDERS:
            return self.local_provider.dim
        if self._observed_dim is not None:
            return self._observed_dim
        inferred = infer_model_dimension(self.model, self.provider)
        if inferred is not None:
            return inferred
        # Gemini falls back to local deterministic 128D hash when API key is missing
        if self.provider == "gemini" and not settings.GEMINI_API_KEY:
            return self.local_provider.dim
        return None

    def expected_metadata(self) -> dict[str, Any]:
        """Returns the target embedding specification expected for cache validation."""
        return {
            "provider": self.provider,
            "model": self.model,
            "dim": self.dimension,
            "representation": self.representation,
            "version": self.version,
            "fallback_used": False,
        }

    def resolve_embedding_metadata(self, embedding: list[float] | None) -> dict[str, Any]:
        """
        Resolves the true provenance of a generated vector (including fallback to local 128D hash).
        """
        actual_dim = len(embedding) if isinstance(embedding, list) and len(embedding) > 0 else self.dimension
        ctx = _LAST_EMBEDDING_CONTEXT.get()
        if ctx is not None and ctx[0] == id(self) and (embedding is None or ctx[1] == id(embedding)):
            meta = dict(ctx[2])
            if actual_dim is not None:
                meta["dim"] = actual_dim
            return meta

        if self.provider in HASH_PROVIDERS:
            return {
                "provider": self.provider,
                "model": self.model,
                "dim": actual_dim or EMBEDDING_DIM,
                "representation": REPRESENTATION_HASH,
                "version": self.version,
                "fallback_used": False,
            }

        classified = classify_stored_embedding(
            provider=self.provider,
            model=self.model,
            dim=actual_dim,
            version=self.version,
            vector=embedding,
        )
        return {
            "provider": self.provider,
            "model": self.model,
            "dim": actual_dim,
            "representation": classified["representation"],
            "version": self.version,
            "fallback_used": False,
        }

    def is_compatible_metadata(
        self,
        stored_provider: str | None,
        stored_model: str | None,
        stored_dim: int | None,
        stored_version: str | None = None,
        stored_vector: list[float] | tuple[float, ...] | None = None,
    ) -> bool:
        """
        Validates whether a stored/cached chunk embedding is compatible with this service.
        Rejects mismatched dimensions, representations (hash vs semantic), providers, models, and versions.
        """
        classified = classify_stored_embedding(
            provider=stored_provider,
            model=stored_model,
            dim=stored_dim,
            version=stored_version,
            vector=stored_vector,
        )
        target_dim = self.dimension

        if target_dim is None or classified["dim"] is None:
            return False
        if classified["dim"] != target_dim:
            return False
        if stored_dim is not None and stored_dim != classified["dim"]:
            return False
        if stored_vector is not None and len(stored_vector) != target_dim:
            return False
        if classified["representation"] != self.representation:
            return False
        if classified["provider"] != self.provider:
            return False
        if classified["version"] != self.version:
            return False

        if self.representation == REPRESENTATION_HASH:
            target_key = _normalize_model_key(self.model)
            stored_key = _normalize_model_key(classified["raw_model"])
            # Preserve read/cache compatibility with legacy local 128D hash rows
            # (both NULL model and historical mislabelled 'all-MiniLM-L6-v2' at dim=128)
            # when running the default local 128D hash model, while still rejecting
            # unrecognized or versioned custom models.
            if target_key == _normalize_model_key(HASH_EMBEDDING_MODEL):
                return stored_key in LEGACY_HASH_MODEL_ALIASES
            return stored_key == target_key

        return _normalize_model_key(classified["raw_model"]) == _normalize_model_key(self.model)

    def is_compatible_chunk(self, chunk: Any) -> bool:
        """Convenience wrapper verifying a CodeChunk ORM instance or row has a reusable embedding."""
        vector = getattr(chunk, "embedding", None)
        if not isinstance(vector, (list, tuple)) or len(vector) == 0:
            return False
        return self.is_compatible_metadata(
            stored_provider=getattr(chunk, "embedding_provider", None),
            stored_model=getattr(chunk, "embedding_model", None),
            stored_dim=getattr(chunk, "embedding_dim", None),
            stored_version=getattr(chunk, "embedding_version", None),
            stored_vector=vector,
        )

    def _record_context(self, vector: list[float], meta: dict[str, Any]) -> list[float]:
        _LAST_EMBEDDING_CONTEXT.set((id(self), id(vector), meta))
        return vector

    def normalize_text(self, text: str) -> str:
        """Standardized preprocessing for consistent indexing and query embeddings."""
        cleaned = unicodedata.normalize("NFC", text or "").replace("\r\n", "\n").replace("\r", "\n")
        return cleaned.strip()

    def embed_local_with_metadata(self, text: str) -> tuple[list[float], dict[str, Any]]:
        """
        Thread-safe synchronous local hash embedding returning (vector, metadata).
        Produces identical output to get_embedding_with_metadata() for HASH_PROVIDERS
        without mutating per-task ContextVars across worker threads.
        """
        cleaned = self.normalize_text(text)
        is_hash = self.provider in HASH_PROVIDERS
        meta = {
            "provider": self.provider if is_hash else "local",
            "model": self.model if is_hash else HASH_EMBEDDING_MODEL,
            "dim": self.local_provider.dim,
            "representation": REPRESENTATION_HASH,
            "version": self.version if is_hash else HASH_EMBEDDING_VERSION,
            "fallback_used": not is_hash,
        }
        if not cleaned:
            empty_dim = self.dimension or self.local_provider.dim
            return [0.0] * empty_dim, {
                "provider": self.provider,
                "model": self.model,
                "dim": empty_dim,
                "representation": self.representation,
                "version": self.version,
                "fallback_used": False,
            }
        return self.local_provider.embed_text(cleaned), meta

    async def get_embedding_with_metadata(self, text: str) -> tuple[list[float], dict[str, Any]]:
        """Generates an embedding vector alongside its actual resolved provenance metadata."""
        vec = await self.get_embedding(text)
        return vec, self.resolve_embedding_metadata(vec)

    async def get_embedding(self, text: str) -> list[float]:
        cleaned = self.normalize_text(text)
        local_meta = {
            "provider": self.provider if self.provider in HASH_PROVIDERS else "local",
            "model": self.model if self.provider in HASH_PROVIDERS else HASH_EMBEDDING_MODEL,
            "dim": self.local_provider.dim,
            "representation": REPRESENTATION_HASH,
            "version": self.version if self.provider in HASH_PROVIDERS else HASH_EMBEDDING_VERSION,
            "fallback_used": self.provider not in HASH_PROVIDERS,
        }
        if not cleaned:
            empty_dim = self.dimension or self.local_provider.dim
            empty_meta = {
                "provider": self.provider,
                "model": self.model,
                "dim": empty_dim,
                "representation": self.representation,
                "version": self.version,
                "fallback_used": False,
            }
            return self._record_context([0.0] * empty_dim, empty_meta)

        # 1. Local / Hybrid (Default zero-cost, local deterministic embeddings)
        if self.provider in HASH_PROVIDERS:
            return self._record_context(self.local_provider.embed_text(cleaned), local_meta)

        # 2. Local Ollama embeddings model
        elif self.provider == "ollama":
            try:
                emb = await self._get_ollama_embedding(cleaned)
                if emb and len(emb) > 0:
                    self._observed_dim = len(emb)
                    return self._record_context(
                        emb,
                        {
                            "provider": "ollama",
                            "model": self.model,
                            "dim": len(emb),
                            "representation": REPRESENTATION_SEMANTIC,
                            "version": self.version,
                            "fallback_used": False,
                        },
                    )
            except Exception as e:
                logger.warning(f"Ollama embedding call failed, falling back to local hybrid provider: {e}")
                return self._record_context(self.local_provider.embed_text(cleaned), local_meta)

        # 3. Gemini embeddings (if configured)
        elif self.provider == "gemini" and settings.GEMINI_API_KEY:
            try:
                emb = await self._get_gemini_embedding(cleaned)
                if emb and len(emb) > 0:
                    self._observed_dim = len(emb)
                    return self._record_context(
                        emb,
                        {
                            "provider": "gemini",
                            "model": self.model,
                            "dim": len(emb),
                            "representation": REPRESENTATION_SEMANTIC,
                            "version": self.version,
                            "fallback_used": False,
                        },
                    )
            except Exception as e:
                logger.warning(f"Gemini embedding call failed, falling back to local: {e}")
                return self._record_context(self.local_provider.embed_text(cleaned), local_meta)

        return self._record_context(self.local_provider.embed_text(cleaned), local_meta)

    async def _get_ollama_embedding(self, text: str) -> list[float]:
        """Calls local Ollama embeddings API."""
        url = f"{self.ollama_base_url.rstrip('/')}/api/embeddings"
        payload = {
            "model": self.model or "nomic-embed-text",
            "prompt": text[:4000],
        }
        async with httpx.AsyncClient(timeout=10.0) as client:
            res = await client.post(url, json=payload)
            res.raise_for_status()
            data = res.json()
            embedding = data.get("embedding", [])
            # L2 normalize if not empty
            if embedding:
                norm = math.sqrt(sum(x * x for x in embedding))
                if norm > 0:
                    embedding = [x / norm for x in embedding]
            return embedding

    async def _get_gemini_embedding(self, text: str) -> list[float]:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/text-embedding-004:embedContent?key={settings.GEMINI_API_KEY}"
        payload = {
            "model": "models/text-embedding-004",
            "content": {"parts": [{"text": text[:8000]}]},
        }
        async with httpx.AsyncClient(timeout=15.0) as client:
            res = await client.post(url, json=payload)
            res.raise_for_status()
            data = res.json()
            return data["embedding"]["values"]

    @staticmethod
    def cosine_similarity(vec1: list[float] | None, vec2: list[float] | None) -> float:
        if not vec1 or not vec2:
            return 0.0
        if len(vec1) != len(vec2):
            logger.debug(
                "Dimension mismatch in cosine_similarity (%d vs %d); returning 0.0",
                len(vec1),
                len(vec2),
            )
            return 0.0

        dot_product = sum(a * b for a, b in zip(vec1, vec2))
        norm1 = math.sqrt(sum(a * a for a in vec1))
        norm2 = math.sqrt(sum(b * b for b in vec2))

        if norm1 <= 0.0 or norm2 <= 0.0:
            return 0.0

        sim = dot_product / (norm1 * norm2)
        return max(0.0, min(1.0, sim))

    @staticmethod
    def hybrid_relevance_score(
        query: str,
        query_embedding: list[float],
        content: str,
        content_embedding: list[float] | None,
        file_path: str = "",
    ) -> float:
        vector_sim = EmbeddingService.cosine_similarity(query_embedding, content_embedding)

        query_terms = set(w.lower() for w in re.findall(r"\w+", query) if len(w) >= 3)
        if not query_terms:
            return vector_sim

        content_terms = set(w.lower() for w in re.findall(r"\w+", f"{content} {file_path}") if len(w) >= 3)
        matching_terms = query_terms.intersection(content_terms)
        keyword_overlap = len(matching_terms) / len(query_terms) if query_terms else 0.0

        path_boost = 0.0
        if any(term in file_path.lower() for term in query_terms):
            path_boost = 0.15

        # Check concept matching
        concept_match_boost = 0.0
        for term in query_terms:
            if term in CONCEPT_MAP and any(CONCEPT_MAP[term] == CONCEPT_MAP.get(ct) for ct in content_terms):
                concept_match_boost = 0.2
                break

        combined = (0.50 * vector_sim) + (0.30 * keyword_overlap) + path_boost + concept_match_boost
        return round(min(1.0, max(0.0, combined)), 4)
