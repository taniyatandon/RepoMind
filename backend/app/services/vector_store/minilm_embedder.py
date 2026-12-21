from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
import threading
from typing import Any, Callable, Sequence

from app.config import settings
from app.services.vector_store.base import (
    CodeEmbeddingWindow,
    format_code_chunk_for_embedding,
)

logger = logging.getLogger(__name__)

MINILM_VECTOR_DIM = 384


class MiniLMEmbedderUnavailableError(RuntimeError):
    """Raised when fastembed MiniLM cannot be imported or initialized."""


class MiniLMEmbedder:
    """
    Lazy-loaded process singleton wrapper around fastembed's 384D MiniLM ONNX model.

    - Never imports `fastembed` or downloads weights at module import time.
    - Offloads synchronous ONNX inference to a single dedicated worker thread
      (`ThreadPoolExecutor(max_workers=1)`) so FastAPI's event loop stays non-blocking
      and ONNX Runtime does not oversubscribe CPU threads.
    - Exposes deterministic token-aware code chunk windowing backed directly by the
      active MiniLM WordPiece tokenizer.
    """

    def __init__(
        self,
        model_name: str | None = None,
        cache_dir: str | None = None,
        model_factory: Callable[..., Any] | None = None,
        tokenizer: Any | None = None,
        expected_dim: int = MINILM_VECTOR_DIM,
    ):
        self.model_name = (model_name or settings.MINILM_MODEL_NAME or "sentence-transformers/all-MiniLM-L6-v2").strip()
        raw_cache = cache_dir if cache_dir is not None else settings.FASTEMBED_CACHE_PATH
        self.cache_dir = raw_cache.strip() if isinstance(raw_cache, str) and raw_cache.strip() else None
        self._model_factory = model_factory
        self.expected_dim = int(expected_dim)

        self._lock = threading.Lock()
        self._model: Any | None = None
        self._injected_tokenizer: Any | None = tokenizer
        self._tokenizer: Any | None = tokenizer
        self._executor: ThreadPoolExecutor | None = None

    @property
    def dimension(self) -> int:
        return self.expected_dim

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _get_executor(self) -> ThreadPoolExecutor:
        with self._lock:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(
                    max_workers=1,
                    thread_name_prefix="repomind-minilm",
                )
            return self._executor

    def _load_model_sync(self) -> Any:
        with self._lock:
            if self._model is not None:
                return self._model

            try:
                if self._model_factory is not None:
                    kwargs: dict[str, Any] = {"model_name": self.model_name}
                    if self.cache_dir is not None:
                        kwargs["cache_dir"] = self.cache_dir
                    model = self._model_factory(**kwargs)
                else:
                    from fastembed import TextEmbedding  # Lazy import by design

                    kwargs = {"model_name": self.model_name}
                    if self.cache_dir is not None:
                        kwargs["cache_dir"] = self.cache_dir
                    model = TextEmbedding(**kwargs)
            except ImportError as exc:
                raise MiniLMEmbedderUnavailableError(
                    "fastembed is not installed; install fastembed to enable MiniLM embeddings"
                ) from exc
            except Exception as exc:
                raise MiniLMEmbedderUnavailableError(
                    f"Failed to initialize MiniLM embedder ({self.model_name}): {exc}"
                ) from exc

            self._model = model
            return self._model

    def _load_tokenizer_sync(self) -> Any:
        with self._lock:
            if self._tokenizer is not None:
                return self._tokenizer

        model = self._load_model_sync()
        inner = getattr(model, "model", None)
        raw_tok = getattr(inner, "tokenizer", None) if inner is not None else getattr(model, "tokenizer", None)
        if raw_tok is None:
            raise MiniLMEmbedderUnavailableError(
                f"MiniLM model {self.model_name} does not expose a tokenizer for token-aware windowing"
            )

        tok_obj = raw_tok
        if hasattr(raw_tok, "to_str"):
            try:
                from tokenizers import Tokenizer  # Lazy import paired with fastembed runtime

                cloned = Tokenizer.from_str(raw_tok.to_str())
                cloned.no_truncation()
                tok_obj = cloned
            except Exception as exc:
                raise MiniLMEmbedderUnavailableError(
                    f"Failed to initialize untruncated MiniLM tokenizer clone: {exc}"
                ) from exc

        with self._lock:
            if self._tokenizer is None:
                self._tokenizer = tok_obj
            return self._tokenizer

    def _encode_tokens(self, text: str, *, add_special_tokens: bool = False) -> tuple[list[int], list[tuple[int, int]]]:
        tok = self._load_tokenizer_sync()
        enc = tok.encode(text or "", add_special_tokens=add_special_tokens)
        ids = list(getattr(enc, "ids", enc) or [])
        offsets = list(getattr(enc, "offsets", []) or [])
        return ids, offsets

    def count_tokens(self, text: str, *, add_special_tokens: bool = True) -> int:
        ids, _ = self._encode_tokens(text, add_special_tokens=add_special_tokens)
        return len(ids)

    def _fit_header_path(
        self,
        file_path: str | None,
        *,
        max_tokens: int,
        special_overhead: int,
    ) -> tuple[str | None, int]:
        clean_path = (file_path or "").replace("\\", "/").strip()
        if not clean_path:
            return None, 0

        max_header_budget = max(8, max_tokens - special_overhead - 32)
        hdr = f"# File: {clean_path}\n"
        hdr_toks = len(self._encode_tokens(hdr, add_special_tokens=False)[0])
        if hdr_toks <= max_header_budget:
            return clean_path, hdr_toks

        # Path unusually long: preserve rightmost segments/basename cleanly within header budget
        parts = [p for p in clean_path.split("/") if p]
        for drop_idx in range(1, len(parts)):
            candidate = ".../" + "/".join(parts[drop_idx:])
            cand_hdr = f"# File: {candidate}\n"
            cand_toks = len(self._encode_tokens(cand_hdr, add_special_tokens=False)[0])
            if cand_toks <= max_header_budget:
                return candidate, cand_toks

        # Fallback: trim basename characters by tokenizer offsets
        base = parts[-1] if parts else clean_path
        ids, offsets = self._encode_tokens(f"# File: {base}\n", add_special_tokens=False)
        if len(ids) <= max_header_budget:
            return base, len(ids)
        prefix_len = len("# File: ")
        base_ids, base_offsets = self._encode_tokens(base, add_special_tokens=False)
        keep = max(1, max_header_budget - len(self._encode_tokens("# File: \n", add_special_tokens=False)[0]))
        if base_offsets and keep < len(base_offsets):
            end_char = base_offsets[keep - 1][1]
            trimmed = base[:end_char] or base[:1]
        else:
            trimmed = base[:max(1, prefix_len)]
        trimmed_toks = len(self._encode_tokens(f"# File: {trimmed}\n", add_special_tokens=False)[0])
        return trimmed, trimmed_toks

    def window_code_chunk(
        self,
        *,
        file_path: str | None,
        content: str,
        start_line: int = 1,
        end_line: int | None = None,
        max_tokens: int | None = None,
        overlap_tokens: int | None = None,
    ) -> list[CodeEmbeddingWindow]:
        """
        Deterministically splits a source code chunk into token-bounded windows
        measured directly via the active MiniLM tokenizer (`<= max_tokens` including
        `# File:` header and special tokens `[CLS]`/`[SEP]`).
        """
        raw_content = content or ""
        if not raw_content.strip():
            return []

        eff_max = int(settings.MINILM_WINDOW_MAX_TOKENS if max_tokens is None else max_tokens)
        eff_overlap = int(settings.MINILM_WINDOW_OVERLAP_TOKENS if overlap_tokens is None else overlap_tokens)
        if eff_max < 32 or eff_max > 256:
            raise ValueError(f"max_tokens must be in [32, 256]; got {eff_max}")
        if eff_overlap < 0 or eff_overlap >= eff_max - 16:
            raise ValueError(f"overlap_tokens must be in [0, {eff_max - 17}]; got {eff_overlap}")

        base_start = max(1, int(start_line or 1))
        base_end = max(base_start, int(end_line if end_line is not None else base_start + raw_content.count("\n")))

        special_overhead = self.count_tokens("", add_special_tokens=True)
        eff_path, header_tokens = self._fit_header_path(
            file_path, max_tokens=eff_max, special_overhead=special_overhead
        )
        body_budget = max(16, eff_max - special_overhead - header_tokens)
        eff_overlap = min(eff_overlap, max(0, body_budget - 1))

        full_text = format_code_chunk_for_embedding(eff_path, raw_content)
        full_tokens = self.count_tokens(full_text, add_special_tokens=True)
        if full_tokens <= eff_max:
            return [
                CodeEmbeddingWindow(
                    window_index=0,
                    window_count=1,
                    text=full_text,
                    token_count=full_tokens,
                    start_line=base_start,
                    end_line=base_end,
                )
            ]

        lines = raw_content.splitlines(keepends=True)
        if not lines:
            return []

        line_tok_counts = [
            len(self._encode_tokens(ln, add_special_tokens=False)[0])
            for ln in lines
        ]

        segments: list[tuple[str, int, int, int]] = []  # (window_text, tok_count, seg_start_line, seg_end_line)

        def _append_verified_slice(slice_body: str, s_line: int, e_line: int) -> None:
            cand_body = slice_body
            cand_text = format_code_chunk_for_embedding(eff_path, cand_body)
            cand_toks = self.count_tokens(cand_text, add_special_tokens=True)
            if cand_toks > eff_max:
                # Guarantee strict token bound via exact tokenizer offsets even across BPE merges
                b_ids, b_offsets = self._encode_tokens(cand_body, add_special_tokens=False)
                lo_keep = min(len(b_ids), body_budget)
                while lo_keep > 1:
                    cut_char = b_offsets[lo_keep - 1][1] if b_offsets and lo_keep <= len(b_offsets) else len(cand_body)
                    cand_body_trim = cand_body[:cut_char]
                    cand_text_trim = format_code_chunk_for_embedding(eff_path, cand_body_trim)
                    trim_toks = self.count_tokens(cand_text_trim, add_special_tokens=True)
                    if trim_toks <= eff_max:
                        cand_text = cand_text_trim
                        cand_toks = trim_toks
                        e_line = max(s_line, s_line + cand_body_trim.rstrip("\r\n").count("\n"))
                        break
                    lo_keep -= 1
            if cand_text.strip():
                segments.append((cand_text, cand_toks, s_line, e_line))

        idx = 0
        n_lines = len(lines)
        while idx < n_lines:
            # Handle individual monolithic line exceeding body_budget via exact token offsets
            if line_tok_counts[idx] > body_budget:
                line_str = lines[idx]
                _, l_offsets = self._encode_tokens(line_str, add_special_tokens=False)
                cur_tok = 0
                total_line_toks = len(l_offsets)
                step_tok = max(1, body_budget - eff_overlap)
                while cur_tok < total_line_toks:
                    end_tok = min(cur_tok + body_budget, total_line_toks)
                    c_start = l_offsets[cur_tok][0]
                    c_end = l_offsets[end_tok - 1][1]
                    piece = line_str[c_start:c_end]
                    if piece.strip():
                        _append_verified_slice(piece, base_start + idx, base_start + idx)
                    if end_tok >= total_line_toks:
                        break
                    cur_tok += step_tok
                idx += 1
                continue

            cur_sum = 0
            end_idx = idx
            while end_idx < n_lines and cur_sum + line_tok_counts[end_idx] <= body_budget:
                cur_sum += line_tok_counts[end_idx]
                end_idx += 1

            # Safety guard: ensure progress even if end_idx == idx
            if end_idx == idx:
                end_idx = idx + 1

            slice_body = "".join(lines[idx:end_idx])
            # Re-verify full formatted window token count; pop trailing line if BPE merge pushed > eff_max
            while end_idx > idx + 1:
                cand_text = format_code_chunk_for_embedding(eff_path, slice_body)
                if self.count_tokens(cand_text, add_special_tokens=True) <= eff_max:
                    break
                end_idx -= 1
                slice_body = "".join(lines[idx:end_idx])

            seg_start_line = base_start + idx
            seg_end_line = base_start + end_idx - 1
            if slice_body.strip():
                _append_verified_slice(slice_body, seg_start_line, max(seg_start_line, seg_end_line))

            if end_idx >= n_lines:
                break

            # Compute line-aligned overlap tail strictly within eff_overlap tokens
            if eff_overlap <= 0:
                idx = end_idx
            else:
                ov_sum = 0
                next_idx = end_idx
                while next_idx > idx + 1:
                    prev_cost = line_tok_counts[next_idx - 1]
                    if ov_sum + prev_cost > eff_overlap:
                        break
                    ov_sum += prev_cost
                    next_idx -= 1
                idx = max(idx + 1, next_idx)

        total_w = len(segments)
        return [
            CodeEmbeddingWindow(
                window_index=w_idx,
                window_count=total_w,
                text=w_text,
                token_count=w_toks,
                start_line=w_sl,
                end_line=w_el,
            )
            for w_idx, (w_text, w_toks, w_sl, w_el) in enumerate(segments)
        ]

    def _to_float_vector(self, raw_vec: Any) -> list[float]:
        if hasattr(raw_vec, "tolist"):
            raw_list = raw_vec.tolist()
        else:
            raw_list = list(raw_vec)
        vec = [float(x) for x in raw_list]
        if len(vec) != self.expected_dim:
            raise ValueError(
                f"MiniLM model {self.model_name} returned {len(vec)}D vector; expected {self.expected_dim}D"
            )
        return vec

    def _encode_sync(self, texts: list[str], batch_size: int = 16) -> list[list[float]]:
        if not texts:
            return []

        non_empty_indices: list[int] = []
        non_empty_texts: list[str] = []
        for idx, text in enumerate(texts):
            cleaned = (text or "").strip()
            if cleaned:
                non_empty_indices.append(idx)
                non_empty_texts.append(cleaned)

        results: list[list[float]] = [[0.0] * self.expected_dim for _ in texts]
        if not non_empty_texts:
            return results

        model = self._load_model_sync()
        raw_vectors = list(model.embed(non_empty_texts, batch_size=max(1, int(batch_size))))
        if len(raw_vectors) != len(non_empty_texts):
            raise RuntimeError(
                f"MiniLM embedder returned {len(raw_vectors)} vectors for {len(non_empty_texts)} texts"
            )

        for target_idx, raw_vec in zip(non_empty_indices, raw_vectors):
            results[target_idx] = self._to_float_vector(raw_vec)

        return results

    async def embed_texts(self, texts: Sequence[str], batch_size: int = 16) -> list[list[float]]:
        text_list = list(texts)
        if not text_list:
            return []
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(
            self._get_executor(),
            self._encode_sync,
            text_list,
            batch_size,
        )

    async def embed_query(self, text: str) -> list[float]:
        cleaned = (text or "").strip()
        if not cleaned:
            return [0.0] * self.expected_dim
        vectors = await self.embed_texts([cleaned], batch_size=1)
        return vectors[0]

    def reset(self) -> None:
        with self._lock:
            self._model = None
            self._tokenizer = self._injected_tokenizer
            if self._executor is not None:
                self._executor.shutdown(wait=False)
                self._executor = None


_DEFAULT_EMBEDDER_LOCK = threading.Lock()
_DEFAULT_EMBEDDER: MiniLMEmbedder | None = None


def get_minilm_embedder() -> MiniLMEmbedder:
    """Returns the process-wide lazy MiniLMEmbedder instance without loading ONNX weights."""
    global _DEFAULT_EMBEDDER
    with _DEFAULT_EMBEDDER_LOCK:
        if _DEFAULT_EMBEDDER is None:
            _DEFAULT_EMBEDDER = MiniLMEmbedder()
        return _DEFAULT_EMBEDDER


def reset_minilm_embedder() -> None:
    """Resets and releases the cached singleton MiniLMEmbedder (intended for shutdown/tests)."""
    global _DEFAULT_EMBEDDER
    with _DEFAULT_EMBEDDER_LOCK:
        if _DEFAULT_EMBEDDER is not None:
            _DEFAULT_EMBEDDER.reset()
            _DEFAULT_EMBEDDER = None
