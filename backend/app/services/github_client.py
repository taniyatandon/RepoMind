import asyncio
from contextlib import asynccontextmanager
import hashlib
from typing import Any
import re
import logging
from urllib.parse import parse_qsl, quote, urlencode, urljoin, urlsplit, urlunsplit
import httpx
from app.config import settings

logger = logging.getLogger(__name__)

class GitHubAPIError(Exception):
    def __init__(self, message: str, status_code: int = 500):
        super().__init__(message)
        self.message = message
        self.status_code = status_code

class GitHubNotFoundError(GitHubAPIError):
    pass

class GitHubRateLimitError(GitHubAPIError):
    pass

class GitHubAuthError(GitHubAPIError):
    pass

def compute_git_blob_sha(content_bytes: bytes) -> str:
    """Computes the 40-character Git blob SHA-1 according to Git's object format."""
    header = f"blob {len(content_bytes)}\x00".encode("ascii")
    return hashlib.sha1(header + content_bytes).hexdigest()


class GitHubClient:
    BASE_URL = "https://api.github.com"
    DEFAULT_PAGINATION_CONCURRENCY = 4
    DEFAULT_MAX_CONCURRENT_REQUESTS = 5

    def __init__(
        self,
        token: str | None = None,
        max_concurrent_requests: int = DEFAULT_MAX_CONCURRENT_REQUESTS,
        pagination_concurrency: int = DEFAULT_PAGINATION_CONCURRENCY,
    ):
        self.token = token or settings.GITHUB_TOKEN
        self.headers = {
            "Accept": "application/vnd.github.v3+json",
            "User-Agent": "RepoMind-Agent/1.0",
        }
        if self.token:
            self.headers["Authorization"] = f"Bearer {self.token}"
        self._max_concurrent_requests = max(1, int(max_concurrent_requests))
        self._pagination_concurrency = max(1, min(5, int(pagination_concurrency)))
        self._client: httpx.AsyncClient | None = None
        self._client_loop: asyncio.AbstractEventLoop | None = None
        self._session_depth = 0
        self._request_semaphore: asyncio.Semaphore | None = None
        self._semaphore_loop: asyncio.AbstractEventLoop | None = None

    def _get_request_semaphore(self) -> asyncio.Semaphore:
        current_loop = asyncio.get_running_loop()
        if self._request_semaphore is None or self._semaphore_loop is not current_loop:
            self._request_semaphore = asyncio.Semaphore(self._max_concurrent_requests)
            self._semaphore_loop = current_loop
        return self._request_semaphore

    async def aclose(self) -> None:
        """Close the shared httpx.AsyncClient if one is open."""
        self._session_depth = 0
        client = self._client
        self._client = None
        self._client_loop = None
        if client is not None and not getattr(client, "is_closed", False):
            await client.aclose()

    async def __aenter__(self) -> "GitHubClient":
        self._session_depth += 1
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb) -> None:
        self._session_depth -= 1
        if self._session_depth <= 0:
            await self.aclose()

    @asynccontextmanager
    async def session(self, timeout: float = 25.0):
        """Reuse a single httpx.AsyncClient across all GitHub requests within this scope."""
        self._session_depth += 1
        try:
            yield self
        finally:
            self._session_depth -= 1
            if self._session_depth <= 0:
                await self.aclose()

    @asynccontextmanager
    async def _acquire_client(self, timeout: float = 20.0):
        if self._session_depth > 0:
            current_loop = asyncio.get_running_loop()
            if (
                self._client is None
                or getattr(self._client, "is_closed", False)
                or (self._client_loop is not None and self._client_loop is not current_loop)
            ):
                self._client = httpx.AsyncClient(timeout=max(timeout, 25.0), trust_env=False)
                self._client_loop = current_loop
            yield self._client
            return
        async with httpx.AsyncClient(timeout=timeout, trust_env=False) as temp_client:
            yield temp_client

    def _handle_response_error(self, response: httpx.Response, context: str):
        if response.status_code == 404:
            raise GitHubNotFoundError(f"Repository not found on GitHub: {context}", status_code=404)
        elif response.status_code in (403, 429):
            rate_limit_remaining = response.headers.get("x-ratelimit-remaining", "0")
            if rate_limit_remaining == "0" or "rate limit" in response.text.lower():
                raise GitHubRateLimitError(
                    "GitHub API rate limit exceeded. Please configure GITHUB_TOKEN in .env or try again later.",
                    status_code=response.status_code,
                )
            raise GitHubAPIError(f"Access forbidden by GitHub: {response.text}", status_code=response.status_code)
        elif response.status_code == 401:
            raise GitHubAuthError("GitHub authentication failed. Check your GITHUB_TOKEN.", status_code=401)
        elif response.is_error:
            raise GitHubAPIError(
                f"GitHub API error ({response.status_code}): {response.text}",
                status_code=response.status_code,
            )

    async def _get_with_retries(
        self,
        client: httpx.AsyncClient,
        url: str,
        context: str,
        params: dict[str, Any] | None = None,
        max_retries: int = 3,
    ) -> httpx.Response:
        """Perform a GET request with bounded exponential-backoff retries on transient errors."""
        response: httpx.Response | None = None
        semaphore = self._get_request_semaphore()
        for attempt in range(max_retries):
            try:
                async with semaphore:
                    response = await client.get(
                        url,
                        headers=self.headers,
                        params=params,
                    )
                if response.status_code in (500, 502, 503, 504) and attempt < max_retries - 1:
                    logger.warning(
                        "GitHub transient error %d fetching %s (attempt %d/%d). Retrying...",
                        response.status_code,
                        context,
                        attempt + 1,
                        max_retries,
                    )
                    await asyncio.sleep(0.5 * (2**attempt))
                    continue
                return response
            except (httpx.TimeoutException, httpx.NetworkError) as exc:
                if attempt < max_retries - 1:
                    logger.warning(
                        "GitHub network/timeout error fetching %s: %s (attempt %d/%d). Retrying...",
                        context,
                        exc,
                        attempt + 1,
                        max_retries,
                    )
                    await asyncio.sleep(0.5 * (2**attempt))
                    continue
                raise GitHubAPIError(
                    f"GitHub request timed out or network error while fetching {context}: {exc}"
                ) from exc
        if response is None:
            raise GitHubAPIError(f"Failed to fetch {context}.")
        return response

    async def get_repository(self, owner: str, repo: str) -> dict[str, Any]:
        url = f"{self.BASE_URL}/repos/{owner}/{repo}"
        async with self._acquire_client(timeout=15.0) as client:
            response = await self._get_with_retries(client, url, f"{owner}/{repo}")
            if response.is_error:
                self._handle_response_error(response, f"{owner}/{repo}")
            return response.json()

    async def get_issues(
        self,
        owner: str,
        repo: str,
        max_pages: int | None = None,
        per_page: int = 100,
    ) -> list[dict[str, Any]]:
        """
        Retrieves all issue pages unless max_pages explicitly limits the scope.
        Pull requests returned by GitHub's Issues API are excluded.
        """
        url = f"{self.BASE_URL}/repos/{owner}/{repo}/issues"
        params = {
            "state": "all",
            "per_page": per_page,
            "page": 1,
            "sort": "created",
            "direction": "desc",
        }
        page_data = await self._get_paginated_items(
            url,
            params,
            f"{owner}/{repo} issues",
            max_pages,
            allow_numeric_wave_probing=True,
        )
        return [item for item in page_data if "pull_request" not in item]

    async def get_pull_requests(
        self,
        owner: str,
        repo: str,
        max_pages: int | None = None,
        per_page: int = 100,
    ) -> list[dict[str, Any]]:
        """
        Retrieves all pull-request pages unless max_pages explicitly limits scope.
        """
        url = f"{self.BASE_URL}/repos/{owner}/{repo}/pulls"
        params = {
            "state": "all",
            "per_page": per_page,
            "page": 1,
            "sort": "created",
            "direction": "desc",
        }
        return await self._get_paginated_items(
            url,
            params,
            f"{owner}/{repo} pull requests",
            max_pages,
            log_page_progress=True,
        )

    @staticmethod
    def _canonical_url(url: str) -> str:
        parts = urlsplit(url)
        query = sorted(parse_qsl(parts.query))
        return urlunsplit((parts.scheme.lower(), parts.netloc.lower(), parts.path.rstrip('/'), urlencode(query), ''))

    def _is_safe_pagination_url(self, next_url: str, initial_url: str) -> bool:
        base_parts = urlsplit(self.BASE_URL)
        next_parts = urlsplit(next_url)
        init_parts = urlsplit(initial_url)

        # Security check: scheme and host must strictly match api.github.com
        if next_parts.scheme != base_parts.scheme or next_parts.netloc != base_parts.netloc:
            return False

        init_path = init_parts.path.rstrip('/')
        next_path = next_parts.path.rstrip('/')

        # Direct path match
        if next_path == init_path:
            return True

        # Extract target resource tail from initial endpoint
        repos_match = re.match(r'^/repos/([^/]+)/([^/]+)/(.+)$', init_path)
        numeric_repo_match = re.match(r'^/repositories/(\d+)/(.+)$', init_path)

        if repos_match:
            owner, repo, expected_tail = repos_match.group(1), repos_match.group(2), repos_match.group(3)
            # Allowed next_path shapes:
            # 1. Same repo path: /repos/{owner}/{repo}/{expected_tail}
            if next_path == f'/repos/{owner}/{repo}/{expected_tail}':
                return True
            # 2. Canonical numeric repo id path returned by GitHub: /repositories/\d+/{expected_tail}
            next_numeric_match = re.match(r'^/repositories/\d+/(.+)$', next_path)
            if next_numeric_match and next_numeric_match.group(1) == expected_tail:
                return True
            return False

        elif numeric_repo_match:
            repo_id, expected_tail = numeric_repo_match.group(1), numeric_repo_match.group(2)
            if next_path == f'/repositories/{repo_id}/{expected_tail}':
                return True
            next_repos_match = re.match(r'^/repos/([^/]+)/([^/]+)/(.+)$', next_path)
            if next_repos_match and next_repos_match.group(3) == expected_tail:
                return True
            return False

        return False

    @staticmethod
    def _extract_pagination_links(response: httpx.Response) -> tuple[str, str | None, str | None]:
        raw_headers = getattr(response, "headers", None)
        link_header = raw_headers.get("link", "") if raw_headers is not None else ""
        if not isinstance(link_header, str):
            link_header = ""
        raw_links = getattr(response, "links", None)
        next_entry = raw_links.get("next", {}) if isinstance(raw_links, dict) else {}
        next_link = next_entry.get("url") if isinstance(next_entry, dict) else None
        if not isinstance(next_link, str):
            next_link = None
        last_entry = raw_links.get("last", {}) if isinstance(raw_links, dict) else {}
        last_link = last_entry.get("url") if isinstance(last_entry, dict) else None
        if not isinstance(last_link, str):
            last_link = None
        return link_header, next_link, last_link

    def _parse_paginated_response(
        self,
        response: httpx.Response,
        context: str,
        page_num: int,
        *,
        initial_url: str,
        current_url: str,
        log_page_progress: bool = False,
    ) -> tuple[list[dict[str, Any]], str | None, str | None]:
        if response.is_error:
            if log_page_progress:
                logger.warning(
                    "GitHub pull-request page failed: page=%d records=0 "
                    "has_next_page=false status_code=%d",
                    page_num,
                    response.status_code,
                )
            self._handle_response_error(response, f"{context} (page {page_num})")
        try:
            page_data = response.json()
        except ValueError as error:
            if log_page_progress:
                logger.warning(
                    "GitHub pull-request page was invalid: page=%d "
                    "records=unknown has_next_page=unknown",
                    page_num,
                )
            raise GitHubAPIError(
                f"GitHub returned invalid JSON while fetching {context} "
                f"(page {page_num})."
            ) from error
        if not isinstance(page_data, list) or any(
            not isinstance(item, dict) for item in page_data
        ):
            if log_page_progress:
                logger.warning(
                    "GitHub pull-request page was invalid: page=%d "
                    "records=unknown has_next_page=unknown",
                    page_num,
                )
            raise GitHubAPIError(
                f"GitHub returned an unexpected response while fetching {context} "
                f"(page {page_num})."
            )

        link_header, next_link, last_link = self._extract_pagination_links(response)
        if log_page_progress:
            logger.info(
                "GitHub pull-request page fetched: page=%d records=%d "
                "has_next_page=%s",
                page_num,
                len(page_data),
                bool(next_link),
            )
        if not next_link and re.search(r"\brel\s*=\s*['\"]?next\b", link_header, re.IGNORECASE):
            raise GitHubAPIError(
                f"GitHub returned an invalid pagination link while fetching {context}."
            )

        resolved_next: str | None = None
        if next_link:
            resolved_next = urljoin(current_url, next_link)
            if not self._is_safe_pagination_url(resolved_next, initial_url):
                raise GitHubAPIError(
                    f"GitHub returned an unexpected pagination link while fetching {context}."
                )

        resolved_last: str | None = None
        if last_link:
            resolved_last = urljoin(current_url, last_link)
            if not self._is_safe_pagination_url(resolved_last, initial_url):
                raise GitHubAPIError(
                    f"GitHub returned an unexpected pagination link while fetching {context}."
                )

        return page_data, resolved_next, resolved_last

    @staticmethod
    def _plan_concurrent_pages(
        next_url: str,
        last_url: str,
        max_pages: int | None,
    ) -> list[tuple[int, str]] | None:
        """
        Build explicit (page_number, url) targets for pages 2..last when GitHub provides
        compatible Link rel="next" and rel="last" page-numbered URLs.
        Returns None when metadata is ambiguous so callers fall back to sequential rel="next".
        """
        next_parts = urlsplit(next_url)
        last_parts = urlsplit(last_url)
        if (
            next_parts.scheme.lower() != last_parts.scheme.lower()
            or next_parts.netloc.lower() != last_parts.netloc.lower()
            or next_parts.path.rstrip("/") != last_parts.path.rstrip("/")
        ):
            return None

        next_query = parse_qsl(next_parts.query, keep_blank_values=True)
        last_query = parse_qsl(last_parts.query, keep_blank_values=True)
        next_page_vals = [v for k, v in next_query if k == "page"]
        last_page_vals = [v for k, v in last_query if k == "page"]
        if len(next_page_vals) != 1 or len(last_page_vals) != 1:
            return None
        if not next_page_vals[0].isdigit() or not last_page_vals[0].isdigit():
            return None

        next_page = int(next_page_vals[0])
        last_page = int(last_page_vals[0])
        if next_page < 2 or last_page < next_page:
            return None

        other_next = sorted((k, v) for k, v in next_query if k != "page")
        other_last = sorted((k, v) for k, v in last_query if k != "page")
        if other_next != other_last:
            return None

        target_last = min(last_page, max_pages) if max_pages is not None else last_page
        if target_last < next_page:
            return []

        base_params = [(k, v) for k, v in next_query if k != "page"]
        planned: list[tuple[int, str]] = []
        for page_num in range(next_page, target_last + 1):
            query_str = urlencode(base_params + [("page", str(page_num))])
            page_url = urlunsplit(
                (next_parts.scheme, next_parts.netloc, next_parts.path, query_str, next_parts.fragment)
            )
            planned.append((page_num, page_url))
        return planned

    @staticmethod
    def _build_numeric_wave_template(
        first_next_url: str,
        second_next_url: str,
    ) -> tuple[str, str, str, list[tuple[str, str]], str] | None:
        """
        Validate that two consecutive rel="next" links increment numeric `page` (2 -> 3)
        on the same endpoint and parameters (ignoring opaque cursor params `after`/`before`).
        Returns (scheme, netloc, path, base_params, fragment) when safe to probe numeric pages.
        """
        parts1 = urlsplit(first_next_url)
        parts2 = urlsplit(second_next_url)
        if (
            parts1.scheme.lower() != parts2.scheme.lower()
            or parts1.netloc.lower() != parts2.netloc.lower()
            or parts1.path.rstrip("/") != parts2.path.rstrip("/")
        ):
            return None

        q1 = parse_qsl(parts1.query, keep_blank_values=True)
        q2 = parse_qsl(parts2.query, keep_blank_values=True)
        p1_vals = [v for k, v in q1 if k == "page"]
        p2_vals = [v for k, v in q2 if k == "page"]
        if len(p1_vals) != 1 or len(p2_vals) != 1:
            return None
        if not p1_vals[0].isdigit() or not p2_vals[0].isdigit():
            return None

        if int(p1_vals[0]) != 2 or int(p2_vals[0]) != 3:
            return None

        cursor_keys = {"page", "after", "before"}
        non_cursor_1 = sorted((k, v) for k, v in q1 if k not in cursor_keys)
        non_cursor_2 = sorted((k, v) for k, v in q2 if k not in cursor_keys)
        if non_cursor_1 != non_cursor_2:
            return None

        base_params = [(k, v) for k, v in q2 if k not in cursor_keys]
        return (parts2.scheme, parts2.netloc, parts2.path, base_params, parts2.fragment)

    async def _fetch_pages_concurrently(
        self,
        client: httpx.AsyncClient,
        planned_pages: list[tuple[int, str]],
        *,
        context: str,
        initial_url: str,
        max_retries: int,
        log_page_progress: bool,
    ) -> dict[int, tuple[list[dict[str, Any]], str | None]]:
        page_results: dict[int, tuple[list[dict[str, Any]], str | None]] = {}
        queue: asyncio.Queue[tuple[int, str]] = asyncio.Queue()
        for entry in planned_pages:
            queue.put_nowait(entry)
        stop_event = asyncio.Event()
        worker_count = min(self._pagination_concurrency, len(planned_pages))

        async def _worker() -> None:
            while not stop_event.is_set():
                try:
                    page_num, page_url = queue.get_nowait()
                except asyncio.QueueEmpty:
                    return
                try:
                    response = await self._get_with_retries(
                        client,
                        page_url,
                        context,
                        params=None,
                        max_retries=max_retries,
                    )
                    page_data, next_link_on_page, _ = self._parse_paginated_response(
                        response,
                        context,
                        page_num,
                        initial_url=initial_url,
                        current_url=page_url,
                        log_page_progress=log_page_progress,
                    )
                    page_results[page_num] = (page_data, next_link_on_page)
                except BaseException:
                    stop_event.set()
                    raise
                finally:
                    queue.task_done()

        workers = [asyncio.create_task(_worker()) for _ in range(worker_count)]
        try:
            await asyncio.gather(*workers)
        except BaseException:
            stop_event.set()
            for worker in workers:
                if not worker.done():
                    worker.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            raise
        return page_results

    async def _get_paginated_items(
        self,
        url: str,
        params: dict[str, Any] | None,
        context: str,
        max_pages: int | None,
        log_page_progress: bool = False,
        allow_numeric_wave_probing: bool = False,
    ) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        visited_urls: set[str] = set()
        page_count = 0
        initial_url = url
        initial_params = dict(params or {})
        max_retries = 3
        next_link: str | None = None
        first_next_link: str | None = None
        async with self._acquire_client(timeout=20.0) as client:
            while url:
                canonical = self._canonical_url(url)
                if canonical in visited_urls:
                    raise GitHubAPIError(
                        f"GitHub returned a repeated pagination link while fetching {context}."
                    )
                visited_urls.add(canonical)

                response = await self._get_with_retries(
                    client,
                    url,
                    context,
                    params=params,
                    max_retries=max_retries,
                )

                params = None
                page_count += 1

                page_data, next_link, last_link = self._parse_paginated_response(
                    response,
                    context,
                    page_count,
                    initial_url=initial_url,
                    current_url=url,
                    log_page_progress=log_page_progress,
                )
                items.extend(page_data)

                if not page_data and not next_link:
                    break
                if max_pages is not None and page_count >= max_pages:
                    break

                # When page 1 provides both Link rel="next" and rel="last", fetch remaining known pages concurrently.
                if page_count in (1, 2) and next_link and last_link:
                    planned_pages = self._plan_concurrent_pages(next_link, last_link, max_pages)
                    if planned_pages is not None:
                        if not planned_pages:
                            break
                        unseen_planned: list[tuple[int, str]] = []
                        for p_num, p_url in planned_pages:
                            p_canonical = self._canonical_url(p_url)
                            if p_canonical in visited_urls:
                                raise GitHubAPIError(
                                    f"GitHub returned a repeated pagination link while fetching {context}."
                                )
                            visited_urls.add(p_canonical)
                            unseen_planned.append((p_num, p_url))

                        page_results = await self._fetch_pages_concurrently(
                            client,
                            unseen_planned,
                            context=context,
                            initial_url=initial_url,
                            max_retries=max_retries,
                            log_page_progress=log_page_progress,
                        )
                        for p_num, _ in unseen_planned:
                            p_data, _ = page_results[p_num]
                            items.extend(p_data)
                            page_count += 1

                        last_p_num = unseen_planned[-1][0]
                        _, tail_next_link = page_results[last_p_num]
                        next_link = tail_next_link
                        if (
                            (max_pages is not None and page_count >= max_pages)
                            or not tail_next_link
                            or self._canonical_url(tail_next_link) in visited_urls
                        ):
                            break
                        url = tail_next_link
                        continue

                if page_count == 1 and next_link and not last_link:
                    first_next_link = next_link

                # When rel="last" is absent on /issues (cursor-based Link), validate numeric page 2->3
                # progression and fetch subsequent pages in bounded concurrent waves of 4.
                if (
                    page_count == 2
                    and allow_numeric_wave_probing
                    and first_next_link
                    and next_link
                    and not last_link
                ):
                    wave_template = self._build_numeric_wave_template(first_next_link, next_link)
                    if wave_template is not None:
                        scheme, netloc, path, base_params, fragment = wave_template
                        wave_size = self._pagination_concurrency
                        per_page_val = int(initial_params.get("per_page", 100))
                        next_page_num = 3
                        while True:
                            end_page = next_page_num + wave_size - 1
                            if max_pages is not None:
                                end_page = min(end_page, max_pages)
                            if end_page < next_page_num:
                                break

                            wave_pages: list[tuple[int, str]] = []
                            for p_num in range(next_page_num, end_page + 1):
                                if p_num == 3:
                                    p_url = next_link
                                else:
                                    query_str = urlencode(base_params + [("page", str(p_num))])
                                    p_url = urlunsplit((scheme, netloc, path, query_str, fragment))
                                if not self._is_safe_pagination_url(p_url, initial_url):
                                    raise GitHubAPIError(
                                        f"GitHub returned an unexpected pagination link while fetching {context}."
                                    )
                                p_canonical = self._canonical_url(p_url)
                                if p_canonical in visited_urls:
                                    raise GitHubAPIError(
                                        f"GitHub returned a repeated pagination link while fetching {context}."
                                    )
                                visited_urls.add(p_canonical)
                                wave_pages.append((p_num, p_url))

                            wave_results = await self._fetch_pages_concurrently(
                                client,
                                wave_pages,
                                context=context,
                                initial_url=initial_url,
                                max_retries=max_retries,
                                log_page_progress=log_page_progress,
                            )

                            reached_end = False
                            for p_num, _ in wave_pages:
                                p_data, p_next_link = wave_results[p_num]
                                items.extend(p_data)
                                page_count += 1
                                next_link = p_next_link
                                if not p_data and not p_next_link:
                                    reached_end = True
                                    break
                                if not p_next_link and len(p_data) < per_page_val:
                                    reached_end = True
                                    break

                            if reached_end or (max_pages is not None and page_count >= max_pages):
                                break
                            next_page_num = end_page + 1
                        break

                if not next_link:
                    if len(page_data) < initial_params.get("per_page", 100):
                        break
                    parts = urlsplit(url)
                    query = dict(parse_qsl(parts.query))
                    next_page = int(query.get("page", initial_params.get("page", 1))) + 1
                    query = {**initial_params, **query, "page": next_page}
                    url = urlunsplit(
                        (parts.scheme, parts.netloc, parts.path, urlencode(query), parts.fragment)
                    )
                    continue
                url = next_link
        if log_page_progress:
            logger.info(
                "GitHub pull-request pagination finished: pages_fetched=%d "
                "total_records_fetched=%d has_next_page=%s",
                page_count,
                len(items),
                bool(next_link),
            )
        return items

    async def get_pull_request_commits(
        self,
        owner: str,
        repo: str,
        pull_number: int,
        max_pages: int = 3,
        per_page: int = 50,
    ) -> list[dict[str, Any]]:
        """
        Retrieves commits associated with a specific pull request.
        """
        commits: list[dict[str, Any]] = []
        async with self._acquire_client(timeout=20.0) as client:
            for page in range(1, max_pages + 1):
                url = f"{self.BASE_URL}/repos/{owner}/{repo}/pulls/{pull_number}/commits"
                params = {"per_page": per_page, "page": page}
                response = await self._get_with_retries(
                    client, url, f"{owner}/{repo} PR #{pull_number} commits (page {page})", params=params
                )
                if response.is_error:
                    self._handle_response_error(
                        response, f"{owner}/{repo} PR #{pull_number} commits (page {page})"
                    )

                page_data = response.json()
                if not isinstance(page_data, list) or len(page_data) == 0:
                    break

                for item in page_data:
                    commits.append(item)

                if len(page_data) < per_page:
                    break

        return commits

    async def get_pull_request_files(
        self,
        owner: str,
        repo: str,
        pull_number: int,
        max_pages: int = 3,
        per_page: int = 100,
    ) -> list[dict[str, Any]]:
        """
        Retrieves changed files and code diff patches for a specific pull request.
        """
        files: list[dict[str, Any]] = []
        async with self._acquire_client(timeout=20.0) as client:
            for page in range(1, max_pages + 1):
                url = f"{self.BASE_URL}/repos/{owner}/{repo}/pulls/{pull_number}/files"
                params = {"per_page": per_page, "page": page}
                response = await self._get_with_retries(
                    client, url, f"{owner}/{repo} PR #{pull_number} files (page {page})", params=params
                )
                if response.is_error:
                    self._handle_response_error(
                        response, f"{owner}/{repo} PR #{pull_number} files (page {page})"
                    )

                page_data = response.json()
                if not isinstance(page_data, list) or len(page_data) == 0:
                    break

                for item in page_data:
                    files.append(item)

                if len(page_data) < per_page:
                    break

        return files

    @staticmethod
    def _get_tree_via_git(owner: str, repo: str) -> list[dict[str, Any]]:
        """Fallback to git clone metadata when GitHub API tree endpoint is rate limited."""
        try:
            import os
            import shutil
            import subprocess
            import tempfile
            tmp_parent = tempfile.mkdtemp(prefix=f"repomind_{owner}_{repo}_")
            tmp_dir = os.path.join(tmp_parent, f"{owner}_{repo}")
            subprocess.run(
                ["git", "clone", "--depth", "1", "--filter=blob:none", "--no-checkout", f"https://github.com/{owner}/{repo}.git", tmp_dir],
                capture_output=True,
                check=True,
                timeout=30,
            )
            tree_res = subprocess.run(
                ["git", "-C", tmp_dir, "ls-tree", "-r", "HEAD"],
                capture_output=True,
                text=True,
                check=True,
                timeout=15,
            )
            entries = []
            for line in tree_res.stdout.strip().splitlines():
                parts = line.split(None, 3)
                if len(parts) == 4:
                    mode, type_, sha, path = parts
                    entries.append({"mode": mode, "type": type_, "sha": sha, "path": path, "size": 0})
            shutil.rmtree(tmp_parent, ignore_errors=True)
            return entries
        except Exception as e:
            logger.warning(f"Git CLI tree fallback failed for {owner}/{repo}: {e}")
            return []

    async def get_repository_tree_with_metadata(
        self, owner: str, repo: str, default_branch: str = "main"
    ) -> dict[str, Any]:
        """
        Retrieves the repository tree and metadata (including truncation status and resolved branch).
        Dynamically resolves the repository's actual default branch if `main` and `master` are absent.
        Returns {"tree": list[dict[str, Any]], "truncated": bool, "sha": str | None, "branch": str}
        """
        resolved_branch = (default_branch or "main").strip() or "main"
        async with self._acquire_client(timeout=25.0) as client:
            async def _resolve_branch_tree(headers_to_use: dict[str, str]) -> tuple[httpx.Response, str]:
                branch = resolved_branch
                resp = await client.get(
                    f"{self.BASE_URL}/repos/{owner}/{repo}/git/trees/{branch}?recursive=1",
                    headers=headers_to_use,
                )
                tried = {branch}
                if resp.status_code == 404 and "master" not in tried:
                    tried.add("master")
                    master_resp = await client.get(
                        f"{self.BASE_URL}/repos/{owner}/{repo}/git/trees/master?recursive=1",
                        headers=headers_to_use,
                    )
                    if master_resp.status_code != 404 or branch == "main":
                        resp = master_resp
                        if master_resp.status_code == 200:
                            branch = "master"

                if resp.status_code == 404:
                    repo_resp = await client.get(
                        f"{self.BASE_URL}/repos/{owner}/{repo}",
                        headers=headers_to_use,
                    )
                    if repo_resp.status_code == 200:
                        actual_default = (repo_resp.json() or {}).get("default_branch")
                        if actual_default and actual_default not in tried:
                            tried.add(actual_default)
                            branch_resp = await client.get(
                                f"{self.BASE_URL}/repos/{owner}/{repo}/git/trees/{actual_default}?recursive=1",
                                headers=headers_to_use,
                            )
                            resp = branch_resp
                            branch = actual_default
                return resp, branch

            response, resolved_branch = await _resolve_branch_tree(self.headers)
            if response.status_code == 401 and "Authorization" in self.headers:
                unauth_headers = {k: v for k, v in self.headers.items() if k != "Authorization"}
                response, resolved_branch = await _resolve_branch_tree(unauth_headers)

            if response.status_code == 403:
                # REST API rate limited - fall back to Git CLI shallow metadata
                git_tree = self._get_tree_via_git(owner, repo)
                if git_tree:
                    return {"tree": git_tree, "truncated": False, "sha": None, "branch": resolved_branch}

            if response.is_error:
                self._handle_response_error(response, f"{owner}/{repo} tree")

            data = response.json()
            return {
                "tree": data.get("tree", []),
                "truncated": bool(data.get("truncated", False)),
                "sha": data.get("sha"),
                "branch": resolved_branch,
            }

    async def get_repository_tree(
        self, owner: str, repo: str, default_branch: str = "main"
    ) -> list[dict[str, Any]]:
        """
        Retrieves the repository tree recursively using the GitHub Git Trees API.
        """
        meta = await self.get_repository_tree_with_metadata(owner, repo, default_branch)
        return meta.get("tree", [])

    async def get_file_content_bytes(
        self,
        owner: str,
        repo: str,
        path: str,
        ref: str = "HEAD",
        client: httpx.AsyncClient | None = None,
    ) -> tuple[bytes | None, str | None]:
        """
        Fetches the raw bytes of a single repository file at ref, optionally reusing a shared httpx.AsyncClient.
        Returns (content_bytes, error_reason).
        """
        safe_path = quote(path.lstrip("/"), safe="/")
        raw_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{ref}/{safe_path}"
        headers = {}
        if self.token:
            headers["Authorization"] = f"token {self.token}"

        async def _fetch_with(active_client: httpx.AsyncClient) -> tuple[bytes | None, str | None]:
            response = await active_client.get(raw_url, headers=headers)
            if response.status_code == 200:
                return response.content, None
            if headers and response.status_code in (401, 403, 404):
                unauth_response = await active_client.get(raw_url)
                if unauth_response.status_code == 200:
                    return unauth_response.content, None
                if unauth_response.status_code == 404:
                    return None, "file_not_found"
                if unauth_response.status_code in (401, 403):
                    return None, "auth_or_rate_limit"

            if ref == "HEAD":
                for fallback_ref in ("master", "main"):
                    fallback_url = f"https://raw.githubusercontent.com/{owner}/{repo}/{fallback_ref}/{safe_path}"
                    fallback_res = await active_client.get(fallback_url)
                    if fallback_res.status_code == 200:
                        return fallback_res.content, None

            if response.status_code == 404:
                return None, "file_not_found"
            if response.status_code in (401, 403):
                return None, "auth_or_rate_limit"
            return None, f"http_status_{response.status_code}"

        try:
            if client is not None:
                return await _fetch_with(client)
            async with self._acquire_client(timeout=15.0) as own_client:
                return await _fetch_with(own_client)
        except httpx.TimeoutException:
            return None, "transient_network_timeout"
        except Exception as e:
            return None, f"network_error: {str(e)}"

    async def get_file_content(
        self,
        owner: str,
        repo: str,
        path: str,
        ref: str = "HEAD",
        client: httpx.AsyncClient | None = None,
    ) -> str | None:
        """
        Fetches the raw text content of a single repository file.
        """
        content_bytes, _ = await self.get_file_content_bytes(owner, repo, path, ref=ref, client=client)
        if content_bytes is not None:
            try:
                return content_bytes.decode("utf-8")
            except UnicodeDecodeError:
                return content_bytes.decode("latin-1", errors="replace")
        return None

    async def resolve_issue_baseline_commit(
        self,
        owner: str,
        repo: str,
        issue_number: int | None = None,
        pinned_commit_sha: str | None = None,
        issue_state: str | None = None,
    ) -> dict[str, Any]:
        """
        Determines the exact target commit SHA for historical baseline reconstruction.
        Hierarchy:
        1. Explicit `pinned_commit_sha` (strict: never silently falls back to HEAD if invalid).
        2. Linked merged/closed PR pre-fix commit (`merge_parents[0]` or `base.sha`) or closing commit parent.
        3. Repository default branch HEAD ONLY when open / non-historical and reachable.
        """
        async with self._acquire_client(timeout=20.0) as client:
            async def _get(url: str, extra_headers: dict[str, str] | None = None) -> tuple[int, Any]:
                req_headers = {**self.headers, **(extra_headers or {})}
                try:
                    resp = await client.get(url, headers=req_headers)
                    if resp.status_code == 401 and "Authorization" in req_headers:
                        unauth = {k: v for k, v in req_headers.items() if k != "Authorization"}
                        resp = await client.get(url, headers=unauth)
                    if resp.status_code == 200:
                        return 200, resp.json()
                    return resp.status_code, None
                except Exception as exc:
                    logger.warning(f"GitHub HTTP request failed for {url}: {exc}")
                    return 503, None

            # 1. Explicit commit pin takes strict precedence
            if pinned_commit_sha and pinned_commit_sha.strip():
                ref = pinned_commit_sha.strip()
                status, data = await _get(f"{self.BASE_URL}/repos/{owner}/{repo}/commits/{ref}")
                if status == 200 and isinstance(data, dict) and data.get("sha"):
                    return {
                        "commit_sha": data["sha"],
                        "source": "explicit_commit_pin",
                        "strict_historical": True,
                        "pr_number": None,
                        "base_sha": None,
                        "merge_commit_sha": None,
                        "error": None,
                    }
                return {
                    "commit_sha": None,
                    "source": "pinned_commit_unverified",
                    "strict_historical": True,
                    "pr_number": None,
                    "base_sha": None,
                    "merge_commit_sha": None,
                    "error": f"Pinned commit '{ref}' could not be verified on GitHub (status={status}).",
                }

            # 2. Automatic PR / closing-commit resolution for tracked issues
            if issue_number and issue_number > 0:
                tl_status, tl = await _get(
                    f"{self.BASE_URL}/repos/{owner}/{repo}/issues/{issue_number}/timeline?per_page=100",
                    {"Accept": "application/vnd.github+json"},
                )
                closing_commits: list[str] = []
                candidate_prs: dict[int, dict[str, Any]] = {}

                if tl_status == 200 and isinstance(tl, list):
                    for ev in tl:
                        ev_type = ev.get("event")
                        if ev_type == "cross-referenced":
                            src = (ev.get("source") or {}).get("issue") or {}
                            if src.get("pull_request") and src.get("number"):
                                pnum = int(src["number"])
                                if pnum not in candidate_prs:
                                    ps, pd = await _get(f"{self.BASE_URL}/repos/{owner}/{repo}/pulls/{pnum}")
                                    if ps == 200 and isinstance(pd, dict):
                                        candidate_prs[pnum] = pd
                        elif ev_type in ("closed", "referenced", "merged") and ev.get("commit_id"):
                            cid = str(ev["commit_id"])
                            if cid not in closing_commits:
                                closing_commits.append(cid)

                for cid in closing_commits[:3]:
                    ps, plist = await _get(f"{self.BASE_URL}/repos/{owner}/{repo}/commits/{cid}/pulls")
                    if ps == 200 and isinstance(plist, list):
                        for pd in plist:
                            if pd.get("number"):
                                candidate_prs[int(pd["number"])] = pd

                if not candidate_prs and (issue_state or "").lower() == "closed":
                    qs, sr = await _get(f"{self.BASE_URL}/search/issues?q=repo:{owner}/{repo}+type:pr+{issue_number}&per_page=5")
                    if qs == 200 and isinstance(sr, dict):
                        for item in sr.get("items") or []:
                            pnum = item.get("number")
                            if pnum and int(pnum) not in candidate_prs:
                                ps, pd = await _get(f"{self.BASE_URL}/repos/{owner}/{repo}/pulls/{int(pnum)}")
                                if ps == 200 and isinstance(pd, dict):
                                    candidate_prs[int(pnum)] = pd

                merged_prs = [p for p in candidate_prs.values() if p.get("merged_at")]
                chosen_pr = merged_prs[0] if merged_prs else (list(candidate_prs.values())[0] if candidate_prs else None)
                if chosen_pr:
                    base_sha = (chosen_pr.get("base") or {}).get("sha")
                    merge_sha = chosen_pr.get("merge_commit_sha")
                    pre_fix_sha = base_sha
                    if chosen_pr.get("merged_at") and merge_sha:
                        cs, cdata = await _get(f"{self.BASE_URL}/repos/{owner}/{repo}/commits/{merge_sha}")
                        if cs == 200 and isinstance(cdata, dict) and cdata.get("parents"):
                            pre_fix_sha = cdata["parents"][0].get("sha") or base_sha
                    if pre_fix_sha:
                        return {
                            "commit_sha": pre_fix_sha,
                            "source": "pr_pre_fix_commit",
                            "strict_historical": True,
                            "pr_number": chosen_pr.get("number"),
                            "base_sha": base_sha,
                            "merge_commit_sha": merge_sha,
                            "error": None,
                        }

                # Fallback to closing commit's parent if issue was closed directly by commit without PR
                if (issue_state or "").lower() == "closed" and closing_commits:
                    cs, cdata = await _get(f"{self.BASE_URL}/repos/{owner}/{repo}/commits/{closing_commits[0]}")
                    if cs == 200 and isinstance(cdata, dict) and cdata.get("parents"):
                        return {
                            "commit_sha": cdata["parents"][0].get("sha"),
                            "source": "closing_commit_parent",
                            "strict_historical": True,
                            "pr_number": None,
                            "base_sha": None,
                            "merge_commit_sha": closing_commits[0],
                            "error": None,
                        }

            # 3. Default branch HEAD when no historical commit/PR applies
            rs, rdata = await _get(f"{self.BASE_URL}/repos/{owner}/{repo}")
            def_branch = (rdata.get("default_branch") if rs == 200 and isinstance(rdata, dict) else None) or "main"
            bs, bdata = await _get(f"{self.BASE_URL}/repos/{owner}/{repo}/branches/{def_branch}")
            head_sha = ((bdata.get("commit") or {}).get("sha")) if bs == 200 and isinstance(bdata, dict) else None
            return {
                "commit_sha": head_sha,
                "source": "repository_head" if head_sha else "head_unavailable",
                "strict_historical": False,
                "pr_number": None,
                "base_sha": None,
                "merge_commit_sha": None,
                "error": None if head_sha else f"Could not resolve branch '{def_branch}' HEAD.",
            }
