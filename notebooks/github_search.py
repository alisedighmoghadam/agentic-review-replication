"""GitHub Search API helper shared by the notebooks in this folder.

It takes care of:
  * authentication (``GITHUB_TOKEN`` / ``GH_TOKEN`` from the environment or the repo's
    ``.env`` file, falling back to ``gh auth token``),
  * GitHub's search rate limits (code search: 10 req/min, other search: 30 req/min),
    including primary/secondary rate-limit responses and transient server errors,
  * an on-disk cache of every response, so an interrupted run resumes for free,
  * the 1,000-results-per-query cap, by recursively splitting a query on a
    numeric (``size:``) or date (``created:``) qualifier until every slice fits,
  * batched GraphQL look-ups of repository metadata / pull-request counts
    (``fetch_repo_stats``), cached in a JSON-lines file.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import requests
from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parent.parent
DOTENV_PATH = REPO_ROOT / ".env"

API_URL = "https://api.github.com"
MAX_RESULTS = 1000                  # GitHub search never returns more than 1,000 hits per query
PER_PAGE = 100                      # largest page size the search endpoints allow
MAX_INDEXED_FILE_SIZE = 384 * 1024  # code search only indexes files smaller than 384 KB

# Authenticated limits are 10 req/min for /search/code and 30 req/min for the other
# search endpoints, 5,000 req/hour for the rest of the REST API ("core") and 5,000
# points/hour for GraphQL (the queries used here cost 1 point each).
# A little slack keeps us under the limit despite clock skew.
MIN_SECONDS_BETWEEN_CALLS = {"code": 6.5, "issues": 2.2, "graphql": 0.75, "core": 0.75}


class GitHubSearchError(RuntimeError):
    """A non-retryable error returned by the GitHub API (e.g. 401, 422)."""

    def __init__(self, status: int, message: str, query: str = ""):
        super().__init__(f"HTTP {status} for query {query!r}: {message}")
        self.status = status
        self.query = query


def get_token() -> str:
    """Return a GitHub token, looking in this order:

    1. ``GITHUB_TOKEN`` / ``GH_TOKEN`` already set in the environment,
    2. the same variables in ``<repo root>/.env`` (never overrides 1.),
    3. ``gh auth token`` from the GitHub CLI, if installed.
    """
    load_dotenv(DOTENV_PATH, override=False)
    token = (os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "").strip()
    if not token and shutil.which("gh"):
        proc = subprocess.run(["gh", "auth", "token"], capture_output=True, text=True)
        token = proc.stdout.strip()
    if not token:
        raise RuntimeError(
            "No GitHub token found. Create a personal access token at "
            "https://github.com/settings/tokens (no scopes are needed for public data) "
            f"and add the line `GITHUB_TOKEN=<token>` to {DOTENV_PATH} "
            "(or `export GITHUB_TOKEN=...`, or install the GitHub CLI and run `gh auth login`)."
        )
    return token

if __name__ == "__main__":
    print(f"Using GitHub token: {get_token()[:4]}...{get_token()[-4:]}")
# --------------------------------------------------------------------------------------
# Result trimming: keep only the fields the notebooks use, so the cache stays small.
# --------------------------------------------------------------------------------------
def trim_code_item(item: dict) -> dict:
    repo = item.get("repository") or {}
    return {
        "repo": repo.get("full_name"),
        "repo_url": repo.get("html_url"),
        "is_fork": repo.get("fork"),
        "is_private": repo.get("private"),
        "path": item.get("path"),
        "file_url": item.get("html_url"),
        # text-match fragments around the hit in the file content (needs the
        # application/vnd.github.text-match+json Accept header)
        "fragments": [
            m.get("fragment", "")
            for m in (item.get("text_matches") or [])
            if m.get("property") == "content"
        ],
    }


def trim_issue_item(item: dict) -> dict:
    # repository_url looks like https://api.github.com/repos/<owner>/<name>
    repo = "/".join((item.get("repository_url") or "").rstrip("/").split("/")[-2:])
    return {
        "repo": repo,
        "number": item.get("number"),
        "pr_url": item.get("html_url"),
        "state": item.get("state"),
        "created_at": item.get("created_at"),
        "author": (item.get("user") or {}).get("login"),
    }


TRIMMERS: Dict[str, Callable[[dict], dict]] = {"code": trim_code_item, "issues": trim_issue_item}


# --------------------------------------------------------------------------------------
# Client
# --------------------------------------------------------------------------------------
class GitHubSearch:
    """Thin, rate-limit-aware, caching wrapper around ``GET /search/{kind}``."""

    def __init__(self, token: str, cache_dir, refresh: bool = False, max_retries: int = 8,
                 log: Callable[[str], None] = print):
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github.text-match+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "ai-pr-review-tools-study",
        })
        self.cache_dir = Path(cache_dir)
        self.refresh = refresh
        self.max_retries = max_retries
        self.log = log
        self.api_calls = 0
        self.cache_hits = 0
        self._last_call: Dict[str, float] = {}

    # ---- public -----------------------------------------------------------------------
    def rate_limit(self) -> dict:
        """Current quotas (this endpoint does not count against any limit)."""
        resp = self.session.get(f"{API_URL}/rate_limit", timeout=30)
        if resp.status_code != 200:
            raise GitHubSearchError(resp.status_code, _error_message(resp), "/rate_limit")
        return resp.json()["resources"]

    def search(self, kind: str, query: str, page: int = 1, per_page: int = PER_PAGE,
               sort: Optional[str] = None, order: Optional[str] = None) -> dict:
        """One page of ``GET /search/{kind}`` (kind = "code" or "issues").

        Returns ``{"query", "page", "total_count", "incomplete_results", "items"}`` where
        items are trimmed with ``TRIMMERS[kind]``. Complete responses are cached on disk.
        """
        cache_file = self._cache_path(kind, query, page, per_page, sort, order)
        if not self.refresh and cache_file.exists():
            self.cache_hits += 1
            return json.loads(cache_file.read_text(encoding="utf-8"))

        params = {"q": query, "page": page, "per_page": per_page}
        if sort:
            params.update(sort=sort, order=order or "desc")
        for attempt in range(1, 4):
            data = self._get(f"/search/{kind}", params, kind)
            if not data.get("incomplete_results"):
                break
            self.log(f"    incomplete_results for {query!r} (page {page}); attempt {attempt}/3")

        result = {
            "query": query,
            "page": page,
            "total_count": int(data.get("total_count") or 0),
            "incomplete_results": bool(data.get("incomplete_results")),
            "items": [TRIMMERS[kind](i) for i in data.get("items", [])],
        }
        if not result["incomplete_results"]:  # incomplete pages are re-fetched on the next run
            tmp = cache_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(result), encoding="utf-8")
            tmp.replace(cache_file)
        return result

    # ---- internals --------------------------------------------------------------------
    def _cache_path(self, kind: str, query: str, page: int, per_page: int,
                    sort: Optional[str], order: Optional[str]) -> Path:
        parts = [query, page, per_page] + ([sort, order] if sort else [])
        key = hashlib.sha1(json.dumps(parts).encode("utf-8")).hexdigest()
        folder = self.cache_dir / kind
        folder.mkdir(parents=True, exist_ok=True)
        return folder / f"{key}.json"

    def _pace(self, kind: str) -> None:
        gap = MIN_SECONDS_BETWEEN_CALLS.get(kind, 2.2)
        last = self._last_call.get(kind)
        if last is not None:
            wait = gap - (time.monotonic() - last)
            if wait > 0:
                time.sleep(wait)
        self._last_call[kind] = time.monotonic()

    def graphql(self, query: str, variables: Optional[dict] = None,
                max_retries: Optional[int] = None) -> dict:
        """``POST /graphql``; returns the whole body (``{"data": ..., "errors": [...]}``)."""
        body: dict = {}
        for _ in range(3):
            body = self._request("POST", "/graphql", "graphql", max_retries=max_retries,
                                 json_body={"query": query, "variables": variables or {}})
            if not any(e.get("type") == "RATE_LIMITED" for e in body.get("errors") or []):
                return body
            self.log("    GraphQL rate limited; waiting 60s")
            time.sleep(60)
        return body

    def rest(self, path: str, params: Optional[dict] = None) -> dict:
        """Uncached ``GET`` of any other REST endpoint (5,000 requests/hour quota)."""
        return self._request("GET", path, "core", params=params)

    def _get(self, path: str, params: dict, kind: str) -> dict:
        return self._request("GET", path, kind, params=params)

    def _request(self, method: str, path: str, kind: str, params: Optional[dict] = None,
                 json_body: Optional[dict] = None, max_retries: Optional[int] = None) -> dict:
        query = (params or {}).get("q", path)
        max_retries = max_retries or self.max_retries
        for attempt in range(1, max_retries + 1):
            self._pace(kind)
            try:
                resp = self.session.request(method, API_URL + path, params=params, json=json_body,
                                            timeout=60)
            except requests.RequestException as exc:
                wait = min(10 * attempt, 120)
                self.log(f"    network error ({exc.__class__.__name__}); retrying in {wait}s")
                time.sleep(wait)
                continue
            self.api_calls += 1

            if resp.status_code == 200:
                if resp.headers.get("x-ratelimit-remaining") == "0":
                    wait = _seconds_until_reset(resp)
                    self.log(f"    quota used up; sleeping {wait:.0f}s until reset")
                    time.sleep(wait)
                return resp.json()

            wait = _rate_limit_wait(resp, attempt)
            if wait is not None:
                self.log(f"    rate limited (HTTP {resp.status_code}); sleeping {wait:.0f}s")
                time.sleep(wait)
                continue
            if resp.status_code >= 500:
                wait = min(15 * attempt, 300)
                self.log(f"    server error (HTTP {resp.status_code}); retrying in {wait}s")
                time.sleep(wait)
                continue
            raise GitHubSearchError(resp.status_code, _error_message(resp), query)
        raise GitHubSearchError(-1, f"gave up after {max_retries} attempts", query)


def _seconds_until_reset(resp: requests.Response) -> float:
    reset = float(resp.headers.get("x-ratelimit-reset", time.time() + 60))
    return max(reset - time.time(), 0) + 2


def _rate_limit_wait(resp: requests.Response, attempt: int) -> Optional[float]:
    """Seconds to wait if ``resp`` is a rate-limit response, else None."""
    if resp.status_code not in (403, 429):
        return None
    if "retry-after" in resp.headers:
        return float(resp.headers["retry-after"]) + 1
    if resp.headers.get("x-ratelimit-remaining") == "0":
        return _seconds_until_reset(resp)
    if resp.status_code == 429 or "rate limit" in resp.text.lower():
        return min(60 * attempt, 600)  # secondary rate limit: back off progressively
    return None  # a real 403 (e.g. bad token) -> raise


def _error_message(resp: requests.Response) -> str:
    try:
        body = resp.json()
    except ValueError:
        return resp.text[:300]
    msg = body.get("message", "")
    if body.get("errors"):
        msg += " " + json.dumps(body["errors"])[:300]
    return msg


# --------------------------------------------------------------------------------------
# Getting past the 1,000-result cap
# --------------------------------------------------------------------------------------
class SizePartition:
    """Split a code-search query on the ``size:`` qualifier (file size in bytes).

    A single byte size can still hold > 1,000 hits (e.g. thousands of repos that copied the
    same template workflow verbatim). Such a slice is read from both ends of the (deprecated
    but still accepted) ``sort=indexed`` ordering, which reaches up to 2,000 of its hits.
    """

    orderings = [("indexed", "asc"), ("indexed", "desc")]

    def __init__(self, lo: int = 0, hi: int = MAX_INDEXED_FILE_SIZE):
        self.initial = (lo, hi)

    @staticmethod
    def qualifier(lo: int, hi: int) -> str:
        return f"size:{lo}..{hi}"

    @staticmethod
    def split(lo: int, hi: int) -> Optional[List[Tuple[int, int]]]:
        if hi <= lo:
            return None
        mid = (lo + hi) // 2
        return [(lo, mid), (mid + 1, hi)]


class CreatedPartition:
    """Split an issue/PR search on the ``created:`` timestamp qualifier (UTC, 1 s resolution).

    Use fixed start/end values (not ``now()``): the dates are part of every query, so they
    must stay the same between runs for the cache to be reused.
    """

    orderings = [("created", "asc"), ("created", "desc")]

    def __init__(self, start: datetime, end: datetime):
        self.initial = (_utc(start), _utc(end))

    @staticmethod
    def qualifier(lo: datetime, hi: datetime) -> str:
        return f"created:{_iso(lo)}..{_iso(hi)}"

    @staticmethod
    def split(lo: datetime, hi: datetime) -> Optional[List[Tuple[datetime, datetime]]]:
        if hi <= lo:
            return None
        mid = (lo + (hi - lo) / 2).replace(microsecond=0)
        return [(lo, mid), (mid + timedelta(seconds=1), hi)]


def _utc(dt: datetime) -> datetime:
    dt = dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    return dt.replace(microsecond=0)


def _iso(dt: datetime) -> str:
    return dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")


def collect_all(client: GitHubSearch, kind: str, base_query: str, partition,
                progress_every: int = 20, log: Callable[[str], None] = print):
    """Fetch every hit of ``base_query``, splitting it with ``partition`` (a SizePartition
    or CreatedPartition) until each slice has at most 1,000 hits.

    Returns ``(items, capped)``. ``capped`` lists slices that still had more than 1,000 hits,
    could not be split further and could not be fully read even from both ends; their
    ``missing`` hits are beyond what the API can return.
    """
    items: List[dict] = []
    capped: List[dict] = []
    stack = [partition.initial]
    slices_done = 0
    while stack:
        lo, hi = stack.pop()
        query = f"{base_query} {partition.qualifier(lo, hi)}"
        first = client.search(kind, query, page=1)
        total = first["total_count"]

        if total > MAX_RESULTS:
            halves = partition.split(lo, hi)
            if halves:
                stack.extend(reversed(halves))  # lower half is processed first
                continue

        slice_items = list(first["items"]) + _pages(client, kind, query, total, start_page=2)
        if total > MAX_RESULTS:
            # Cannot split further: read the slice from both ends to reach up to 2,000 hits.
            for sort, order in partition.orderings:
                slice_items += _pages(client, kind, query, total, sort=sort, order=order)
            slice_items = _dedupe(slice_items)
            if len(slice_items) < total:
                capped.append({"query": query, "total_count": total, "retrieved": len(slice_items),
                               "missing": total - len(slice_items)})
                log(f"    ! {query!r}: {total:,} hits in a slice that cannot be split further; "
                    f"retrieved {len(slice_items):,} (API limit)")
        items.extend(slice_items)

        slices_done += 1
        if slices_done % progress_every == 0 or not stack:
            log(f"    {slices_done} slices done, {len(items):,} hits so far "
                f"(API calls: {client.api_calls:,}, cache hits: {client.cache_hits:,})")
    return items, capped


def _pages(client: GitHubSearch, kind: str, query: str, total: int, start_page: int = 1,
           sort: Optional[str] = None, order: Optional[str] = None) -> List[dict]:
    """Items from pages ``start_page``.. of a query with ``total`` hits (max 1,000 reachable)."""
    out: List[dict] = []
    for page in range(start_page, math.ceil(min(total, MAX_RESULTS) / PER_PAGE) + 1):
        res = client.search(kind, query, page=page, sort=sort, order=order)
        if not res["items"]:
            break
        out.extend(res["items"])
    return out


def _dedupe(items: List[dict]) -> List[dict]:
    seen, out = set(), []
    for item in items:
        key = item.get("file_url") or item.get("pr_url") or json.dumps(item, sort_keys=True)
        if key not in seen:
            seen.add(key)
            out.append(item)
    return out


def estimate_hours(total_count: float, kind: str) -> float:
    """Rough wall-clock time to page through ``total_count`` uncached hits."""
    calls = math.ceil(total_count / PER_PAGE) * 1.15 + 20  # + slicing probes
    return calls * MIN_SECONDS_BETWEEN_CALLS[kind] / 3600


# --------------------------------------------------------------------------------------
# Repository metadata / pull-request counts via GraphQL
# --------------------------------------------------------------------------------------
REPO_STATS_FRAGMENT = """
fragment RepoStats on Repository {
  nameWithOwner
  url
  isFork
  isArchived
  isPrivate
  stargazerCount
  forkCount
  createdAt
  pushedAt
  primaryLanguage { name }
  pullRequests { totalCount }
  merged: pullRequests(states: MERGED) { totalCount }
}
"""

# Error types that will not change on a retry: record them instead of re-querying.
_PERMANENT_GRAPHQL_ERRORS = {"NOT_FOUND", "FORBIDDEN"}


def _repo_stats_query(repos: List[str]) -> str:
    lines = []
    for i, full_name in enumerate(repos):
        owner, name = full_name.split("/", 1)
        lines.append(f"  r{i}: repository(owner: {json.dumps(owner)}, name: {json.dumps(name)}) "
                     "{ ...RepoStats }")
    return "query {\n" + "\n".join(lines) + "\n  rateLimit { cost remaining resetAt }\n}\n" \
        + REPO_STATS_FRAGMENT


def _flatten_repo(repo: str, node: dict) -> dict:
    return {
        "repo": repo,
        "status": "ok",
        "name_with_owner": node["nameWithOwner"],  # differs from `repo` if it was renamed
        "url": node["url"],
        "is_fork": node["isFork"],
        "is_archived": node["isArchived"],
        "is_private": node["isPrivate"],
        "stars": node["stargazerCount"],
        "forks": node["forkCount"],
        "created_at": node["createdAt"],
        "pushed_at": node["pushedAt"],
        "language": (node.get("primaryLanguage") or {}).get("name"),
        "prs_total": node["pullRequests"]["totalCount"],  # open + closed + merged
        "prs_merged": node["merged"]["totalCount"],
    }


def fetch_repo_stats(client: GitHubSearch, repos, cache_file, batch_size: int = 50,
                     progress_every: int = 20, log: Callable[[str], None] = print) -> List[dict]:
    """Pull-request counts and basic metadata for every ``"owner/name"`` in ``repos``.

    Repositories are looked up ``batch_size`` at a time in one GraphQL query (about 1 point
    of the 5,000-points/hour quota per batch). Every result, including repos that no longer
    exist (``status="not_found"``) or are blocked (``"forbidden"``), is appended to
    ``cache_file`` (JSON lines), so a re-run only queries repos that are still missing.
    A batch that keeps failing (GraphQL returns 502 when a query times out) is retried as
    two halves, down to single repositories.
    """
    cache_file = Path(cache_file)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    done: Dict[str, dict] = {}
    if cache_file.exists():
        for line in cache_file.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done[rec["repo"]] = rec

    wanted = list(dict.fromkeys(repos))
    todo = [r for r in wanted if r not in done]
    queue = [todo[i:i + batch_size] for i in range(0, len(todo), batch_size)]
    log(f"{len(wanted) - len(todo):,} repos cached, {len(todo):,} to query "
        f"(~{len(queue):,} GraphQL calls)")

    batches_done = 0
    with cache_file.open("a", encoding="utf-8") as fh:
        while queue:
            batch = queue.pop(0)
            try:
                body = client.graphql(_repo_stats_query(batch), max_retries=2)
                data = body.get("data") or {}
                if not data and body.get("errors"):  # whole query failed (e.g. timeout)
                    raise GitHubSearchError(200, json.dumps(body["errors"])[:300], "graphql")
            except GitHubSearchError as exc:
                if len(batch) > 1:
                    mid = len(batch) // 2
                    queue[:0] = [batch[:mid], batch[mid:]]
                    log(f"    batch of {len(batch)} failed ({exc}); retrying as two halves")
                else:
                    log(f"    ! {batch[0]}: {exc}; skipped (retried on the next run)")
                continue

            errors = {e["path"][0]: e for e in body.get("errors") or [] if e.get("path")}
            for i, repo in enumerate(batch):
                node, err = data.get(f"r{i}"), errors.get(f"r{i}")
                if node:
                    rec = _flatten_repo(repo, node)
                elif err and err.get("type") in _PERMANENT_GRAPHQL_ERRORS:
                    rec = {"repo": repo, "status": err["type"].lower()}
                else:
                    log(f"    ! {repo}: {(err or {}).get('message', 'no data')}; "
                        "skipped (retried on the next run)")
                    continue
                done[repo] = rec
                fh.write(json.dumps(rec) + "\n")
            fh.flush()

            batches_done += 1
            if batches_done % progress_every == 0 or not queue:
                log(f"    {batches_done:,} batches done, {sum(r in done for r in wanted):,}/"
                    f"{len(wanted):,} repos have stats (API calls: {client.api_calls:,})")
    return [done[r] for r in wanted if r in done]
