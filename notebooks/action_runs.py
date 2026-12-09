"""Workflow runs of the AI-review Action workflows, and the pull requests they ran on.

Helper for ``04_action_prs.ipynb``.

A repository uses an Action through a workflow file in ``.github/workflows/``. Every time
that workflow is triggered GitHub records a *workflow run*, so the runs of the workflow
file are the most direct record of the Action touching a pull request:

* ``probe_workflow`` / ``complete_workflow`` list the runs of one workflow file
  (``GET /repos/{owner}/{repo}/actions/workflows/{file}/runs``) and keep only runs whose
  jobs were not skipped or blocked (``KEEP_CONCLUSIONS``). Each workflow file is cached as
  one JSON file, so an interrupted run resumes where it stopped.
* ``PrMatcher`` / ``resolve_runs`` link every run to its pull request, in this order:

  1. the run's own ``pull_requests`` field (filled in for PRs from a branch of the same
     repository),
  2. the PR whose head commit / head branch matches the run (PRs from forks, and PRs
     whose branch was deleted, where ``pull_requests`` is empty),
  3. the PR whose title equals the run's ``display_title``. ``issue_comment`` runs
     (e.g. an "@claude" mention) carry no PR number at all, but their title is the title
     of the issue or PR that was commented on.

  Steps 2 and 3 use an index of the repository's PRs (number, title, head branch/commit,
  open/close dates) fetched with GraphQL by ``fetch_pr_index``.
"""
from __future__ import annotations

import json
import math
import time
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable, Dict, Hashable, Iterable, List, Optional, Tuple
from urllib.parse import quote

from github_search import (_PERMANENT_GRAPHQL_ERRORS, MIN_SECONDS_BETWEEN_CALLS,
                           CreatedPartition, GitHubSearch, GitHubSearchError, _iso, _utc)

RUNS_PER_PAGE = 100          # largest page size of the workflow-runs endpoint
FILTERED_RESULTS_CAP = 1000  # with a status/created/... filter the endpoint returns <= 1,000 runs
RUN_COUNT_CAP = 40000        # total_count never exceeds 40,000, however many runs there are
ACTIONS_EPOCH = datetime(2019, 1, 1, tzinfo=timezone.utc)  # before GitHub Actions existed publicly

# Conclusions of runs whose jobs were started. Not kept: "skipped" (every job's `if:` was
# false, e.g. a comment without "@claude"), "action_required" (waiting for a maintainer to
# approve a first-time contributor), "startup_failure", "stale", and unfinished runs.
KEEP_CONCLUSIONS = ("success", "failure", "cancelled", "timed_out", "neutral")

# Events whose run belongs to a pull request (its head branch/commit is the PR's).
PR_EVENTS = frozenset({"pull_request", "pull_request_target", "pull_request_review",
                       "pull_request_review_comment", "workflow_run"})
# Events that can come from a PR but carry no PR number (comments on issues *or* PRs).
COMMENT_EVENTS = frozenset({"issue_comment"})

# Tolerances when matching a run to a PR by head branch or title.
SLACK_BEFORE_OPEN = timedelta(minutes=10)  # clock differences around PR creation
SLACK_AFTER_CLOSE = timedelta(hours=1)     # "closed" events and late reviews run after closing


# --------------------------------------------------------------------------------------
# Small utilities
# --------------------------------------------------------------------------------------
def stamp(dt: datetime) -> str:
    """GitHub's own timestamp format (``2026-01-31T12:00:00Z``), so strings compare in order."""
    return _utc(dt).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_time(s: Optional[str]) -> Optional[datetime]:
    return datetime.fromisoformat(s.replace("Z", "+00:00")) if s else None


def _save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj), encoding="utf-8")
    tmp.replace(path)


def _is_permanent(exc: GitHubSearchError) -> bool:
    """4xx answers (404 workflow/repo gone, 403 blocked, 410, 451...) will not change on a retry.
    401 (bad token) is not cached: it must stop the notebook instead."""
    return 400 <= exc.status < 500 and exc.status != 401


def run_tasks(items: List[Hashable], fn: Callable, describe: Callable = str, client=None,
              progress_every: int = 250, log: Callable[[str], None] = print):
    """Call ``fn(item)`` for every item. Transient API errors (the request kept failing after
    all retries) are logged and skipped; such items are retried the next time the cell runs.

    Returns ``(results, failed)`` with ``results[item] = fn(item)``.
    """
    results, failed = {}, []
    start = time.monotonic()
    for i, item in enumerate(items, 1):
        try:
            results[item] = fn(item)
        except GitHubSearchError as exc:
            if exc.status == 401:
                raise
            failed.append(item)
            log(f"    ! {describe(item)}: {exc}; skipped (retried on the next run)")
        if i % progress_every == 0 or i == len(items):
            calls = f", API calls so far: {client.api_calls:,}" if client is not None else ""
            log(f"    {i:,}/{len(items):,} done{calls}, {(time.monotonic() - start) / 60:.0f} min")
    return results, failed


def hours_for_calls(calls: float, kind: str = "core") -> float:
    """Wall-clock hours for ``calls`` requests at the client's pacing for ``kind``."""
    return calls * MIN_SECONDS_BETWEEN_CALLS[kind] / 3600


# --------------------------------------------------------------------------------------
# Workflow runs
# --------------------------------------------------------------------------------------
def trim_run(run: dict, repo: str) -> dict:
    """Keep the fields used later. ``run_prs`` keeps only PRs whose base is ``repo`` (the
    API also lists PRs of other repositories that share the head branch, e.g. forks)."""
    prefix = f"/repos/{repo.lower()}/pulls/"
    run_prs = sorted({p["number"] for p in run.get("pull_requests") or []
                      if prefix in (p.get("url") or "").lower()})
    return {
        "run_id": run.get("id"),
        "run_number": run.get("run_number"),
        "run_attempt": run.get("run_attempt"),
        "event": run.get("event"),
        "conclusion": run.get("conclusion"),
        "created_at": run.get("created_at"),
        "actor": (run.get("actor") or {}).get("login"),
        "head_repo": (run.get("head_repository") or {}).get("full_name"),
        "head_branch": run.get("head_branch"),
        "head_sha": run.get("head_sha"),
        "display_title": run.get("display_title"),
        "run_prs": run_prs,
    }


def _keep_runs(raw: Iterable[dict], repo: str, snapshot: datetime, keep) -> List[dict]:
    cutoff, keep = stamp(snapshot), set(keep)
    out, seen = [], set()
    for run in raw:
        if run.get("conclusion") in keep and (run.get("created_at") or "") <= cutoff \
                and run.get("id") not in seen:
            seen.add(run.get("id"))
            out.append(trim_run(run, repo))
    return out


def _runs_url(repo: str, workflow_file: str) -> str:
    # the API accepts the workflow's file name in place of its numeric id
    return f"/repos/{repo}/actions/workflows/{quote(workflow_file, safe='')}/runs"


def runs_cache_path(cache_dir, repo: str, workflow_file: str) -> Path:
    owner, name = repo.split("/", 1)
    return Path(cache_dir) / owner / name / f"{workflow_file}.json"


def probe_workflow(client: GitHubSearch, repo: str, workflow_file: str, cache_dir,
                   snapshot: datetime, keep=KEEP_CONCLUSIONS) -> dict:
    """Read the newest page (100 runs) of a workflow, which gives the total number of runs.
    A workflow with at most 100 runs is complete after this one call.

    Returns the cached record ``{repo, workflow_file, snapshot, status, error, total_count,
    probe_n, probe_conclusions, complete, mode, capped, runs}``.
    """
    path = runs_cache_path(cache_dir, repo, workflow_file)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    rec = {"repo": repo, "workflow_file": workflow_file, "snapshot": stamp(snapshot), "status": "ok",
           "error": None, "total_count": 0, "probe_n": 0, "probe_conclusions": {},
           "complete": False, "mode": "probe", "capped": [], "runs": []}
    try:
        data = client.rest(_runs_url(repo, workflow_file), {"per_page": RUNS_PER_PAGE, "page": 1})
    except GitHubSearchError as exc:
        if not _is_permanent(exc):
            raise
        rec.update(status=f"http_{exc.status}", error=str(exc)[:300], complete=True, mode="error")
        _save_json(path, rec)
        return rec
    raw = data.get("workflow_runs") or []
    rec["total_count"] = int(data.get("total_count") or 0)
    rec["probe_n"] = len(raw)
    rec["probe_conclusions"] = dict(Counter(r.get("conclusion") or r.get("status") or "none"
                                            for r in raw))
    rec["runs"] = _keep_runs(raw, repo, snapshot, keep)
    if len(raw) >= rec["total_count"]:
        rec.update(complete=True, mode="all")
    _save_json(path, rec)
    return rec


def plan_completion(rec: dict, keep=KEEP_CONCLUSIONS) -> Tuple[str, int]:
    """How to finish an incomplete workflow, and roughly how many API calls it takes.

    * ``"all"``: page through every run (100 per call), skipped ones included.
    * ``"filtered"``: one listing per kept conclusion, so skipped runs are never downloaded.
      Workflows triggered by every comment in the repository (the usual ``@claude`` setup)
      are mostly skipped runs, so this is usually far cheaper for them. Filtered listings
      stop at 1,000 runs, so they are split into ``created`` date windows when larger.

    The share of kept runs is estimated from the newest 100 runs.
    """
    if rec["complete"]:
        return rec["mode"], 0
    total = rec["total_count"]
    kept_share = len(rec["runs"]) / max(rec["probe_n"], 1)
    calls_all = math.ceil(total / RUNS_PER_PAGE)
    est_kept = total * kept_share
    calls_filtered = (len(keep) + math.ceil(est_kept / RUNS_PER_PAGE)
                      + 6 * int(est_kept // FILTERED_RESULTS_CAP))  # date-window probes
    if total >= RUN_COUNT_CAP:  # the real number of runs is unknown: only date windows are safe
        return "filtered", calls_filtered
    return ("filtered", calls_filtered) if calls_filtered < calls_all else ("all", calls_all)


def complete_workflow(client: GitHubSearch, rec: dict, cache_dir, snapshot: datetime,
                      keep=KEEP_CONCLUSIONS, log: Callable[[str], None] = print) -> dict:
    """Fetch all remaining runs of a probed workflow (see ``plan_completion``) and cache them."""
    if rec["complete"]:
        return rec
    repo, workflow_file = rec["repo"], rec["workflow_file"]
    url = _runs_url(repo, workflow_file)
    mode, _ = plan_completion(rec, keep)
    capped: List[dict] = []
    raw: List[dict] = []

    if mode == "all":
        raw, total = _page_all(client, url)
        if len(raw) < total - max(5, total // 100):
            log(f"    {repo} {workflow_file}: the unfiltered listing stopped at "
                f"{len(raw):,} of {total:,} runs; reading it again by conclusion and date")
            mode = "filtered"
        else:
            rec["total_count"] = total
    if mode == "filtered":
        raw = []
        for conclusion in keep:
            got, cap = _collect_windows(client, url, {"status": conclusion}, ACTIONS_EPOCH, snapshot)
            raw += got
            capped += cap

    rec.update(runs=_keep_runs(raw, repo, snapshot, keep), complete=True, mode=mode, capped=capped)
    _save_json(runs_cache_path(cache_dir, repo, workflow_file), rec)
    return rec


def _page_all(client: GitHubSearch, url: str) -> Tuple[List[dict], int]:
    """Every run of the workflow, newest first, 100 per call (no filters: no 1,000 cap)."""
    raw, total, page = [], 0, 1
    while True:
        data = client.rest(url, {"per_page": RUNS_PER_PAGE, "page": page})
        batch = data.get("workflow_runs") or []
        if page == 1:
            total = int(data.get("total_count") or 0)
        raw.extend(batch)
        if len(batch) < RUNS_PER_PAGE or page > math.ceil(total / RUNS_PER_PAGE) + 5:
            break
        page += 1
    # runs created while paging push older ones to the next page: drop the duplicates
    return list({r["id"]: r for r in raw}.values()), total


def _collect_windows(client: GitHubSearch, url: str, params: dict, start: datetime,
                     end: datetime) -> Tuple[List[dict], List[dict]]:
    """All runs matching ``params``, splitting ``created`` into date windows of <= 1,000 runs."""
    out, capped = [], []
    stack = [(_utc(start), _utc(end))]
    while stack:
        lo, hi = stack.pop()
        query = dict(params, created=f"{_iso(lo)}..{_iso(hi)}", per_page=RUNS_PER_PAGE)
        first = client.rest(url, dict(query, page=1))
        total = int(first.get("total_count") or 0)
        if total > FILTERED_RESULTS_CAP:
            halves = CreatedPartition.split(lo, hi)
            if halves:
                stack.extend(reversed(halves))
                continue
        items = list(first.get("workflow_runs") or [])
        last_page = math.ceil(min(total, FILTERED_RESULTS_CAP) / RUNS_PER_PAGE)
        for page in range(2, last_page + 1):
            batch = client.rest(url, dict(query, page=page)).get("workflow_runs") or []
            if not batch:
                break
            items.extend(batch)
        if total > FILTERED_RESULTS_CAP:  # > 1,000 runs within one second: cannot happen in practice
            capped.append({"params": query, "total_count": total, "retrieved": len(items)})
        out.extend(items)
    return out, capped


def runs_frame_rows(records: Dict[Tuple[str, str], dict]) -> List[dict]:
    """Flatten cached workflow records into one row per kept run."""
    rows = []
    for (repo, workflow_file), rec in records.items():
        for run in rec.get("runs") or []:
            rows.append(dict(run, repo=repo, workflow_file=workflow_file))
    return rows


# columns of the rows returned by ``resolve_runs`` (fixed, so an empty result still has them)
RUN_COLUMNS = ["repo", "workflow_file", "run_id", "run_number", "run_attempt", "event",
               "conclusion", "created_at", "actor", "head_repo", "head_branch", "head_sha",
               "display_title", "run_prs", "pr_number", "match_method"]


def needs_pr_index(run: dict) -> bool:
    """A PR-related run that the API did not link to a PR number."""
    return not run["run_prs"] and (run["event"] in PR_EVENTS or run["event"] in COMMENT_EVENTS)


# --------------------------------------------------------------------------------------
# Pull-request index (GraphQL) and run -> PR matching
# --------------------------------------------------------------------------------------
PR_INDEX_QUERY = """
query($owner: String!, $name: String!, $first: Int!, $after: String) {
  repository(owner: $owner, name: $name) {
    defaultBranchRef { name }
    pullRequests(first: $first, after: $after, orderBy: {field: UPDATED_AT, direction: DESC}) {
      pageInfo { hasNextPage endCursor }
      nodes {
        number title createdAt updatedAt closedAt
        headRefName headRefOid headRepositoryOwner { login }
      }
    }
  }
  rateLimit { cost remaining resetAt }
}
"""


def pr_index_path(cache_dir, repo: str) -> Path:
    owner, name = repo.split("/", 1)
    return Path(cache_dir) / owner / f"{name}.json"


def fetch_pr_index(client: GitHubSearch, repo: str, since: datetime, cache_dir) -> dict:
    """Every PR of ``repo`` updated at or after ``since`` (newest activity first, 100 per
    GraphQL call of about 1 point). A run on a PR always updates the PR, so PRs last updated
    before the repository's oldest unlinked run cannot match any run.

    Cached per repository; a cached index is reused when it reaches back far enough.
    Returns ``{repo, status, since, default_branch, prs}``.
    """
    since_z = stamp(since)
    path = pr_index_path(cache_dir, repo)
    if path.exists():
        cached = json.loads(path.read_text(encoding="utf-8"))
        if cached["status"] != "ok" or cached["since"] <= since_z:
            return cached

    owner, name = repo.split("/", 1)
    prs: Dict[int, dict] = {}
    default_branch, after, first = None, None, 100
    while True:
        try:
            body = client.graphql(PR_INDEX_QUERY, {"owner": owner, "name": name,
                                                   "first": first, "after": after}, max_retries=2)
            node = (body.get("data") or {}).get("repository")
            if node is None:
                kinds = {e.get("type") for e in body.get("errors") or []} & _PERMANENT_GRAPHQL_ERRORS
                if kinds:  # repository deleted, renamed away or blocked
                    rec = {"repo": repo, "status": sorted(kinds)[0].lower(), "since": since_z,
                           "default_branch": None, "prs": []}
                    _save_json(path, rec)
                    return rec
                raise GitHubSearchError(200, json.dumps(body.get("errors"))[:300], "graphql")
        except GitHubSearchError as exc:
            if exc.status != 401 and first > 10:  # big pages of big repos can time out (502)
                first //= 2
                continue
            raise
        default_branch = (node.get("defaultBranchRef") or {}).get("name")
        conn = node["pullRequests"]
        nodes = [n for n in conn["nodes"] if n]
        for n in nodes:
            prs[n["number"]] = {
                "number": n["number"], "title": n["title"],
                "created_at": n["createdAt"], "updated_at": n["updatedAt"], "closed_at": n["closedAt"],
                "head_ref": n["headRefName"], "head_sha": n["headRefOid"],
                "head_owner": (n.get("headRepositoryOwner") or {}).get("login"),
            }
        if not conn["pageInfo"]["hasNextPage"] or (nodes and nodes[-1]["updatedAt"] < since_z):
            break
        after = conn["pageInfo"]["endCursor"]

    rec = {"repo": repo, "status": "ok", "since": since_z, "default_branch": default_branch,
           "prs": sorted(prs.values(), key=lambda p: p["number"])}
    _save_json(path, rec)
    return rec


def _norm_title(title: Optional[str]) -> str:
    return " ".join((title or "").split())


class PrMatcher:
    """Links runs that have no ``pull_requests`` entry to a PR of one repository."""

    def __init__(self, repo: str, index: dict):
        self.repo = repo.lower()
        self.default_branch = index.get("default_branch")
        self.by_head: Dict[Tuple[str, str], List[dict]] = defaultdict(list)
        self.by_title: Dict[str, List[dict]] = defaultdict(list)
        for pr in index.get("prs") or []:
            p = dict(pr, created=parse_time(pr["created_at"]), closed=parse_time(pr["closed_at"]))
            if p["head_owner"] and p["head_ref"]:
                self.by_head[(p["head_owner"].lower(), p["head_ref"])].append(p)
            self.by_title[_norm_title(p["title"])].append(p)

    @staticmethod
    def _open_at(pr: dict, t: datetime) -> bool:
        return (pr["created"] - SLACK_BEFORE_OPEN <= t
                and (pr["closed"] is None or t <= pr["closed"] + SLACK_AFTER_CLOSE))

    @staticmethod
    def _pick(candidates: List[dict], method: str) -> Tuple[List[int], str]:
        best = max(candidates, key=lambda p: p["created"])  # the most recent PR before the run
        return [best["number"]], method + ("_ambiguous" if len(candidates) > 1 else "")

    def match(self, run: dict) -> Tuple[List[int], str]:
        t = parse_time(run["created_at"])
        head_repo, head_branch = run.get("head_repo"), run.get("head_branch")

        # 1) head branch / commit (PR events only). A run whose head is the repository's own
        #    default branch (e.g. pull_request_target, workflow_run) says nothing about the PR.
        if run["event"] in PR_EVENTS and head_repo and head_branch and not (
                head_repo.lower() == self.repo and head_branch == self.default_branch):
            candidates = self.by_head.get((head_repo.split("/")[0].lower(), head_branch), [])
            exact = [p for p in candidates if p["head_sha"] == run.get("head_sha")]
            if exact:
                return self._pick(exact, "head_sha")
            live = [p for p in candidates if self._open_at(p, t)]
            if live:
                return self._pick(live, "head_branch")

        # 2) title: the run's display_title is the title of the PR (or issue) it ran for
        candidates = [p for p in self.by_title.get(_norm_title(run.get("display_title")), [])
                      if p["created"] - SLACK_BEFORE_OPEN <= t]
        live = [p for p in candidates if self._open_at(p, t)]
        if live:
            return self._pick(live, "title")
        if candidates and run["event"] in COMMENT_EVENTS:  # a comment on an already-closed PR
            return self._pick(candidates, "title_closed_pr")
        return [], "unresolved"


def resolve_run(run: dict, matcher: Optional[PrMatcher]) -> Tuple[List[int], str]:
    """``(pr_numbers, match_method)`` for one trimmed run."""
    if run["run_prs"]:
        return list(run["run_prs"]), "run_pull_requests"
    if run["event"] not in PR_EVENTS and run["event"] not in COMMENT_EVENTS:
        return [], "not_pr_event"  # push, schedule, workflow_dispatch, issues, ...
    if matcher is None:
        return [], "unresolved"
    return matcher.match(run)


def resolve_runs(rows: List[dict], indexes: Dict[str, dict]) -> List[dict]:
    """Add ``pr_number`` and ``match_method`` to every run row (one output row per PR;
    ``pr_number`` is None for runs that could not be linked)."""
    by_repo: Dict[str, List[dict]] = defaultdict(list)
    for row in rows:
        by_repo[row["repo"]].append(row)
    out = []
    for repo, repo_rows in by_repo.items():
        index = indexes.get(repo)
        matcher = PrMatcher(repo, index) if index and index.get("status") == "ok" else None
        for row in repo_rows:
            numbers, method = resolve_run(row, matcher)
            for number in numbers or [None]:
                out.append(dict(row, pr_number=number, match_method=method))
    return out
