"""Review comments on the PRs sampled by notebook 06, turned into the RQ2 judge's input (notebook 07).

For each Action, notebook 07 goes through the Action's PRs in notebook 06's random order (`cap_order`, pilot PRs
first) and stops once the Action has `target` usable comments. For each PR it calls the GitHub REST API:

  GET /repos/{repo}/pulls/{n}                     merged? when? merge commit, base commit
  GET /repos/{repo}/pulls/{n}/comments            the inline review comments (merged PRs only)
  GET /repos/{repo}/contents/{path}?ref={sha}     the reviewed and the merged version of each commented file
  GET /repos/{repo}/compare/{a}...{b}             only when a file is missing at the merge commit: was it renamed?
  GET /repos/{repo}/commits/{sha}                 the file-level Action (anc95) only: what it reviewed

It keeps the comments that pass Sun et al.'s filters (RQ2, Phase I):
  * inline comments (comments on the PR as a whole are left out, as in the paper);
  * in a merged PR, posted before the merge;
  * English, according to fastText's language identification model (lid.176), as in the paper;
  * first in their thread;
  * written by the Action (`classify_author`). For the human baseline, written by an account whose login doesn't
    contain "bot", as in the paper.
Each kept comment becomes one row of the judge's input. The row is built with the package's own functions from
llm_analysis/organize_input_review.py:
  * the reviewed change (`shape_change_for_patch_review`; for the file-level Action, the file's whole change);
  * the comment, with GitHub suggestion blocks written out (`shape_review_comment`);
  * the file's change from the reviewed to the merged version (`compare_diff`), with renames followed to the new path.

Every API answer is cached under the cache folder, so running again resumes without repeating calls.
"""
from __future__ import annotations

import base64
import gzip
import hashlib
import importlib
import json
import math
import subprocess
import sys
import time
import types
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from urllib.parse import quote

import pandas as pd

from github_search import GitHubSearch, GitHubSearchError

# --------------------------------------------------------------------------------------------------------------------
# Settings that define what counts as an Action's comment

# Accounts each Action posts with by default. Every Action can post with the workflow's GITHUB_TOKEN, which appears
# as github-actions[bot] (the account Sun et al. collected). Claude's Action normally posts as its GitHub App, claude[bot].
ACTION_BOTS = {
    "anthropics/claude-code-action": {"claude[bot]", "github-actions[bot]"},
    "openai/codex-action": {"github-actions[bot]"},
    "google-github-actions/run-gemini-cli": {"github-actions[bot]"},
    "anc95/ChatGPT-CodeReview": {"github-actions[bot]"},
    "The-PR-Agent/pr-agent": {"github-actions[bot]"},
}
# Workflows can also post through their own GitHub App ("<app>[bot]"). Such a bot counts as the Action only when it
# commented while the Action was running on the PR: from RUN_SLACK_BEFORE before its first run to RUN_WINDOW after its
# last run (notebook 04's first_run_at / last_run_at). 6 hours is the longest a GitHub-hosted job can run.
RUN_SLACK_BEFORE = timedelta(minutes=5)
RUN_WINDOW = timedelta(hours=6)
# Bots of other tools, never counted as one of the five Actions even inside that window (lower case): independent
# AI review apps (Codex's and Gemini's own apps among them), dependency and security bots.
OTHER_BOTS = frozenset(b.lower() for b in {
    "coderabbitai[bot]", "copilot-pull-request-reviewer[bot]", "Copilot", "gemini-code-assist[bot]",
    "chatgpt-codex-connector[bot]", "cursor[bot]", "sourcery-ai[bot]", "greptile-apps[bot]", "qodo-merge-pro[bot]",
    "qodo-code-review[bot]", "codiumai-pr-agent-pro[bot]", "ellipsis-dev[bot]", "korbit-ai[bot]",
    "devin-ai-integration[bot]", "amazon-q-developer[bot]", "cubic-dev-ai[bot]", "graphite-app[bot]",
    "github-advanced-security[bot]", "dependabot[bot]", "renovate[bot]", "codecov[bot]", "sonarqubecloud[bot]",
    "deepsource-io[bot]", "codacy-production[bot]", "socket-security[bot]", "vercel[bot]", "netlify[bot]",
    # Found among notebook 07's "own GitHub App" comments after its run (2026-12-14): other review and code-quality
    # products. Notebook 07c lists their comments in data/rq2_exclusions.csv; later steps drop them.
    "codeant-ai[bot]", "macroscopeapp[bot]", "kilo-code-bot[bot]", "github-code-quality[bot]",
    "aikido-pr-checks[bot]", "gitar-bot[bot]", "sentry[bot]", "gitstream-cm[bot]",
})
# Sun et al.'s ID-1: one comment per file, attached to the last line of the file's change. Its reviewed change is the
# file's whole change, not the lines around the comment.
FILE_LEVEL_ACTIONS = frozenset({"anc95/ChatGPT-CodeReview"})

HUMAN = "Human"
FASTTEXT_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"
FASTTEXT_PACKAGE = "fasttext-wheel"   # prebuilt fastText for macOS, Linux and Windows

# The judge's input, as in the package's llm_analysis/input files. The package reads Comment_URL as the comment id.
JUDGE_COLUMNS = ["Comment_URL", "Review_Start_Line", "Review_End_Line", "Original_Commit_id", "Merge_Commit_id",
                 "Diff_path", "New_path", "Body", "Diff_hunk", "Change_Until_Merged", "Source"]
META_COLUMNS = ["action", "repo", "pr_number", "cap_order", "pilot", "comment_id", "html_url", "login", "author",
                "attribution", "created_at", "merged_at", "review_level", "language", "language_prob",
                "change_category"]
CANDIDATE_COLUMNS = ["action", "repo", "pr_number", "cap_order", "pilot", "comment_id", "Source", "login",
                     "user_type", "author", "attribution", "created_at", "merged_at", "before_merge", "first_in_thread",
                     "language", "language_prob", "english", "passes_filters", "review_level", "context",
                     "change_category", "usable"]
CHANGE_CATEGORIES = ["Modified", "Renamed-Modified", "Renamed-Only", "Deleted", "Unchanged"]   # the paper's Table V
CORE_SECONDS_PER_CALL = 0.75   # github_search's pacing for the REST API


# --------------------------------------------------------------------------------------------------------------------
# Small utilities

def parse_time(s) -> Optional[datetime]:
    if s is None or (isinstance(s, float) and math.isnan(s)) or s == "":
        return None
    return datetime.fromisoformat(str(s).replace("Z", "+00:00")).astimezone(timezone.utc)


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _permanent(exc: GitHubSearchError) -> bool:
    """4xx answers (404 gone, 403 blocked or too large, 410, 422, 451) won't change on a retry. 401 (bad token) must
    stop the notebook, and so must failures after all retries (status -1)."""
    return 400 <= exc.status < 500 and exc.status != 401


class Cache:
    """One gzipped JSON file per API answer, under root/<owner>/<repo>/."""

    def __init__(self, root):
        self.root = Path(root)

    def path(self, repo: str, *parts: str) -> Path:
        owner, name = repo.lower().split("/", 1)
        return self.root.joinpath(owner, name, *parts)

    @staticmethod
    def get(path: Path) -> Optional[dict]:
        if not path.exists():
            return None
        return json.loads(gzip.decompress(path.read_bytes()).decode("utf-8"))

    @staticmethod
    def put(path: Path, obj) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_bytes(gzip.compress(json.dumps(obj).encode("utf-8"), mtime=0))
        tmp.replace(path)


# --------------------------------------------------------------------------------------------------------------------
# The paper's tools: fastText language identification and the package's input functions

def ensure_fasttext(log=print):
    """fastText in this kernel (installed with pip if missing)."""
    try:
        import fasttext
    except ImportError:
        log(f"installing {FASTTEXT_PACKAGE} in this kernel")
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", FASTTEXT_PACKAGE], check=True)
        import fasttext
    return fasttext


class LanguageId:
    """fastText's lid.176 model: the language of a text and its probability."""

    def __init__(self, model_path, log=print):
        fasttext = ensure_fasttext(log)
        fasttext.FastText.eprint = lambda *a, **k: None   # silences a warning printed by load_model
        self.model = fasttext.load_model(str(model_path))
        self.path = Path(model_path)

    def __call__(self, text) -> Tuple[str, float]:
        line = " ".join(str(text or "").split())   # fastText reads one line
        if not line:
            return "", 0.0
        # The low-level call that model.predict wraps; predict itself fails on NumPy 2 (np.array(copy=False)).
        pairs = self.model.f.predict(line + "\n", 1, 0.0, "replace")
        if not pairs:
            return "", 0.0
        prob, label = pairs[0]
        return label.replace("__label__", ""), round(min(float(prob), 1.0), 4)


def fetch_fasttext_model(folder, url: str = FASTTEXT_URL, log=print) -> Path:
    folder = Path(folder)
    path = folder / url.rsplit("/", 1)[-1]
    if path.exists():
        return path
    folder.mkdir(parents=True, exist_ok=True)
    log(f"downloading {url}")
    part = path.with_suffix(".part")
    request = urllib.request.Request(url, headers={"User-Agent": "research-replication-client"})
    with urllib.request.urlopen(request, timeout=600) as response, open(part, "wb") as out:
        while True:
            block = response.read(1 << 20)
            if not block:
                break
            out.write(block)
    part.replace(path)
    return path


def load_package_functions(package_root):
    """The package's llm_analysis/organize_input_review.py. It imports the authors' crawler, which is not in the
    package; a stand-in takes its place, and only the module's text functions are used."""
    root = Path(package_root).resolve()
    if "crawlers" not in sys.modules:
        crawlers = types.ModuleType("crawlers")
        infra = types.ModuleType("crawlers.crawler_infrastructure")
        infra.extract_owner_repo = lambda url: "/".join(str(url).split("/")[3:5])
        crawlers.crawler_infrastructure = infra
        sys.modules["crawlers"], sys.modules["crawlers.crawler_infrastructure"] = crawlers, infra
    paths = [str(root), str(root / "llm_analysis")]
    for p in reversed(paths):
        sys.path.insert(0, p)
    try:
        module = importlib.import_module("organize_input_review")
    finally:
        for p in paths:
            sys.path.remove(p)
    if not str(Path(module.__file__).resolve()).startswith(str(root)):
        raise ImportError(f"organize_input_review came from {module.__file__}, not {root}; restart the kernel")
    return module


# --------------------------------------------------------------------------------------------------------------------
# GitHub API, cached

def trim_pr(pr: dict) -> dict:
    return {"number": pr.get("number"), "state": pr.get("state"), "merged_at": pr.get("merged_at"),
            "merge_commit_sha": pr.get("merge_commit_sha"), "base_sha": (pr.get("base") or {}).get("sha"),
            "base_ref": (pr.get("base") or {}).get("ref"), "head_sha": (pr.get("head") or {}).get("sha"),
            "author": (pr.get("user") or {}).get("login"), "created_at": pr.get("created_at"),
            "closed_at": pr.get("closed_at")}


COMMENT_FIELDS = ["id", "url", "html_url", "created_at", "in_reply_to_id", "path", "diff_hunk", "original_commit_id",
                  "commit_id", "original_line", "original_start_line", "line", "start_line", "side", "start_side",
                  "subject_type", "body", "author_association", "pull_request_review_id"]


def trim_comment(c: dict) -> dict:
    user = c.get("user") or {}
    return dict({k: c.get(k) for k in COMMENT_FIELDS}, login=user.get("login"), user_type=user.get("type"))


class GitHubData:
    """The API calls this notebook needs, each answer cached on disk."""

    def __init__(self, client: GitHubSearch, cache_dir):
        self.client = client
        self.cache = Cache(cache_dir)

    def pr(self, repo: str, number: int) -> dict:
        """{"status": "ok" | "unavailable", "pr": {...}, "comments": [...]}; comments only for merged PRs."""
        path = self.cache.path(repo, "prs", f"{int(number)}.json.gz")
        rec = self.cache.get(path)
        if rec is not None:
            return rec
        try:
            pr = trim_pr(self.client.rest(f"/repos/{repo}/pulls/{int(number)}"))
        except GitHubSearchError as e:
            if not _permanent(e):
                raise
            rec = {"status": "unavailable", "error": f"HTTP {e.status}", "pr": None, "comments": []}
            self.cache.put(path, rec)
            return rec
        comments = []
        if pr["merged_at"]:
            page = 1
            while True:
                batch = self.client.rest(f"/repos/{repo}/pulls/{int(number)}/comments",
                                         {"per_page": 100, "page": page})
                comments += [trim_comment(c) for c in batch]
                if len(batch) < 100:
                    break
                page += 1
        rec = {"status": "ok", "pr": pr, "comments": comments}
        self.cache.put(path, rec)
        return rec

    def file(self, repo: str, sha: str, path: str) -> dict:
        """A file's text at a commit: {"status": "ok", "text": ...}, {"status": "missing"} (no such file at that
        commit) or {"status": "unavailable", "error": ...} (not a file, too large, ...)."""
        key = self.cache.path(repo, "files", sha, hashlib.sha1(path.encode("utf-8")).hexdigest() + ".json.gz")
        rec = self.cache.get(key)
        if rec is not None:
            return rec
        try:
            data = self.client.rest(f"/repos/{repo}/contents/{quote(path, safe='/')}", {"ref": sha})
            if isinstance(data, list) or data.get("type") != "file":
                rec = {"status": "unavailable", "error": "not a file"}
            else:
                if data.get("encoding") == "base64":
                    raw = base64.b64decode(data.get("content") or "")
                elif data.get("size") and data.get("sha"):   # 1-100 MB: the contents API leaves `content` empty
                    raw = base64.b64decode(self.client.rest(f"/repos/{repo}/git/blobs/{data['sha']}").get("content") or "")
                else:
                    raw = b""
                rec = {"status": "ok", "text": raw.decode("utf-8", errors="replace")}
        except GitHubSearchError as e:
            if not _permanent(e):
                raise
            rec = {"status": "missing"} if e.status == 404 else {"status": "unavailable", "error": f"HTTP {e.status}"}
        self.cache.put(key, rec)
        return rec

    def compare(self, repo: str, base: str, head: str) -> Optional[List[dict]]:
        """Files changed from base to head (GitHub lists at most 300), with their patches; None if GitHub can't
        compare the two commits."""
        key = self.cache.path(repo, "compare", f"{base}...{head}.json.gz")
        rec = self.cache.get(key)
        if rec is None:
            try:
                data = self.client.rest(f"/repos/{repo}/compare/{base}...{head}", {"per_page": 1})
                rec = {"files": [_trim_file(f) for f in data.get("files") or []]}
            except GitHubSearchError as e:
                if not _permanent(e):
                    raise
                rec = {"files": None, "error": f"HTTP {e.status}"}
            self.cache.put(key, rec)
        return rec["files"]

    def commit_files(self, repo: str, sha: str) -> Optional[List[dict]]:
        """The files a commit changed (GitHub lists at most 300), with their patches."""
        key = self.cache.path(repo, "commits", f"{sha}.json.gz")
        rec = self.cache.get(key)
        if rec is None:
            try:
                data = self.client.rest(f"/repos/{repo}/commits/{sha}")
                rec = {"files": [_trim_file(f) for f in data.get("files") or []]}
            except GitHubSearchError as e:
                if not _permanent(e):
                    raise
                rec = {"files": None, "error": f"HTTP {e.status}"}
            self.cache.put(key, rec)
        return rec["files"]


def _trim_file(f: dict) -> dict:
    return {"filename": f.get("filename"), "status": f.get("status"), "previous_filename": f.get("previous_filename"),
            "patch": f.get("patch")}


# --------------------------------------------------------------------------------------------------------------------
# Filters

def classify_author(login: Optional[str], user_type: Optional[str], created_at: Optional[datetime], action: str,
                    window: Optional[Tuple[datetime, datetime]]) -> Tuple[str, str]:
    """("action" | "human" | "other", why). Humans as in Sun et al.: accounts whose login doesn't contain "bot"."""
    login = login or ""
    low = login.lower()
    if not (user_type == "Bot" or low.endswith("[bot]")):
        if "bot" in low:
            return "other", "login contains 'bot'"
        return "human", "person"
    if login in ACTION_BOTS.get(action, ()):
        return "action", "the Action's default account"
    if low in OTHER_BOTS:
        return "other", "another tool's bot"
    if window is not None and created_at is not None and window[0] <= created_at <= window[1]:
        return "action", "own GitHub App, during the Action's runs"
    return "other", "bot outside the Action's runs"


def run_window(first_run_at, last_run_at) -> Optional[Tuple[datetime, datetime]]:
    first, last = parse_time(first_run_at), parse_time(last_run_at)
    if first is None or last is None:
        return None
    return first - RUN_SLACK_BEFORE, last + RUN_WINDOW


def _hunk_lines(text: str) -> List[str]:
    return [line for line in str(text).splitlines() if not line.startswith("@@")]


def contains_hunk(patch: Optional[str], diff_hunk: str) -> bool:
    """True if the comment's diff_hunk (hunk headers aside) appears, line for line, in the patch."""
    if not patch:
        return False
    needle = _hunk_lines(diff_hunk)
    if not needle:
        return False
    return ("\n" + "\n".join(needle) + "\n") in ("\n" + "\n".join(_hunk_lines(patch)) + "\n")


def _patch_of(files: Optional[List[dict]], path: str) -> Optional[str]:
    for f in files or []:
        if f.get("filename") == path:
            return f.get("patch")
    return None


def change_category(new_path: str, change: str, deleted_marker: str) -> str:
    if change == deleted_marker:
        return "Deleted"
    if new_path:
        return "Renamed-Modified" if change else "Renamed-Only"
    return "Modified" if change else "Unchanged"


# --------------------------------------------------------------------------------------------------------------------
# One PR

class Collector:
    """Turns sampled PRs into candidate comments (with every filter's result) and judge input rows."""

    def __init__(self, gh: GitHubData, language: LanguageId, package_functions, human_baseline: bool = True):
        self.gh = gh
        self.lang = language
        self.pkg = package_functions
        self.human_baseline = human_baseline

    def check_pr(self, row) -> Tuple[dict, List[dict]]:
        """One PR from the sample (a row with action, repo, pr_number, cap_order, pilot, first_run_at, last_run_at).
        Returns (a line for the PR log, its candidate comments)."""
        action, repo, number = row["action"], row["repo"], int(row["pr_number"])
        calls_before = self.gh.client.api_calls
        rec = self.gh.pr(repo, number)
        base = {"action": action, "repo": repo, "pr_number": number, "cap_order": int(row["cap_order"]),
                "pilot": bool(row["pilot"])}
        log_line = dict(base, status=rec["status"], merged_at=None, inline_comments=0, action_comments=0,
                        usable_action=0, usable_human=0)
        candidates = []
        if rec["status"] == "ok":
            pr = rec["pr"]
            log_line["merged_at"] = pr["merged_at"]
            if not pr["merged_at"]:
                log_line["status"] = "not merged"
            else:
                log_line["status"] = "merged"
                window = run_window(row.get("first_run_at"), row.get("last_run_at"))
                for c in rec["comments"]:
                    cand = self._candidate(c, pr, action, base, window)
                    if cand is not None:
                        candidates.append(cand)
                log_line["inline_comments"] = len(rec["comments"])
        log_line["action_comments"] = sum(c["author"] == "action" for c in candidates)
        log_line["usable_action"] = sum(c["usable"] and c["author"] == "action" for c in candidates)
        log_line["usable_human"] = sum(c["usable"] and c["author"] == "human" for c in candidates)
        log_line["api_calls"] = self.gh.client.api_calls - calls_before
        return log_line, candidates

    def _candidate(self, c: dict, pr: dict, action: str, base: dict, window) -> Optional[dict]:
        created = parse_time(c.get("created_at"))
        author, why = classify_author(c.get("login"), c.get("user_type"), created, action, window)
        if author == "other" or (author == "human" and not self.human_baseline):
            return None
        merged = parse_time(pr["merged_at"])
        before_merge = created is not None and merged is not None and created < merged
        first = c.get("in_reply_to_id") is None
        language, prob = self.lang(c.get("body"))
        english = language == "en"
        review_level = "file" if (author == "action" and action in FILE_LEVEL_ACTIONS) else "hunk"
        cand = dict(base, comment_id=c.get("id"), Comment_URL=c.get("url"), html_url=c.get("html_url"),
                    Source=action if author == "action" else HUMAN, login=c.get("login"), user_type=c.get("user_type"),
                    author=author, attribution=why, created_at=c.get("created_at"), merged_at=pr["merged_at"],
                    before_merge=before_merge, first_in_thread=first, language=language, language_prob=prob,
                    english=english, passes_filters=before_merge and first and english, review_level=review_level,
                    context="", change_category="", usable=False)
        if cand["passes_filters"]:
            context, row = self._judge_row(c, pr, base["repo"], review_level)
            cand["context"] = context
            if row is not None:
                cand.update(row)
                cand["change_category"] = change_category(row["New_path"], row["Change_Until_Merged"],
                                                          self.pkg.File_Deleted)
                cand["usable"] = True
        return cand

    def _judge_row(self, c: dict, pr: dict, repo: str, review_level: str) -> Tuple[str, Optional[dict]]:
        """(context status, the judge's input row or None), as the package's organize_input_review builds it."""
        pkg, gh = self.pkg, self.gh
        path, original, merge = c.get("path"), c.get("original_commit_id"), pr.get("merge_commit_sha")
        if not c.get("diff_hunk") or not path or not original:
            return "no diff hunk (comment on a whole file)", None
        if not merge:
            return "no merge commit", None
        nan = float("nan")
        row = pd.Series({"Body": c.get("body") or "", "Diff_hunk": c["diff_hunk"],
                         "Original_Start_Line": nan if c.get("original_start_line") is None else c["original_start_line"],
                         "Original_Line": nan if c.get("original_line") is None else c["original_line"]})
        try:
            body = pkg.shape_review_comment(row)
            if review_level == "file":
                # Sun et al. rebuilt what ID-1 reviewed in two ways and kept comments whose diff_hunk matched one:
                # (1) the file's change in the reviewed commit, (2) the PR's change from its base to that commit.
                reviewed = None
                for files in (gh.commit_files(repo, original), gh.compare(repo, pr.get("base_sha"), original)):
                    patch = _patch_of(files, path)
                    if contains_hunk(patch, c["diff_hunk"]):
                        reviewed = patch
                        break
                if reviewed is None:
                    return "reviewed change not found in the commit or the PR", None
            else:
                reviewed = pkg.shape_change_for_patch_review(row)
        except (ValueError, IndexError) as e:   # a hunk header or line range the package's parser can't read
            return f"reviewed change not rebuilt ({type(e).__name__})", None

        reviewed_version = gh.file(repo, original, path)
        if reviewed_version["status"] != "ok":
            return f"reviewed version {reviewed_version['status']}", None
        merged_version = gh.file(repo, merge, path)
        new_path = ""
        if merged_version["status"] == "missing":   # deleted, or renamed: follow a rename to its final path
            for f in gh.compare(repo, original, merge) or []:
                if f.get("status") == "renamed" and f.get("previous_filename") == path:
                    renamed = gh.file(repo, merge, f["filename"])
                    if renamed["status"] == "ok":
                        new_path, merged_version = f["filename"], renamed
                    break
        if merged_version["status"] == "ok":
            change = pkg.compare_diff(pkg.remove_bom(reviewed_version["text"]), pkg.remove_bom(merged_version["text"]))
        elif merged_version["status"] == "missing":
            change = pkg.File_Deleted
        else:
            return f"merged version {merged_version['status']}", None
        return "ok", {
            "Review_Start_Line": "" if c.get("original_start_line") is None else c["original_start_line"],
            "Review_End_Line": "" if c.get("original_line") is None else c["original_line"],
            "Original_Commit_id": original, "Merge_Commit_id": merge, "Diff_path": path, "New_path": new_path,
            "Body": body, "Diff_hunk": reviewed, "Change_Until_Merged": change,
        }


# --------------------------------------------------------------------------------------------------------------------
# Walking the sample

def load_queue(sample_csv, actions: Optional[List[str]] = None) -> pd.DataFrame:
    """The PRs notebook 07 may check: notebook 06's within-cap PRs, in cap_order per Action."""
    cols = ["action_rank", "action", "repo", "pr_number", "within_cap", "cap_order", "pilot", "first_run_at",
            "last_run_at"]
    df = pd.read_csv(sample_csv, usecols=cols, dtype={"repo": str, "action": str})
    df = df[df["within_cap"].astype(str).str.lower() == "true"].drop(columns="within_cap")
    df["pilot"] = df["pilot"].astype(str).str.lower() == "true"
    df["cap_order"] = df["cap_order"].astype(int)
    if actions is not None:
        df = df[df["action"].isin(actions)]
    return df.sort_values(["action_rank", "cap_order"]).reset_index(drop=True)


def walk(collector: Collector, queue: pd.DataFrame, target: Optional[int] = None, max_prs: Optional[int] = None,
         pilot_only: bool = False, log=print, progress_every: int = 50) -> Tuple[List[dict], List[dict]]:
    """Check one Action's PRs in queue order until it has `target` usable comments (the PR that reaches it is
    finished), `max_prs` PRs are checked, or the queue ends. Returns (PR log, candidate comments)."""
    prs, comments = [], []
    usable, start, calls0 = 0, time.monotonic(), collector.gh.client.api_calls
    rows = queue[queue["pilot"]] if pilot_only else queue
    for i, row in enumerate(rows.to_dict(orient="records"), 1):
        line, cands = collector.check_pr(row)
        prs.append(line)
        comments += cands
        usable += line["usable_action"]
        done = (target is not None and usable >= target) or (max_prs is not None and i >= max_prs)
        if i % progress_every == 0 or done or i == len(rows):
            log(f"    {row['action']}: {i:,} PRs checked, {usable:,} usable comments, "
                f"{collector.gh.client.api_calls - calls0:,} API calls, {(time.monotonic() - start) / 60:.1f} min")
        if done:
            break
    return prs, comments


def collect(collector: Collector, queue: pd.DataFrame, target: int, max_prs: Optional[int] = None,
            pilot_only: bool = False, log=print) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """`walk` for every Action in the queue. Returns (PR log, candidate comments) for all of them."""
    prs, comments = [], []
    for action, q in queue.groupby("action", sort=False):
        log(f"{action}: {int(q['pilot'].sum()) if pilot_only else len(q):,} PRs available")
        p, c = walk(collector, q, None if pilot_only else target, max_prs, pilot_only, log)
        prs += p
        comments += c
    prs = pd.DataFrame(prs)
    comments = pd.DataFrame(comments)
    if comments.empty:
        comments = pd.DataFrame(columns=CANDIDATE_COLUMNS + JUDGE_COLUMNS)
    return prs, comments


# --------------------------------------------------------------------------------------------------------------------
# Tables

def pilot_projection(prs: pd.DataFrame, queue: pd.DataFrame, target: int, safety: float = 1.15,
                     max_prs: Optional[int] = None) -> pd.DataFrame:
    """From the pilot: usable comments per PR, the PRs needed to reach the target (with a safety margin, as
    pr_sampling.prs_to_check), and the API calls and hours that would take."""
    rows = []
    available = queue.groupby("action").size()
    for action, d in prs.groupby("action", sort=False):
        checked, usable = len(d), int(d["usable_action"].sum())
        need = math.ceil(target / (usable / checked) * safety) if usable else None
        planned = min(x for x in (need, int(available[action]), max_prs) if x is not None)
        calls_per_pr = d["api_calls"].sum() / checked if checked else float("nan")
        rows.append({"action": action, "pilot PRs": checked, "merged": int((d["status"] == "merged").sum()),
                     "with usable comments": int((d["usable_action"] > 0).sum()), "usable comments": usable,
                     "per PR": round(usable / checked, 2) if checked else float("nan"),
                     "human comments": int(d["usable_human"].sum()), "PRs needed": need,
                     "PRs available": int(available[action]), "PRs to check": planned,
                     "API calls per PR": round(calls_per_pr, 1),
                     "hours (estimate)": round(planned * calls_per_pr * CORE_SECONDS_PER_CALL / 3600, 1)})
    return pd.DataFrame(rows).set_index("action")


def funnel(comments: pd.DataFrame) -> pd.DataFrame:
    """Comments left after each of the paper's filters, in the paper's order, per source."""
    steps = [("inline comments by the source", lambda d: d.index == d.index),
             ("in the merged PR, before the merge", lambda d: d["before_merge"]),
             ("English (fastText)", lambda d: d["before_merge"] & d["english"]),
             ("first in thread", lambda d: d["passes_filters"]),
             ("reviewed and merged versions rebuilt", lambda d: d["usable"])]
    out = {}
    for source, d in comments.groupby("Source", sort=False):
        out[source] = [int(keep(d).sum()) for _, keep in steps]
    return pd.DataFrame(out, index=[label for label, _ in steps])


def change_table(usable: pd.DataFrame) -> pd.DataFrame:
    """The paper's Table V: what happened to the commented file between review and merge."""
    counts = pd.crosstab(usable["Source"], usable["change_category"]).reindex(columns=CHANGE_CATEGORIES, fill_value=0)
    total = counts.sum(axis=1)
    out = pd.DataFrame({"comments": total})
    for c in CHANGE_CATEGORIES:
        out[c] = [f"{n} ({n / t:.1%})" if t else "0" for n, t in zip(counts[c], total)]
    return out


def yields(prs: pd.DataFrame, comments: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for action, d in prs.groupby("action", sort=False):
        u = comments[(comments["action"] == action) & comments["usable"]]
        a = u[u["author"] == "action"]
        rows.append({"action": action, "PRs checked": len(d), "merged": int((d["status"] == "merged").sum()),
                     "unavailable": int((d["status"] == "unavailable").sum()),
                     "PRs with usable comments": int(a["pr_number"].nunique()) if len(a) else 0,
                     "repos": int(a["repo"].str.lower().nunique()) if len(a) else 0,
                     "usable Action comments": len(a), "usable human comments": int((u["author"] == "human").sum()),
                     "API calls": int(d["api_calls"].sum())})
    return pd.DataFrame(rows).set_index("action")


def logins(comments: pd.DataFrame) -> pd.DataFrame:
    """Which accounts the counted Action comments came from, and why they were counted."""
    a = comments[comments["author"] == "action"]
    if a.empty:
        return pd.DataFrame(columns=["action", "login", "attribution", "comments", "usable"])
    return (a.groupby(["action", "login", "attribution"]).agg(comments=("usable", "size"), usable=("usable", "sum"))
            .reset_index().sort_values(["action", "comments"], ascending=[True, False]).reset_index(drop=True))


EXCLUSION_COLUMNS = ["Comment_URL", "comment_id", "Source", "action", "repo", "pr_number", "login", "attribution",
                     "reason"]


def exclusions(usable: pd.DataFrame) -> pd.DataFrame:
    """Comments already in data/rq2_comments.csv.gz that `classify_author` would no longer count as the Action's,
    because their bot has since been added to OTHER_BOTS. Notebook 07c writes them to data/rq2_exclusions.csv, and
    the steps after it (07c's RQ2 tables, 08b) drop them. Running notebook 07 again would leave them out itself."""
    a = usable[usable["author"] == "action"]
    low = a["login"].fillna("").str.lower()
    own = [str(login) in ACTION_BOTS.get(action, ()) for login, action in zip(a["login"], a["action"])]
    hit = a[low.isin(OTHER_BOTS).to_numpy() & ~pd.Series(own, index=a.index).to_numpy()].copy()
    hit["reason"] = "another tool's bot (added to OTHER_BOTS after notebook 07 ran)"
    return hit.reindex(columns=EXCLUSION_COLUMNS).sort_values(["action", "login", "Comment_URL"]).reset_index(drop=True)


def context_problems(comments: pd.DataFrame) -> pd.DataFrame:
    """Comments that passed the filters but whose reviewed or merged version could not be rebuilt."""
    d = comments[comments["passes_filters"] & ~comments["usable"]]
    if d.empty:
        return pd.DataFrame(columns=["Source", "context", "comments"])
    return d.groupby(["Source", "context"]).size().rename("comments").reset_index()


def usable_rows(comments: pd.DataFrame) -> pd.DataFrame:
    """The judge's input (JUDGE_COLUMNS), with the comment's sample information after it."""
    u = comments[comments["usable"]].copy()
    u["pr_number"] = u["pr_number"].astype(int)
    return u[JUDGE_COLUMNS + META_COLUMNS].reset_index(drop=True)


def save_csv(df: pd.DataFrame, path) -> None:
    """CSV; gzipped without a timestamp if the name ends in .gz, so the same data gives the same bytes."""
    path = Path(path)
    compression = {"method": "gzip", "mtime": 0} if path.suffix == ".gz" else None
    df.to_csv(path, index=False, compression=compression)


def record(settings: dict, inputs: Dict[str, Path], prs: pd.DataFrame, comments: pd.DataFrame,
           api_calls: int) -> dict:
    usable = comments[comments["usable"]]
    return {
        "settings": settings,
        "inputs": {name: {"path": str(path), "sha256": sha256_file(path)} for name, path in inputs.items()},
        "prs_checked": prs.groupby("action").size().to_dict(),
        "usable_comments": usable.groupby("Source").size().to_dict(),
        "api_calls_this_session": api_calls,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
