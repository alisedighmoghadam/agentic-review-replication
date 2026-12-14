"""Features of the RQ2 comments for RQ3 (notebook 08): which factors go with a comment being addressed?

Sun et al. (RQ3) describe each comment with 45 candidate features in four groups (source, repository, modification,
comment), drop correlated ones with AutoSpearman, fit a Random Forest to the judge's labels and explain it with SHAP.
Their package has the modelling code (address_feature_matrix/) but not the crawler that computed the features. This
module rebuilds the features from the package's definitions (statistics/RQ3/"feature intruction.xlsx"). Where the
package's own feature table allowed it, the definitions below were checked against it:
  * Cleaned_Body, the text the comment features use: identical for every comment without a tool header (the
    paper's tables also removed CodeRabbit's and code-review-gpt's headers, which these Actions don't have);
  * Text_Length, Has_Inline_Code, Has_Multiline_Code, Code_Total_Length, Code_Text_Ratio, File_Depth: identical;
  * Comment_Adds / Comment_Dels: identical for 96.7% of comments (code-review-gpt aside, whose stored hunks differ).
    Among the rest, comments on a deleted line count it here; the paper's values count no line for them.
Modelling is in notebook 08b (rq3_model.py), with the LDA topics, which depend on the labels.

Data used:
  * notebook 07: data/rq2_comments.csv.gz, and its API cache (each PR, its inline comments, file versions);
  * notebook 04: data/action_workflow_runs.csv.gz, for the run of the Action that posted each comment;
  * the GitHub API, every answer cached next to notebook 07's:
      GET  /repos/{r}/commits/{sha}                  who wrote the reviewed commit
      GET  /repos/{r}/compare/{base}...{sha}         what the PR had changed by the reviewed commit, with line counts
      POST /graphql  Blob.text                       the changed files at the PR's merge base, for their line counts
      POST /graphql  Commit.history(author)          the author's earlier commits
      GET  /repos/{r}/issues/{n}/comments            the PR conversation, for the comment's place in it
      POST /graphql  issues, pullRequests            repository activity
      GET  /repos/{r}/git/trees/{sha}?recursive=1    files in the repository and their total size
      GET  /repos/{r}/contributors                   non-bot contributors
      GET  /repos/{r}/contents/{workflow}?ref={sha}  the workflow file of the run that posted the comment
      linguist's languages.yml                       which files are programming files
"""
from __future__ import annotations

import hashlib
import json
import math
import posixpath
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

import review_comments as rc
from github_search import GitHubSearch, GitHubSearchError

HUMAN = rc.HUMAN
LINGUIST_REPO = "github-linguist/linguist"
LINGUIST_PATH = "lib/linguist/languages.yml"
GRAPHQL_BLOBS_PER_QUERY = 20       # file texts per GraphQL query (a query that fails is split in two)
GRAPHQL_HISTORY_PER_QUERY = 10     # author histories per GraphQL query
GRAPHQL_REPOS_PER_QUERY = 50
GRAPHQL_SECONDS_PER_CALL = 0.75
ABSENT = object()                  # a GraphQL item that could not be looked up
_ALIAS = re.compile(r"^[rfa]\d+$")

# What started the run that posted the comment. Sun et al. read the workflow file instead: an `if:` condition made a
# comment "manual" (kept here as Trigger_Mode_Paper). The event says it directly: a comment such as "@claude review"
# or a click starts issue_comment / review / dispatch runs; opening or updating a PR starts pull_request runs.
MANUAL_EVENTS = frozenset({"issue_comment", "pull_request_review_comment", "pull_request_review", "workflow_dispatch",
                           "repository_dispatch", "issues", "discussion_comment"})
# pull_request runs count as manual when the workflow only listens for a person's action on the PR.
MANUAL_PR_TYPES = frozenset({"labeled", "unlabeled", "assigned", "unassigned", "review_requested",
                             "review_request_removed"})

# Sun et al.'s feature groups (Table X), with this module's column names. Source features are encoded in 08b, from
# Source, Trigger_Mode and Model_Configured; LDA topics are added there too.
FEATURE_GROUPS = {
    "repo": ["Repo_Total_File_Number", "Repo_Total_File_Size", "Repo_Total_PR_Number", "Repo_Total_Issue_Number",
             "Repo_Total_NonBot_Contributor_Number"],
    "modification": ["Author_Is_Anonymous", "Author_Is_Bot", "Author_Past_Commit_Count",
                     "Commit_Accumulated_Changed_File_Count", "Commit_Accumulated_Total_Change_Line_Count",
                     "Commit_Accumulated_Total_Add_Line_Count", "Commit_Accumulated_Total_Del_Line_Count",
                     "Commit_Base_Total_Line_Count", "Is_Programming_File", "File_Depth", "File_Change_Line_Count",
                     "File_Add_Line_Count", "File_Del_Line_Count", "File_Base_Line_Count", "Comment_Adds",
                     "Comment_Dels", "Comment_Changes"],
    "comment": ["Timeline_Index", "Cumulative_Prior_Text_Length", "Text_Length", "Has_Inline_Code",
                "Has_Multiline_Code", "Code_Total_Length", "Code_Text_Ratio"],
}
FEATURE_COLUMNS = [c for cols in FEATURE_GROUPS.values() for c in cols]
ID_COLUMNS = ["Comment_URL", "Source", "action", "repo", "pr_number", "comment_id", "created_at", "review_level",
              "Diff_path", "Original_Commit_id"]
INFO_COLUMNS = ["Cleaned_Body", "File_Final_Type", "Author_Login", "merge_base", "run_id", "run_event", "run_match",
                "workflow_path", "action_ref", "Trigger_Mode", "Trigger_Mode_Paper", "Model_Configured",
                "Model_Source", "problems"]
OUTPUT_COLUMNS = ID_COLUMNS + FEATURE_COLUMNS + INFO_COLUMNS


# --------------------------------------------------------------------------------------------------------------------
# The comment's text (checked against the package's feature table)

_IMAGE = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_TAG = re.compile(r"<[^>]+>")
_QUOTE = re.compile(r"(?m)^>.*$")
_MULTILINE_CODE = re.compile(r"```[\s\S]*?```")
_INLINE_CODE = re.compile(r"`[^`]+`")


def clean_body(body) -> str:
    """The comment's text as in Sun et al.'s Cleaned_Body: images removed, links reduced to their text, HTML tags
    removed (also inside code, as theirs were), quoted lines emptied, outer whitespace stripped."""
    text = "" if body is None or (isinstance(body, float) and math.isnan(body)) else str(body)
    text = _IMAGE.sub("", text)
    text = _LINK.sub(r"\1", text)
    text = _TAG.sub("", text)
    text = _QUOTE.sub("", text)
    return text.strip()


def text_features(cleaned: str) -> dict:
    """Text_Length, Has_Inline_Code, Has_Multiline_Code, Code_Total_Length (code with its backticks) and
    Code_Text_Ratio, from the cleaned text."""
    blocks = _MULTILINE_CODE.findall(cleaned)
    inline = _INLINE_CODE.findall(_MULTILINE_CODE.sub(" ", cleaned))
    code = sum(map(len, blocks)) + sum(map(len, inline))
    n = len(cleaned)
    return {"Text_Length": n, "Has_Inline_Code": bool(inline), "Has_Multiline_Code": bool(blocks),
            "Code_Total_Length": code, "Code_Text_Ratio": round(code / n, 4) if n else 0.0}


def _blank(x) -> bool:
    return x is None or (isinstance(x, float) and math.isnan(x)) or str(x).strip() == ""


def comment_scope(diff_hunk, review_start_line, review_level: str) -> Tuple[int, int]:
    """(Comment_Adds, Comment_Dels): added and deleted lines in the comment's scope. For the file-level Action the
    scope is the file's whole reviewed change. Otherwise it is the commented lines: the package's
    shape_change_for_patch_review without its 3-line context, i.e. the last line of notebook 07's Diff_hunk for a
    one-line comment, and the whole of it for a multi-line comment (07 adds no context to those)."""
    lines = str(diff_hunk or "").splitlines()
    if review_level != "file" and _blank(review_start_line):
        lines = lines[-1:]
    adds = sum(1 for line in lines if line.startswith("+") and not line.startswith("+++"))
    dels = sum(1 for line in lines if line.startswith("-") and not line.startswith("---"))
    return adds, dels


def file_depth(path: str) -> int:
    return str(path).count("/") + 1


def count_lines(text: Optional[str]) -> int:
    if not text:
        return 0
    return text.count("\n") + (0 if text.endswith("\n") else 1)


def timeline_position(comment_id: int, review_comments: Sequence[dict], issue_comments: Sequence[dict]
                      ) -> Tuple[Optional[int], Optional[int]]:
    """(Timeline_Index, Cumulative_Prior_Text_Length): the comment's place (from 1) among all the PR's general and
    inline comments in time order, and the cleaned length of all comments before it."""
    items = []
    for kind, comments in (("review", review_comments), ("issue", issue_comments)):
        for c in comments:
            t = rc.parse_time(c.get("created_at"))
            if t is not None:
                items.append((t, int(c.get("id") or 0), kind, len(clean_body(c.get("body")))))
    items.sort(key=lambda x: (x[0], x[1]))
    prior = 0
    for i, (_, cid, kind, length) in enumerate(items):
        if kind == "review" and cid == int(comment_id):
            return i + 1, prior
        prior += length
    return None, None


def is_bot_login(login: Optional[str], user_type: Optional[str] = None) -> bool:
    """Bots as in the paper's human filter: GitHub's Bot accounts, and logins containing "bot"."""
    return user_type == "Bot" or "bot" in str(login or "").lower()


# --------------------------------------------------------------------------------------------------------------------
# Linguist: programming, data, markup or prose

class Linguist:
    """File types from GitHub Linguist's languages.yml, by file name, then by the longest matching extension.
    When an extension belongs to several languages, a language whose main extension it is wins (".md": Markdown,
    not GCC Machine Description); then the first in the file's (alphabetical) order."""

    def __init__(self, languages_yml: str):
        yaml = ensure_yaml()
        langs = yaml.safe_load(languages_yml)
        self.filenames: Dict[str, List[Tuple[str, bool]]] = {}
        self.extensions: Dict[str, List[Tuple[str, bool]]] = {}
        for name, spec in langs.items():
            kind = (spec or {}).get("type", "unknown")
            for fn in spec.get("filenames") or []:
                self.filenames.setdefault(str(fn), []).append((kind, True))
            for i, ext in enumerate(spec.get("extensions") or []):
                self.extensions.setdefault(str(ext).lower(), []).append((kind, i == 0))
        self.languages = len(langs)

    def type_of(self, path: str) -> str:
        name = posixpath.basename(str(path))
        if name in self.filenames:
            return self.filenames[name][0][0]
        low = name.lower()
        matches = [ext for ext in self.extensions if low.endswith(ext) and len(low) > len(ext)]
        if not matches:
            return "unknown"
        candidates = self.extensions[max(matches, key=len)]
        primary = [kind for kind, first in candidates if first]
        return (primary or [kind for kind, _ in candidates])[0]


def ensure_yaml(log=print):
    try:
        import yaml
    except ImportError:
        log("installing pyyaml in this kernel")
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "pyyaml"], check=True)
        import yaml
    return yaml


# --------------------------------------------------------------------------------------------------------------------
# The workflow that posted an Action's comment

_ARGS_MODEL = re.compile(r"(?:--model|-m)(?:=|\s+)[\"']?([A-Za-z0-9._:/\-\[\]]+)")
_SETTINGS_MODEL = re.compile(r'"model"\s*:\s*(?:\{[^{}]*?"name"\s*:\s*"([^"]+)"|"([^"]+)")')
_NOT_THE_MODEL = ("fallback", "turbo", "weak", "embedding", "provider", "reasoning", "small", "fast")


def _model_keys(mapping) -> List[Tuple[str, str]]:
    """(key, value) pairs of a YAML mapping whose key names a model, "model" itself first."""
    if not isinstance(mapping, dict):
        return []
    out = []
    for k, v in mapping.items():
        key = str(k).lower()
        if "model" in key and not any(x in key for x in _NOT_THE_MODEL) and isinstance(v, (str, int, float)):
            out.append((str(k), str(v).strip()))
    out.sort(key=lambda kv: kv[0].lower().split(".")[-1] != "model")
    return out


def find_model(workflow: dict, job: dict, step: dict) -> Tuple[str, str]:
    """(model, where it was found) for one step that uses the Action; ("", "none") when the workflow names none
    (the Action's default applies)."""
    found: List[Tuple[str, str]] = []
    with_ = step.get("with") if isinstance(step.get("with"), dict) else {}
    found += [(v, f"with.{k}") for k, v in _model_keys(with_)]
    for k, v in with_.items():
        if isinstance(v, str) and "args" in str(k).lower():
            m = _ARGS_MODEL.search(v)
            if m:
                found.append((m.group(1), f"with.{k}"))
        if isinstance(v, str) and str(k).lower() == "settings":
            m = _SETTINGS_MODEL.search(v)
            if m:
                found.append((m.group(1) or m.group(2), "with.settings"))
    for scope, holder in (("step", step), ("job", job), ("workflow", workflow)):
        found += [(v, f"{scope}.env.{k}") for k, v in _model_keys(holder.get("env"))]
    for value, where in found:
        if value:
            return value, where
    return "", "none"


def parse_workflow(text: Optional[str], action: str) -> dict:
    """What a workflow file says about one Action: the model, Sun et al.'s trigger rule (an `if:` on the job or step
    that uses the Action) and whether its pull_request triggers only fire on a person's action."""
    out = {"status": "ok", "model": "", "model_source": "none", "action_ref": "", "has_if": None,
           "pr_manual_only": False}
    if text is None:
        return dict(out, status="unavailable")
    yaml = ensure_yaml()
    try:
        wf = yaml.safe_load(text)
    except yaml.YAMLError:
        return dict(out, status="unparsable")
    if not isinstance(wf, dict):
        return dict(out, status="unparsable")
    on = wf.get("on", wf.get(True))   # YAML 1.1 reads a bare `on` key as True
    pr_types = []
    if isinstance(on, dict):
        for event in ("pull_request", "pull_request_target"):
            if event in on:
                spec = on[event]
                types = spec.get("types") if isinstance(spec, dict) else None
                pr_types.append([types] if isinstance(types, str) else (types or None))
    out["pr_manual_only"] = bool(pr_types) and all(t and set(map(str, t)) <= MANUAL_PR_TYPES for t in pr_types)
    uses_action = []
    for job in (wf.get("jobs") or {}).values():
        if not isinstance(job, dict):
            continue
        for step in job.get("steps") or []:
            if isinstance(step, dict) and str(step.get("uses", "")).split("@")[0].strip().lower() == action.lower():
                uses_action.append((job, step))
    if not uses_action:
        return dict(out, status="action not in workflow")
    out["has_if"] = any("if" in job or "if" in step for job, step in uses_action)
    job, step = uses_action[0]
    uses = str(step.get("uses", ""))
    out["action_ref"] = uses.split("@", 1)[1] if "@" in uses else ""
    for job, step in uses_action:
        model, where = find_model(wf, job, step)
        if model:
            out["model"], out["model_source"] = model, where
            break
    if "${{" in out["model"]:
        out["model_source"] += " (expression)"
    return out


def trigger_mode(event: Optional[str], pr_manual_only: bool) -> str:
    if not event:
        return "unknown"
    if event in MANUAL_EVENTS or (event in ("pull_request", "pull_request_target") and pr_manual_only):
        return "manual"
    return "auto"


def paper_trigger_mode(has_if: Optional[bool]) -> str:
    return "unknown" if has_if is None else ("manual" if has_if else "auto")


def load_runs(runs_csv, comments: pd.DataFrame, chunksize: int = 500_000) -> pd.DataFrame:
    """Notebook 04's workflow runs of the comments' PRs (the file is read in chunks; it is large)."""
    keys = set(zip(comments["repo"].str.lower(), comments["pr_number"].astype(int)))
    cols = ["action", "repo", "workflow_path", "run_id", "event", "conclusion", "created_at", "head_sha", "pr_number"]
    parts = []
    for chunk in pd.read_csv(runs_csv, usecols=cols, chunksize=chunksize, dtype={"repo": str, "pr_number": "Int64",
                                                                                   "run_id": "Int64"}):
        chunk = chunk[chunk["pr_number"].notna()]
        hit = [k in keys for k in zip(chunk["repo"].str.lower(), chunk["pr_number"].astype(int))]
        parts.append(chunk[hit])
    runs = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)
    runs = runs[runs["conclusion"].astype(str) != "skipped"].copy()
    runs["repo_l"] = runs["repo"].str.lower()
    runs["t"] = runs["created_at"].map(rc.parse_time)
    return runs.sort_values("t").reset_index(drop=True)


def match_run(runs: pd.DataFrame, created_at) -> Tuple[Optional[dict], str]:
    """The Action's run that posted a comment: its last run on the PR that started before the comment (the comment
    comes during the run). Falls back to the first run after it."""
    if runs.empty:
        return None, "no run"
    t = rc.parse_time(created_at)
    before = runs[runs["t"] <= t]
    if len(before):
        return before.iloc[-1].to_dict(), "last run before the comment"
    return runs.iloc[0].to_dict(), "first run after the comment"


# --------------------------------------------------------------------------------------------------------------------
# GitHub, cached

class RQ3Data:
    """The API calls for the RQ3 features, each answer cached under notebook 07's cache (subfolder rq3/)."""

    def __init__(self, client: GitHubSearch, cache_dir, log=print):
        self.client = client
        self.gh = rc.GitHubData(client, cache_dir)   # notebook 07's PRs, comments and file versions
        self.cache = self.gh.cache
        self.log = log

    def _path(self, repo: str, *parts: str) -> Path:
        return self.cache.path(repo, "rq3", *parts)

    def _rest_cached(self, path: Path, fetch: Callable[[], dict]) -> dict:
        rec = self.cache.get(path)
        if rec is None:
            try:
                rec = dict(fetch(), status="ok")
            except GitHubSearchError as e:
                if not rc._permanent(e):
                    raise
                rec = {"status": "unavailable", "error": f"HTTP {e.status}"}
            self.cache.put(path, rec)
        return rec

    # ---- per PR
    def issue_comments(self, repo: str, number: int) -> dict:
        def fetch():
            items, page = [], 1
            while True:
                batch = self.client.rest(f"/repos/{repo}/issues/{int(number)}/comments", {"per_page": 100, "page": page})
                items += [{"id": c.get("id"), "created_at": c.get("created_at"),
                           "login": (c.get("user") or {}).get("login"), "body": c.get("body") or ""} for c in batch]
                if len(batch) < 100:
                    return {"comments": items}
                page += 1
        return self._rest_cached(self._path(repo, "issue_comments", f"{int(number)}.json.gz"), fetch)

    # ---- per commit
    def commit(self, repo: str, sha: str) -> dict:
        def fetch():
            data = self.client.rest(f"/repos/{repo}/commits/{sha}")
            author = data.get("author") or {}
            return {"login": author.get("login"), "type": author.get("type"), "node_id": author.get("node_id"),
                    "date": ((data.get("commit") or {}).get("author") or {}).get("date")}
        return self._rest_cached(self._path(repo, "commits", f"{sha}.json.gz"), fetch)

    def compare(self, repo: str, base: str, head: str) -> dict:
        """The PR's change from its base up to `head`, file by file with line counts (GitHub lists at most 300
        files), and the merge base it was computed from."""
        def fetch():
            data = self.client.rest(f"/repos/{repo}/compare/{base}...{head}", {"per_page": 1})
            files = [{k: f.get(k) for k in ("filename", "previous_filename", "status", "additions", "deletions",
                                             "changes")} for f in data.get("files") or []]
            return {"merge_base": (data.get("merge_base_commit") or {}).get("sha"), "files": files,
                    "truncated": len(files) >= 300}
        return self._rest_cached(self._path(repo, "compare", f"{base}...{head}.json.gz"), fetch)

    # ---- per repository
    def repo_info(self, repos: Iterable[str]) -> Dict[str, dict]:
        """Issue and PR counts and the default branch's head, 50 repositories per GraphQL query."""
        repos = list(dict.fromkeys(repos))
        out = {r: self.cache.get(self._path(r, "repo.json.gz")) for r in repos}
        todo = [r for r in repos if out[r] is None]

        def query(batch):
            lines = []
            for i, repo in enumerate(batch):
                owner, name = repo.split("/", 1)
                lines.append(f"r{i}: repository(owner: {json.dumps(owner)}, name: {json.dumps(name)}) "
                             "{ nameWithOwner issues { totalCount } pullRequests { totalCount } "
                             "defaultBranchRef { name target { oid } } }")
            return "query {\n" + "\n".join(lines) + "\n}"

        def store(repo, node, error, keep=True):
            if node is not ABSENT and node:
                rec = {"status": "ok", "issues": node["issues"]["totalCount"],
                       "prs": node["pullRequests"]["totalCount"],
                       "head": ((node.get("defaultBranchRef") or {}).get("target") or {}).get("oid")}
            else:
                rec = {"status": "unavailable", "error": error or "not found"}
            if keep:
                self.cache.put(self._path(repo, "repo.json.gz"), rec)
            out[repo] = rec

        self._graphql_batches(todo, GRAPHQL_REPOS_PER_QUERY, query, lambda data, i: data.get(f"r{i}"), store,
                              "repositories")
        return out

    def tree(self, repo: str, sha: str) -> dict:
        """Files (blobs) in the repository at `sha` and their total size; `truncated` if GitHub cut the list."""
        def fetch():
            data = self.client.rest(f"/repos/{repo}/git/trees/{sha}", {"recursive": 1})
            blobs = [e for e in data.get("tree") or [] if e.get("type") == "blob"]
            return {"files": len(blobs), "size": sum(int(e.get("size") or 0) for e in blobs),
                    "truncated": bool(data.get("truncated"))}
        return self._rest_cached(self._path(repo, "tree", f"{sha}.json.gz"), fetch)

    def contributors(self, repo: str) -> dict:
        """Contributors with a GitHub account (login, type). GitHub links at most the first 500 author emails."""
        def fetch():
            items, page = [], 1
            while True:
                batch = self.client.rest(f"/repos/{repo}/contributors", {"per_page": 100, "page": page})
                if not isinstance(batch, list):
                    batch = []
                items += [[c.get("login"), c.get("type")] for c in batch]
                if len(batch) < 100:
                    return {"contributors": items}
                page += 1
        return self._rest_cached(self._path(repo, "contributors.json.gz"), fetch)

    # ---- GraphQL batches
    def line_counts(self, repo: str, sha: str, paths: Iterable[str]) -> Dict[str, dict]:
        """{path: {"status": "ok" | "missing" | "binary" | "unavailable", "lines": n}} at commit `sha`."""
        paths = list(dict.fromkeys(paths))
        key = lambda p: self._path(repo, "lines", sha, hashlib.sha1(p.encode("utf-8")).hexdigest() + ".json.gz")
        out = {p: self.cache.get(key(p)) for p in paths}
        todo = [p for p in paths if out[p] is None]
        owner, name = repo.split("/", 1)

        def query(batch):
            fields = [f"f{i}: object(expression: {json.dumps(sha + ':' + p)}) "
                      "{ __typename ... on Blob { isBinary isTruncated text } }" for i, p in enumerate(batch)]
            return (f"query {{ repository(owner: {json.dumps(owner)}, name: {json.dumps(name)}) {{\n"
                    + "\n".join(fields) + "\n} }")

        def node_of(data, i):
            repository = (data or {}).get("repository")
            return ABSENT if repository is None else repository.get(f"f{i}")

        def store(path, node, error, keep=True):
            if node is ABSENT:
                rec = {"status": "unavailable", "error": error or "repository not found"}
            elif node is None:
                rec = {"status": "missing", "lines": 0}
            elif node.get("__typename") != "Blob":
                rec = {"status": "unavailable", "error": node.get("__typename")}
            elif node.get("isBinary"):
                rec = {"status": "binary", "lines": 0}
            elif node.get("isTruncated"):   # large file: the REST API gives the whole text
                full = self.gh.file(repo, sha, path)
                rec = ({"status": "ok", "lines": count_lines(full["text"])} if full["status"] == "ok"
                       else {"status": "unavailable", "error": full.get("error", full["status"])})
            else:
                rec = {"status": "ok", "lines": count_lines(node.get("text"))}
            if keep:
                self.cache.put(key(path), rec)
            out[path] = rec

        self._graphql_batches(todo, GRAPHQL_BLOBS_PER_QUERY, query, node_of, store, f"files of {repo}", quiet=True)
        return out

    def author_commits(self, items: Iterable[Tuple[str, str, str]]) -> Dict[Tuple[str, str, str], dict]:
        """For (repo, sha, author node id): the author's commits in the history up to and including `sha`."""
        items = list(dict.fromkeys(items))
        key = lambda it: self._path(it[0], "history", f"{it[1]}-{hashlib.sha1(it[2].encode()).hexdigest()[:16]}.json.gz")
        out = {it: self.cache.get(key(it)) for it in items}
        todo = [it for it in items if out[it] is None]

        def query(batch):
            lines = []
            for i, (repo, sha, node_id) in enumerate(batch):
                owner, name = repo.split("/", 1)
                lines.append(f"a{i}: repository(owner: {json.dumps(owner)}, name: {json.dumps(name)}) "
                             f"{{ object(oid: {json.dumps(sha)}) {{ ... on Commit {{ "
                             f"history(author: {{id: {json.dumps(node_id)}}}) {{ totalCount }} }} }} }}")
            return "query {\n" + "\n".join(lines) + "\n}"

        def node_of(data, i):
            repo = (data or {}).get(f"a{i}")
            return ((repo or {}).get("object") or {}).get("history")

        def store(it, node, error, keep=True):
            rec = ({"status": "ok", "count": int(node["totalCount"])} if node is not ABSENT and node
                   else {"status": "unavailable", "error": error or "commit or author not found"})
            if keep:
                self.cache.put(key(it), rec)
            out[it] = rec

        self._graphql_batches(todo, GRAPHQL_HISTORY_PER_QUERY, query, node_of, store, "author histories")
        return out

    def _graphql_batches(self, todo: list, size: int, build: Callable, pick: Callable, store: Callable, what: str,
                         quiet: bool = False) -> None:
        """Run `todo` through GraphQL `size` at a time. `build(batch)` writes the query with one alias per item (r0,
        f1, a2, ...); `pick(data, i)` returns item i's node. `store(item, node, error, keep)` gets ABSENT as the node
        when the item could not be looked up: a query that fails as a whole is split in two, down to single items. An
        item whose own part of the answer has an error, or that GitHub refuses (4xx), is stored as unavailable; one
        that fails on server errors after the retries is not stored (keep=False), so the next run tries it again."""
        queue = [todo[i:i + size] for i in range(0, len(todo), size)]
        if todo and not quiet:
            self.log(f"    {len(todo):,} {what} to look up (~{len(queue):,} GraphQL queries)")
        while queue:
            batch = queue.pop(0)
            try:
                body = self.client.graphql(build(batch), max_retries=2)
                data = body.get("data")
                if not data and body.get("errors"):
                    raise GitHubSearchError(200, json.dumps(body["errors"])[:300], "graphql")
            except GitHubSearchError as exc:
                if exc.status == 401:
                    raise
                if len(batch) > 1:
                    mid = len(batch) // 2
                    queue[:0] = [batch[:mid], batch[mid:]]
                else:
                    store(batch[0], ABSENT, str(exc)[:200], keep=rc._permanent(exc) or exc.status == 200)
                continue
            errors = {}
            for e in body.get("errors") or []:
                alias = next((str(x) for x in e.get("path") or [] if _ALIAS.match(str(x))), None)
                if alias is not None:
                    errors[int(alias[1:])] = e.get("type") or e.get("message") or "error"
            for i, item in enumerate(batch):
                if i in errors:
                    store(item, ABSENT, errors[i])
                else:
                    store(item, pick(data, i), "")


def linguist_types(data: RQ3Data, ref: Optional[str] = None, log=print) -> Tuple[Linguist, str]:
    """Linguist's languages.yml at `ref` (default: the head of its default branch, looked up once and cached)."""
    if ref is None:
        ref_file = data.cache.path(LINGUIST_REPO, "rq3", "ref.json.gz")
        rec = data.cache.get(ref_file)
        if rec is None:
            branch = data.client.rest(f"/repos/{LINGUIST_REPO}")["default_branch"]
            sha = data.client.rest(f"/repos/{LINGUIST_REPO}/commits/{branch}")["sha"]
            rec = {"sha": sha, "looked_up": time.strftime("%Y-%m-%d")}
            data.cache.put(ref_file, rec)
        ref = rec["sha"]
    f = data.gh.file(LINGUIST_REPO, ref, LINGUIST_PATH)
    if f["status"] != "ok":
        raise RuntimeError(f"could not read {LINGUIST_REPO}/{LINGUIST_PATH} at {ref}: {f}")
    linguist = Linguist(f["text"])
    log(f"Linguist {ref[:10]}: {linguist.languages} languages")
    return linguist, ref


# --------------------------------------------------------------------------------------------------------------------
# Building the table

class FeatureBuilder:
    """One row of features per comment of notebook 07's data/rq2_comments.csv.gz."""

    def __init__(self, data: RQ3Data, runs: pd.DataFrame, linguist: Linguist, log=print):
        self.data = data
        self.runs = runs
        self.linguist = linguist
        self.log = log
        self._runs_by_pr = {k: d for k, d in runs.groupby(["repo_l", "pr_number", "action"])}

    def build(self, comments: pd.DataFrame, progress_every: int = 50) -> pd.DataFrame:
        d, log = self.data, self.log
        comments = comments.copy()
        comments["pr_number"] = comments["pr_number"].astype(int)
        start, calls0 = time.monotonic(), d.client.api_calls

        def step(name):
            log(f"{name} ({d.client.api_calls - calls0:,} API calls, {(time.monotonic() - start) / 60:.1f} min)")

        step("1/6 repositories")
        repos = list(dict.fromkeys(comments["repo"]))
        info = d.repo_info(repos)
        repo_rows = {}
        for i, repo in enumerate(repos, 1):
            rec = info[repo]
            tree = d.tree(repo, rec["head"]) if rec.get("status") == "ok" and rec.get("head") else {"status": "none"}
            contrib = d.contributors(repo)
            people = ([c for c in contrib.get("contributors", []) if not is_bot_login(c[0], c[1])]
                      if contrib["status"] == "ok" else None)
            repo_rows[repo] = {
                "Repo_Total_File_Number": tree.get("files"), "Repo_Total_File_Size": tree.get("size"),
                "Repo_Total_PR_Number": rec.get("prs"), "Repo_Total_Issue_Number": rec.get("issues"),
                "Repo_Total_NonBot_Contributor_Number": None if people is None else len(people),
                "_problems": [p for p, bad in (("repository unavailable", rec.get("status") != "ok"),
                                                ("file tree unavailable", tree.get("status") != "ok"),
                                                ("file tree truncated", bool(tree.get("truncated"))),
                                                ("contributors unavailable", people is None)) if bad]}
            if i % progress_every == 0:
                log(f"    {i:,}/{len(repos):,} repositories")

        step("2/6 PRs and their conversations")
        prs = {}
        keys = list(dict.fromkeys(zip(comments["repo"], comments["pr_number"])))
        for i, (repo, number) in enumerate(keys, 1):
            pr = d.gh.pr(repo, number)
            prs[(repo, number)] = {"pr": pr.get("pr") or {}, "review": pr.get("comments") or [],
                                   "issue": d.issue_comments(repo, number)}
            if i % progress_every == 0:
                log(f"    {i:,}/{len(keys):,} PRs")

        step("3/6 reviewed commits and what the PR had changed by then")
        commits, changes = {}, {}
        keys = list(dict.fromkeys(zip(comments["repo"], comments["pr_number"], comments["Original_Commit_id"])))
        for i, (repo, number, sha) in enumerate(keys, 1):
            commits[(repo, sha)] = d.commit(repo, sha)
            base = prs[(repo, number)]["pr"].get("base_sha")
            changes[(repo, number, sha)] = d.compare(repo, base, sha) if base else {"status": "no base"}
            if i % progress_every == 0:
                log(f"    {i:,}/{len(keys):,} commits")

        step("4/6 line counts of the changed files before the PR")
        wanted: Dict[Tuple[str, str], set] = {}
        for (repo, _, _), ch in changes.items():
            if ch.get("status") == "ok" and ch.get("merge_base"):
                paths = wanted.setdefault((repo, ch["merge_base"]), set())
                paths.update(f.get("previous_filename") or f["filename"] for f in ch["files"]
                             if f.get("status") != "added")
        todo = sum(len(p) for p in wanted.values())
        log(f"    {todo:,} files at {len(wanted):,} merge bases")
        lines = {}
        for i, ((repo, base), paths) in enumerate(wanted.items(), 1):
            lines[(repo, base)] = d.line_counts(repo, base, sorted(paths))
            if i % progress_every == 0:
                log(f"    {i:,}/{len(wanted):,} merge bases ({d.client.api_calls - calls0:,} API calls)")

        step("5/6 the authors' earlier commits")
        items = [(repo, sha, c["node_id"]) for (repo, sha), c in commits.items()
                 if c.get("status") == "ok" and c.get("node_id") and not is_bot_login(c.get("login"), c.get("type"))]
        history = d.author_commits(items)

        step("6/6 the runs and workflow files behind the Actions' comments")
        rows = []
        for i, c in enumerate(comments.to_dict(orient="records"), 1):
            rows.append(self._row(c, repo_rows[c["repo"]], prs[(c["repo"], c["pr_number"])],
                                  commits[(c["repo"], c["Original_Commit_id"])],
                                  changes[(c["repo"], c["pr_number"], c["Original_Commit_id"])], lines, history))
            if i % (progress_every * 10) == 0:
                log(f"    {i:,}/{len(comments):,} comments ({d.client.api_calls - calls0:,} API calls)")
        step(f"done: {len(rows):,} comments")
        return pd.DataFrame(rows).reindex(columns=OUTPUT_COLUMNS)

    def _row(self, c: dict, repo: dict, pr: dict, commit: dict, change: dict, lines: dict, history: dict) -> dict:
        problems = list(repo["_problems"])
        row = {k: c.get(k) for k in ID_COLUMNS}
        row.update({k: v for k, v in repo.items() if not k.startswith("_")})

        # the comment
        raw = next((x for x in pr["review"] if int(x.get("id") or 0) == int(c["comment_id"])), None)
        if raw is None:
            problems.append("comment not in notebook 07's cache")
        cleaned = clean_body(raw.get("body") if raw else "")
        row["Cleaned_Body"] = cleaned
        row.update(text_features(cleaned))
        issue = pr["issue"]
        if issue["status"] != "ok":
            problems.append("PR conversation unavailable")
        row["Timeline_Index"], row["Cumulative_Prior_Text_Length"] = timeline_position(
            c["comment_id"], pr["review"], issue.get("comments") or [])
        adds, dels = comment_scope(c.get("Diff_hunk"), c.get("Review_Start_Line"), c.get("review_level"))
        row.update(Comment_Adds=adds, Comment_Dels=dels, Comment_Changes=adds + dels)

        # the file
        path = str(c["Diff_path"])
        row["File_Depth"] = file_depth(path)
        row["File_Final_Type"] = self.linguist.type_of(path)
        row["Is_Programming_File"] = row["File_Final_Type"] == "programming"

        # the PR's change by the reviewed commit
        if change.get("status") == "ok":
            files = change["files"]
            base_lines = lines.get((c["repo"], change.get("merge_base")), {})
            row["merge_base"] = change.get("merge_base")
            row["Commit_Accumulated_Changed_File_Count"] = len(files)
            row["Commit_Accumulated_Total_Add_Line_Count"] = sum(int(f.get("additions") or 0) for f in files)
            row["Commit_Accumulated_Total_Del_Line_Count"] = sum(int(f.get("deletions") or 0) for f in files)
            row["Commit_Accumulated_Total_Change_Line_Count"] = (row["Commit_Accumulated_Total_Add_Line_Count"]
                                                                 + row["Commit_Accumulated_Total_Del_Line_Count"])
            total, missing = 0, 0
            for f in files:
                if f.get("status") == "added":
                    continue
                rec = base_lines.get(f.get("previous_filename") or f["filename"])
                if rec is None or rec.get("status") == "unavailable":
                    missing += 1
                else:
                    total += int(rec["lines"])
            row["Commit_Base_Total_Line_Count"] = total
            if missing:
                problems.append(f"{missing} base file(s) unreadable")
            if change.get("truncated"):
                problems.append("PR change has 300+ files (GitHub's limit)")
            f = next((f for f in files if f["filename"] == path), None)
            if f is None:
                problems.append("commented file not in the PR's change")
            else:
                row["File_Add_Line_Count"] = int(f.get("additions") or 0)
                row["File_Del_Line_Count"] = int(f.get("deletions") or 0)
                row["File_Change_Line_Count"] = row["File_Add_Line_Count"] + row["File_Del_Line_Count"]
                if f.get("status") == "added":
                    row["File_Base_Line_Count"] = 0
                else:
                    rec = base_lines.get(f.get("previous_filename") or f["filename"])
                    if rec is not None and rec.get("status") != "unavailable":
                        row["File_Base_Line_Count"] = int(rec["lines"])
                    else:
                        problems.append("commented file unreadable at the merge base")
        else:
            problems.append(f"PR change unavailable ({change.get('status')}, {change.get('error', '')})")

        # the reviewed commit's author
        if commit.get("status") == "ok":
            login = commit.get("login")
            row["Author_Login"] = login
            row["Author_Is_Anonymous"] = login is None
            row["Author_Is_Bot"] = login is not None and is_bot_login(login, commit.get("type"))
            if row["Author_Is_Anonymous"] or row["Author_Is_Bot"]:
                row["Author_Past_Commit_Count"] = 0   # as in the paper
            else:
                h = history.get((c["repo"], c["Original_Commit_id"], commit.get("node_id")))
                if h and h.get("status") == "ok":
                    row["Author_Past_Commit_Count"] = max(h["count"] - 1, 0)   # earlier commits: not this one
                else:
                    problems.append("author's commit history unavailable")
        else:
            problems.append("reviewed commit unavailable")

        # who posted it, how it was triggered, which model
        if c["Source"] == HUMAN:
            row.update(Trigger_Mode="human", Trigger_Mode_Paper="human", Model_Configured="human",
                       Model_Source="human")
        else:
            row.update(self._run_features(c, problems))
        row["problems"] = "; ".join(problems)
        return row

    def _run_features(self, c: dict, problems: List[str]) -> dict:
        runs = self._runs_by_pr.get((str(c["repo"]).lower(), int(c["pr_number"]), c["action"]))
        run, how = match_run(runs if runs is not None else self.runs.iloc[0:0], c["created_at"])
        if run is None:
            problems.append("no run of the Action on this PR")
            return {"run_match": how, "Trigger_Mode": "unknown", "Trigger_Mode_Paper": "unknown",
                    "Model_Configured": "", "Model_Source": "no run"}
        f = self.data.gh.file(c["repo"], run["head_sha"], run["workflow_path"])
        wf = parse_workflow(f.get("text") if f["status"] == "ok" else None, c["action"])
        if wf["status"] != "ok":
            problems.append(f"workflow file {wf['status']}")
        return {"run_id": run["run_id"], "run_event": run["event"], "run_match": how,
                "workflow_path": run["workflow_path"], "action_ref": wf["action_ref"],
                "Trigger_Mode": trigger_mode(run["event"], wf["pr_manual_only"]),
                "Trigger_Mode_Paper": paper_trigger_mode(wf["has_if"]),
                "Model_Configured": wf["model"],
                "Model_Source": wf["model_source"] if wf["status"] == "ok" else f"workflow {wf['status']}"}


# --------------------------------------------------------------------------------------------------------------------
# A timed trial on a few PRs

def pilot_comments(comments: pd.DataFrame, prs_per_action: int = 5) -> pd.DataFrame:
    """All comments (the Action's and the humans') on each Action's first PRs in notebook 06's order."""
    prs = (comments.sort_values("cap_order").drop_duplicates(["action", "repo", "pr_number"])
           .groupby("action", sort=False).head(prs_per_action))
    keys = set(zip(prs["repo"], prs["pr_number"]))
    return comments[[k in keys for k in zip(comments["repo"], comments["pr_number"])]]


def projection(pilot: pd.DataFrame, comments: pd.DataFrame, api_calls: int, seconds: float) -> pd.Series:
    """The pilot's API calls and time per PR, scaled to the PRs still to do. Calls are paced at
    GRAPHQL_SECONDS_PER_CALL (the REST pacing is the same), so the hours are a floor."""
    done = pilot.groupby(["repo", "pr_number"]).ngroups
    total = comments.groupby(["repo", "pr_number"]).ngroups
    per_pr = api_calls / done if done else float("nan")
    left = max(total - done, 0)
    return pd.Series({"pilot PRs": done, "pilot comments": len(pilot), "pilot API calls": api_calls,
                      "pilot minutes": round(seconds / 60, 1), "API calls per PR": round(per_pr, 1),
                      "PRs left": left, "API calls left (estimate)": round(per_pr * left),
                      "hours left (estimate)": round(per_pr * left * GRAPHQL_SECONDS_PER_CALL / 3600, 2)})


# --------------------------------------------------------------------------------------------------------------------
# Tables

def coverage(features: pd.DataFrame) -> pd.DataFrame:
    """Share of comments with each feature, per source (100 = every comment has it)."""
    cols = FEATURE_COLUMNS
    t = features.groupby("Source")[cols].apply(lambda d: d.notna().mean() * 100).T.round(1)
    t["all"] = (features[cols].notna().mean() * 100).round(1)
    return t


def problems_table(features: pd.DataFrame) -> pd.DataFrame:
    p = features.assign(problem=features["problems"].fillna("").str.split("; ")).explode("problem")
    p = p[p["problem"] != ""]
    if p.empty:
        return pd.DataFrame(columns=["Source", "problem", "comments"])
    p["problem"] = p["problem"].str.replace(r"^\d+ base", "n base", regex=True)
    return p.groupby(["Source", "problem"]).size().rename("comments").reset_index()


def trigger_table(features: pd.DataFrame) -> pd.DataFrame:
    a = features[features["Source"] != HUMAN]
    return pd.crosstab([a["Source"], a["run_event"].fillna("?")], [a["Trigger_Mode"], a["Trigger_Mode_Paper"]],
                       rownames=["Source", "event"], colnames=["Trigger_Mode (event)", "paper's if-rule"])


def model_table(features: pd.DataFrame) -> pd.DataFrame:
    a = features[features["Source"] != HUMAN].copy()
    a["Model_Configured"] = a["Model_Configured"].fillna("").replace("", "(none: the Action's default)")
    return (a.groupby(["Source", "Model_Configured", "Model_Source"]).agg(comments=("Comment_URL", "size"),
                                                                        versions=("action_ref", lambda s: ", ".join(sorted(set(s.dropna().astype(str)) - {""}))[:80]))
            .reset_index().sort_values(["Source", "comments"], ascending=[True, False]).reset_index(drop=True))


def summary(features: pd.DataFrame) -> pd.DataFrame:
    """Medians of the numeric features per source, as a first look."""
    num = [c for c in FEATURE_COLUMNS if features[c].dtype != bool and c not in ("Author_Is_Anonymous", "Author_Is_Bot",
                                                                                "Is_Programming_File", "Has_Inline_Code",
                                                                                "Has_Multiline_Code")]
    return features.groupby("Source")[num].median().T


def record(settings: dict, inputs: Dict[str, Path], features: pd.DataFrame, api_calls: int) -> dict:
    return {"settings": settings,
            "inputs": {k: {"path": str(p), "sha256": rc.sha256_file(p)} for k, p in inputs.items()},
            "comments": features.groupby("Source").size().to_dict(),
            "comments_with_problems": int((features["problems"].fillna("") != "").sum()),
            "api_calls_this_session": api_calls,
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
