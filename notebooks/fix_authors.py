"""Who made the changes that followed a review comment: a person, a bot, or both? (notebook 07c)

Notebook 07 built each comment's Change_Until_Merged from the commented file's text at the reviewed commit and at the
merge commit. Agentic Actions can push commits themselves (claude[bot] fixing what it, or a person, pointed out), so
a change after a comment is not always a developer acting on it. Sun et al.'s Actions could not commit, so the
paper's "addressed" meant a developer's change. This module asks GitHub who wrote the commits after each comment:

  GET /repos/{r}/pulls/{n}/commits     the PR's commits in the PR's order, oldest first. GitHub lists at most 250
                                       (`pr_commits_capped`).
  GET /repos/{r}/commits/{sha}         author, committer, parents, message and changed files of the commits that
                                       may follow a comment (see commits_needed). Long file lists are paged.

For each comment it takes the PR's commits that came after the comment (fix_author_rule):
  * "after reviewed commit": those after the comment's reviewed commit (Original_Commit_id) in the PR's order;
  * "by date": when the reviewed commit is no longer among the PR's commits (the branch was rebased or
    force-pushed), those whose author date is after the comment. A rebase keeps a commit's author date and changes
    its committer date, so rebased commits from before the comment are not taken. Commits authored before the
    comment but committed after it (rebased, or amended) are counted in rewritten_commits and not taken.
It then follows renames of the commented file (Diff_path) and sorts the commits that touched the file:
  * merge commits (two or more parents, e.g. "Merge main into branch") are skipped, but recorded in
    merge_commit_touched_file: they bring in work from other branches;
  * a commit is a bot's if its GitHub account is of type "Bot", its login ends in "[bot]", or the login is a known
    bot (KNOWN_BOTS: github-actions[bot], the Actions' accounts and notebook 07's OTHER_BOTS). The account is the
    commit's author, or its committer when the author has no GitHub account (GitHub's own "web-flow" committer
    doesn't count);
  * a commit with no GitHub account at all is a person's, unless the git author's or committer's name or e-mail is
    a known bot's or an AI tool's (bot_or_tool). Its author is unknown only if it has no name and no e-mail;
  * a "Co-authored-by:" trailer naming an AI coding tool (a person committing with an AI tool) is recorded in
    ai_coauthor_trailer. It does not make the commit a bot's; it is for a sensitivity check.

fix_author: "human" (people's commits only, possibly with commits of unknown author), "bot" (bots' commits only),
"both", "none" (no commit after the comment touched the file) or "unknown" (unknown_reason says why).
fix_author_detail is "person, no GitHub account" when the person's part rests only on commits without an account.

Every answer is cached under the cache folder (notebook 07c: data/cache/rq2/fix_authors/), so a rerun resumes
without repeating calls. The tables at the end recompute notebook 07b's RQ2 tables with rq2_judge's own functions,
splitting "addressed" by who made the change.
"""
from __future__ import annotations

import math
import re
import subprocess
import time
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import pandas as pd

import kev_judge as kj
import review_comments as rc
import rq2_judge as rj
from github_search import GitHubSearch, GitHubSearchError

HUMAN = rc.HUMAN
PR_COMMITS_CAP = 250            # GitHub's limit for GET /pulls/{n}/commits
PER_PAGE = 100
MAX_FILE_PAGES = 30             # GitHub lists at most 3,000 changed files of a commit
SECONDS_PER_CALL = rc.CORE_SECONDS_PER_CALL

# Bots: GitHub's Bot accounts, logins ending in [bot], and these (lower case).
KNOWN_BOTS = frozenset({"github-actions[bot]"}
                       | {b.lower() for bots in rc.ACTION_BOTS.values() for b in bots}
                       | set(rc.OTHER_BOTS))
WEB_FLOW = "web-flow"           # GitHub's committer for web-UI and API commits: says nothing about who wrote them

# The event of the Action's run that pushed a bot's commit: did a person ask for the fix?
MANUAL_FIX_EVENTS = frozenset({"issue_comment", "pull_request_review_comment", "pull_request_review",
                               "workflow_dispatch"})
AUTO_FIX_EVENTS = frozenset({"pull_request", "pull_request_target"})

# "Co-authored-by: <name> <email>" trailers that name an AI coding tool: the whole name is a tool's, or the e-mail
# is at a tool maker's domain, or the name or e-mail is a bot account's.
_TRAILER = re.compile(r"^[ \t]*co-authored-by:[ \t]*(.+?)[ \t]*$", re.I | re.M)
AI_TOOL_NAME = re.compile(
    r"claude(?:[ -](?:code|opus|sonnet|haiku|fable|mythos|\d)[\w .-]*)?"
    r"|(?:openai[ -])?codex(?:[ -][\w .-]*)?|chatgpt[\w .-]*|gpt-?\d[\w .-]*"
    r"|gemini(?:[ -][\w .-]*)?|google-labs-jules|jules"
    r"|(?:github[ -])?copilot(?:[ -][\w .-]*)?|cursor(?:[ -]?agent)?|devin(?:[ -]ai)?"
    r"|aider(?:[ -][\w .-]*)?|windsurf|cascade|kiro|amazon q(?: developer)?|opencode|junie|amp"
    r"|qwen[\w .-]*|deepseek[\w .-]*", re.I)
AI_TOOL_DOMAINS = frozenset({"anthropic.com", "openai.com", "cursor.com", "cursor.sh", "cognition.ai", "devin.ai",
                             "aider.chat", "codeium.com", "windsurf.com", "ampcode.com", "kiro.dev", "opencode.ai"})

CHANGED = frozenset({"Modified", "Deleted", "Renamed-Modified", "Renamed-Only"})   # notebook 07's change_category
ID_COLUMNS = ["Comment_URL", "comment_id", "Source", "action", "repo", "pr_number", "login", "Original_Commit_id",
              "Diff_path", "New_path", "change_category"]
FIX_COLUMNS = ID_COLUMNS + [
    "fix_author", "fix_author_rule", "fix_author_detail", "unknown_reason", "fix_author_ai_as_bot", "human_commits",
    "bot_commits", "unknown_commits", "no_account_commits", "no_account_people",
    "human_commits_ai_trailer", "ai_coauthor_trailer", "ai_coauthors", "human_logins", "bot_logins",
    "bot_is_reviewing_action", "bot_commit_dates", "merge_commit_touched_file", "touching_commits", "commits_after",
    "rewritten_commits", "pr_commits", "pr_commits_capped", "path_at_merge", "mismatch",
    "bot_fix_trigger", "bot_fix_events", "bot_fix_run_ids", "bot_fix_run_actors", "bot_fix_in_action_run"]
RULE_REVIEWED = "after reviewed commit"
RULE_DATE = "by date"
NO_ACCOUNT_PERSON = "person, no GitHub account"


# --------------------------------------------------------------------------------------------------------------------
# Comments

def load_comments(path) -> pd.DataFrame:
    """Notebook 07's data/rq2_comments.csv.gz without the long text columns."""
    cols = ID_COLUMNS + ["cap_order", "author", "attribution", "created_at", "merged_at", "Merge_Commit_id"]
    d = pd.read_csv(path, usecols=lambda c: c in cols,
                    dtype={"Comment_URL": str, "repo": str, "action": str, "Source": str, "login": str,
                           "Original_Commit_id": str, "Diff_path": str, "New_path": str})
    missing = [c for c in cols if c not in d.columns]
    if missing:
        raise ValueError(f"{path} lacks the columns {missing}; was it written by notebook 07?")
    d["New_path"] = d["New_path"].fillna("")
    d["pr_number"] = d["pr_number"].astype(int)
    return d


def drop_excluded(df: pd.DataFrame, excluded: pd.DataFrame) -> pd.DataFrame:
    return df[~df["Comment_URL"].isin(set(excluded["Comment_URL"]))].reset_index(drop=True)


def pr_keys(comments: pd.DataFrame) -> List[Tuple[str, int]]:
    """Each PR once, in notebook 06's order within each Action."""
    d = comments.sort_values(["action", "cap_order"], kind="mergesort")
    return list(dict.fromkeys(zip(d["repo"], d["pr_number"].astype(int))))


def pilot_keys(comments: pd.DataFrame, per_action: int = 3) -> List[Tuple[str, int]]:
    """The first `per_action` PRs of each Action, in notebook 06's order."""
    d = (comments.sort_values(["action", "cap_order"], kind="mergesort").drop_duplicates(["repo", "pr_number"])
         .groupby("action", sort=False).head(per_action))
    return list(zip(d["repo"], d["pr_number"].astype(int)))


# --------------------------------------------------------------------------------------------------------------------
# GitHub, cached

def _account(a: Optional[dict]) -> Optional[dict]:
    if not a or not a.get("login"):
        return None
    return {"login": a.get("login"), "type": a.get("type")}


def _person(p: Optional[dict]) -> dict:
    p = p or {}
    return {"name": p.get("name"), "email": p.get("email"), "date": p.get("date")}


def trim_commit(c: dict) -> dict:
    """The fields of a commit (from either endpoint) that this module uses."""
    git = c.get("commit") or {}
    return {"sha": c.get("sha"), "parents": [p.get("sha") for p in c.get("parents") or []],
            "author": _account(c.get("author")), "committer": _account(c.get("committer")),
            "git_author": _person(git.get("author")), "git_committer": _person(git.get("committer")),
            "message": git.get("message") or ""}


def _trim_file(f: dict) -> dict:
    return {"filename": f.get("filename"), "previous_filename": f.get("previous_filename"),
            "status": f.get("status")}


class FixData:
    """The API calls of notebook 07c, each answer cached under cache_dir/<owner>/<repo>/."""

    def __init__(self, client: Optional[GitHubSearch], cache_dir):
        self.client = client          # None: the cache only (plan)
        self.cache = rc.Cache(cache_dir)

    def pr_path(self, repo: str, number: int) -> Path:
        return self.cache.path(repo, "pulls", f"{int(number)}_commits.json.gz")

    def commit_path(self, repo: str, sha: str) -> Path:
        return self.cache.path(repo, "commits", f"{sha}.json.gz")

    def pr_commits(self, repo: str, number: int) -> dict:
        """{"status": "ok", "commits": [...], "capped": bool} in the PR's order, or {"status": "unavailable"}."""
        path = self.pr_path(repo, number)
        rec = self.cache.get(path)
        if rec is not None:
            return rec
        commits, page = [], 1
        try:
            while True:
                batch = self.client.rest(f"/repos/{repo}/pulls/{int(number)}/commits",
                                         {"per_page": PER_PAGE, "page": page})
                commits += [trim_commit(c) for c in batch]
                if len(batch) < PER_PAGE or len(commits) >= PR_COMMITS_CAP:
                    break
                page += 1
            rec = {"status": "ok", "commits": commits, "capped": len(commits) >= PR_COMMITS_CAP}
        except GitHubSearchError as e:
            if not rc._permanent(e):
                raise
            rec = {"status": "unavailable", "error": f"HTTP {e.status}", "commits": [], "capped": False}
        self.cache.put(path, rec)
        return rec

    def commit(self, repo: str, sha: str) -> dict:
        """A commit with all its changed files (pages of PER_PAGE, up to GitHub's 3,000), or
        {"status": "unavailable"}. `files_complete` is False if GitHub's limit cut the list."""
        path = self.commit_path(repo, sha)
        rec = self.cache.get(path)
        if rec is not None:
            return rec
        try:
            files, seen, page, complete = [], set(), 1, True
            while True:
                data = self.client.rest(f"/repos/{repo}/commits/{sha}", {"per_page": PER_PAGE, "page": page})
                if page == 1:
                    rec = trim_commit(data)
                batch = data.get("files") or []
                new = [f for f in batch if (f.get("filename"), f.get("previous_filename")) not in seen]
                seen.update((f.get("filename"), f.get("previous_filename")) for f in new)
                files += [_trim_file(f) for f in new]
                # A full page may have more after it. A page with nothing new means GitHub ignored the paging.
                if len(batch) < PER_PAGE or not new:
                    break
                if page >= MAX_FILE_PAGES:
                    complete = False
                    break
                page += 1
            rec.update(status="ok", files=files, files_complete=complete)
        except GitHubSearchError as e:
            if not rc._permanent(e):
                raise
            rec = {"status": "unavailable", "error": f"HTTP {e.status}", "sha": sha}
        self.cache.put(path, rec)
        return rec


def commits_after_review(pr: dict, reviewed: Iterable[str]) -> List[str]:
    """The SHAs that follow the earliest of `reviewed` in the PR's order (none if no reviewed commit is listed)."""
    shas = [c["sha"] for c in pr.get("commits") or []]
    pos = {s: i for i, s in enumerate(shas)}
    found = [pos[s] for s in set(reviewed) if s in pos]
    return shas[min(found) + 1:] if found else []


def _author_time(commit: dict):
    return rc.parse_time((commit.get("git_author") or {}).get("date"))


def _committer_time(commit: dict):
    return rc.parse_time((commit.get("git_committer") or {}).get("date"))


def commits_by_date(commits: Sequence[dict], t) -> Tuple[List[str], int, int]:
    """The "by date" rule: (the SHAs authored after time t, in the PR's order; how many commits have no author date;
    how many were authored before t but committed after it, i.e. rebased or amended, and are not taken)."""
    after, undated, rewritten = [], 0, 0
    for c in commits:
        a = _author_time(c)
        if a is None:
            undated += 1
        elif a > t:
            after.append(c["sha"])
        else:
            committed = _committer_time(c)
            rewritten += bool(committed is not None and committed > t)
    return after, undated, rewritten


def _comment_times(comments: pd.DataFrame) -> Dict[Tuple[str, int], List[Tuple[str, Optional[str]]]]:
    """{(repo, number): [(reviewed commit, comment time), ...]}."""
    out: Dict[Tuple[str, int], List[Tuple[str, Optional[str]]]] = {}
    for repo, n, sha, t in zip(comments["repo"], comments["pr_number"].astype(int), comments["Original_Commit_id"],
                               comments["created_at"]):
        out.setdefault((repo, n), []).append((sha, t))
    return out


def commits_needed(pr: dict, reviewed_times: Sequence[Tuple[str, Optional[str]]]) -> List[str]:
    """The commits whose details classify needs, in the PR's order: those after the earliest reviewed commit that
    GitHub lists, and for comments whose reviewed commit it doesn't list, those authored after the earliest such
    comment ("by date"). None if the commit list is unavailable; a PR with 250 commits or more gets no "by date"."""
    if pr.get("status") != "ok":
        return []
    commits = pr.get("commits") or []
    listed = {c["sha"] for c in commits}
    need = set(commits_after_review(pr, [sha for sha, _ in reviewed_times]))
    lost = [rc.parse_time(t) for sha, t in reviewed_times if sha not in listed]
    lost = [t for t in lost if t is not None]
    if lost and not pr.get("capped"):
        need.update(commits_by_date(commits, min(lost))[0])
    return [c["sha"] for c in commits if c["sha"] in need]


def plan(data: FixData, comments: pd.DataFrame, keys: Optional[Sequence[Tuple[str, int]]] = None) -> pd.DataFrame:
    """Without calling GitHub: per PR, whether its commit list is cached, and how many of the commit details classify
    needs are not cached yet. Each costs one API call, or more for a commit that changed over 100 files. A PR whose
    list is not cached costs at least one call more, and its details can't be counted yet."""
    keys = list(keys) if keys is not None else pr_keys(comments)
    times = _comment_times(comments)
    rows = []
    for repo, number in keys:
        pr = data.cache.get(data.pr_path(repo, number))
        row = {"repo": repo, "pr_number": number, "list cached": pr is not None}
        if pr is not None:
            needed = commits_needed(pr, times.get((repo, number), []))
            row["commits needed"] = len(needed)
            row["to fetch"] = sum(not data.commit_path(repo, sha).exists() for sha in needed)
        rows.append(row)
    return pd.DataFrame(rows, columns=["repo", "pr_number", "list cached", "commits needed", "to fetch"])


def plan_summary(p: pd.DataFrame) -> pd.Series:
    lists = int((~p["list cached"]).sum())
    fetch_n = int(p["to fetch"].fillna(0).sum())
    return pd.Series({"PRs": len(p), "PRs whose commit list is not cached": lists,
                      "commit details needed": int(p["commits needed"].fillna(0).sum()),
                      "commit details to fetch": fetch_n,
                      "API calls (at least)": lists + fetch_n,
                      "minutes (at least)": round((lists + fetch_n) * SECONDS_PER_CALL / 60, 1)})


def fetch(data: FixData, comments: pd.DataFrame, keys: Optional[Sequence[Tuple[str, int]]] = None,
          log: Callable = print, progress_every: int = 25) -> Dict[Tuple[str, int], dict]:
    """For each PR: its commit list and the details of the commits its comments need (commits_needed).
    Returns {(repo, number): {"pr": ..., "commits": {sha: ...}}}. Cached, so a rerun after an interruption resumes."""
    keys = list(keys) if keys is not None else pr_keys(comments)
    times = _comment_times(comments)
    out, details = {}, 0
    start, calls0 = time.monotonic(), data.client.api_calls
    for i, (repo, number) in enumerate(keys, 1):
        pr = data.pr_commits(repo, number)
        later = commits_needed(pr, times.get((repo, number), []))
        out[(repo, number)] = {"pr": pr, "commits": {sha: data.commit(repo, sha) for sha in later}}
        details += len(later)
        if i % progress_every == 0 or i == len(keys):
            calls = data.client.api_calls - calls0
            left = (len(keys) - i) * calls / i * SECONDS_PER_CALL / 3600
            log(f"    {i:,}/{len(keys):,} PRs, {details:,} commits, {calls:,} API calls, "
                f"{(time.monotonic() - start) / 60:.1f} min" + (f", ~{left:.1f} h left" if i < len(keys) else ""))
    return out


def projection(pilot: Sequence[Tuple[str, int]], all_keys: Sequence[Tuple[str, int]], api_calls: int,
               seconds: float, records: Dict[Tuple[str, int], dict]) -> pd.Series:
    """The pilot's API calls per PR, scaled to the PRs still to do. Calls are paced at SECONDS_PER_CALL, so the
    hours are a floor (they ignore other use of the token's 5,000 calls an hour)."""
    done = len(pilot)
    per_pr = api_calls / done if done else math.nan
    left = len([k for k in all_keys if k not in set(pilot)])
    commits = [len(records[k]["pr"].get("commits") or []) for k in pilot if k in records]
    after = [len(records[k]["commits"]) for k in pilot if k in records]
    return pd.Series({"pilot PRs": done, "pilot API calls": api_calls, "pilot minutes": round(seconds / 60, 1),
                      "commits per PR (median)": float(pd.Series(commits).median()) if commits else math.nan,
                      "commits after the first review per PR (mean)": round(float(pd.Series(after).mean()), 1)
                      if after else math.nan,
                      "API calls per PR": round(per_pr, 1), "PRs left": left,
                      "API calls left (estimate)": round(per_pr * left),
                      "hours left (estimate)": round(per_pr * left * SECONDS_PER_CALL / 3600, 2)})


# --------------------------------------------------------------------------------------------------------------------
# Who wrote a commit

def account_kind(login: str, user_type: Optional[str]) -> str:
    low = str(login).lower()
    return "bot" if user_type == "Bot" or low.endswith("[bot]") or low in KNOWN_BOTS else "human"


def bot_or_tool(name: Optional[str], email: Optional[str]) -> bool:
    """A git identity (name, e-mail) that is a known bot's or an AI tool's: "[bot]" in either; the name, or the
    login in a GitHub no-reply address (<id>+<login>@users.noreply.github.com), is a known bot with or without
    "[bot]" (git config user.name "github-actions"); the name is an AI tool's (AI_TOOL_NAME); or the e-mail is at an
    AI tool maker's domain (AI_TOOL_DOMAINS)."""
    name_l, email_l = str(name or "").strip().lower(), str(email or "").strip().lower()
    local, _, domain = email_l.partition("@")
    login = local.split("+", 1)[-1] if domain == "users.noreply.github.com" else ""
    if "[bot]" in name_l or "[bot]" in email_l:
        return True
    for who in (name_l, login):
        if who and (who in KNOWN_BOTS or f"{who}[bot]" in KNOWN_BOTS):
            return True
    return bool(name_l and AI_TOOL_NAME.fullmatch(name_l)) or domain in AI_TOOL_DOMAINS


def commit_account(rec: dict) -> Tuple[str, str, str]:
    """(kind: "human" | "bot" | "unknown", who, basis: "author" | "committer" | "no account" | "").

    The GitHub account of the commit's author, else of its committer (not web-flow). Without either, the commit is
    a person's ("no account", who = the git author's name), unless the git author's or committer's identity is a bot's
    or an AI tool's (bot_or_tool). With no name and no e-mail at all, the author is unknown."""
    author = rec.get("author")
    if author and author.get("login"):
        return account_kind(author["login"], author.get("type")), author["login"], "author"
    committer = rec.get("committer")
    if committer and committer.get("login") and committer["login"].lower() != WEB_FLOW:
        return account_kind(committer["login"], committer.get("type")), committer["login"], "committer"
    ga, gc = rec.get("git_author") or {}, rec.get("git_committer") or {}
    for p in (ga, gc):
        if bot_or_tool(p.get("name"), p.get("email")):
            return "bot", str(p.get("name") or p.get("email")), "no account"
    who = str(ga.get("name") or "").strip()
    if who or str(ga.get("email") or "").strip():
        return "human", who or "(no name)", "no account"
    return "unknown", "", ""


def ai_coauthors(message: Optional[str]) -> List[str]:
    """The "Co-authored-by:" trailers of a commit message that name an AI coding tool or a bot."""
    out = []
    for m in _TRAILER.finditer(message or ""):
        name, _, email = m.group(1).partition("<")
        name, email = name.strip(), email.rstrip(">").strip().lower()
        domain = email.rsplit("@", 1)[-1] if "@" in email else ""
        if (AI_TOOL_NAME.fullmatch(name) or domain in AI_TOOL_DOMAINS or "[bot]" in name.lower()
                or "[bot]" in email):
            out.append(name or email)
    return out


def touches(files: Sequence[dict], path: str) -> Tuple[bool, str]:
    """(did the commit change `path`?, the file's path after the commit): renames are followed."""
    for f in files:
        if f.get("previous_filename") == path and f.get("filename") != path:
            return True, f.get("filename")
    for f in files:
        if f.get("filename") == path:
            return True, path
    return False, path


def fix_author_of(human: int, bot: int, unknown: int) -> str:
    if human and bot:
        return "both"
    if human:
        return "human"
    if bot and not unknown:
        return "bot"
    if bot or unknown:
        return "unknown"
    return "none"


def is_reviewing_bot(login: str, comment_login: Optional[str], action: str) -> bool:
    """The fixing bot is the Action that wrote the comment: the Action's own account (claude[bot] for Claude), or
    the very account that posted the comment. github-actions[bot] is shared by every workflow in a repository, so
    for it this only says the account is the same (bot_fix_in_action_run adds the timing)."""
    low = str(login).lower()
    own = {b.lower() for b in rc.ACTION_BOTS.get(action, ())} - {"github-actions[bot]"}
    return low in own or (bool(comment_login) and low == str(comment_login).lower())


# --------------------------------------------------------------------------------------------------------------------
# One comment

def classify(c: dict, record: Optional[dict]) -> dict:
    """One output row (FIX_COLUMNS, without the run columns) for comment `c`, from its PR's `record` (see fetch)."""
    row = {k: c.get(k) for k in ID_COLUMNS}
    row.update(fix_author="unknown", fix_author_rule="", fix_author_detail="", unknown_reason="",
               fix_author_ai_as_bot="unknown", human_commits=0, bot_commits=0, unknown_commits=0,
               no_account_commits=0, no_account_people="", human_commits_ai_trailer=0, ai_coauthor_trailer=False,
               ai_coauthors="", human_logins="", bot_logins="", bot_is_reviewing_action=None, bot_commit_dates="",
               merge_commit_touched_file=False, touching_commits="", commits_after=None, rewritten_commits=None,
               pr_commits=None, pr_commits_capped=None, path_at_merge="", mismatch="")
    pr = (record or {}).get("pr")
    if pr is None:
        row["unknown_reason"] = "PR not fetched"
        return row
    if pr.get("status") != "ok":
        row["unknown_reason"] = f"PR commits unavailable ({pr.get('error', 'API error')})"
        return row
    shas = [x["sha"] for x in pr["commits"]]
    row["pr_commits"], row["pr_commits_capped"] = len(shas), bool(pr.get("capped"))
    undated = 0
    if c["Original_Commit_id"] in shas:
        row["fix_author_rule"] = RULE_REVIEWED
        after = shas[shas.index(c["Original_Commit_id"]) + 1:]
    elif pr.get("capped"):
        row["unknown_reason"] = "reviewed commit not among the 250 commits GitHub lists"
        return row
    else:
        row["fix_author_rule"] = RULE_DATE
        t = rc.parse_time(c.get("created_at"))
        if t is None:
            row["unknown_reason"] = "reviewed commit not in the PR's commits, and the comment has no time"
            return row
        after, undated, row["rewritten_commits"] = commits_by_date(pr["commits"], t)
    row["commits_after"] = len(after)

    path = c["Diff_path"]
    counts = {"human": 0, "bot": 0, "unknown": 0}
    human_ai, coauthors, humans, people, bots, bot_dates, touching = 0, [], set(), set(), set(), [], []
    missing, cut, no_account, person_no_account = 0, 0, 0, 0
    for sha in after:
        d = record["commits"].get(sha)
        if d is None or d.get("status") != "ok":
            missing += 1
            continue
        hit, path = touches(d["files"], path)
        if not hit:
            cut += not d.get("files_complete", True)
            continue
        if len(d.get("parents") or []) >= 2:
            row["merge_commit_touched_file"] = True
            continue
        kind, who, basis = commit_account(d)
        ai = ai_coauthors(d.get("message"))
        counts[kind] += 1
        touching.append(sha[:10])
        coauthors += ai
        no_account += basis == "no account"
        if kind == "human":
            human_ai += bool(ai)
            if basis == "no account":
                people.add(who)
                person_no_account += 1
            else:
                humans.add(who)
        elif kind == "bot":
            bots.add(who)
            bot_dates.append(d["git_committer"].get("date") or d["git_author"].get("date") or "")
    row.update(human_commits=counts["human"], bot_commits=counts["bot"], unknown_commits=counts["unknown"],
               no_account_commits=no_account, no_account_people="; ".join(sorted(people)),
               human_commits_ai_trailer=human_ai, ai_coauthor_trailer=bool(coauthors),
               ai_coauthors="; ".join(sorted(set(coauthors))), human_logins="; ".join(sorted(humans)),
               bot_logins="; ".join(sorted(bots)), bot_commit_dates="; ".join(bot_dates),
               touching_commits="; ".join(touching), path_at_merge=path)
    if bots and c.get("Source") != HUMAN:
        row["bot_is_reviewing_action"] = any(is_reviewing_bot(b, c.get("login"), c.get("action")) for b in bots)

    if missing:
        row["unknown_reason"] = f"details of {missing} later commit(s) unavailable"
    elif cut:
        row["unknown_reason"] = "a later commit changed more files than GitHub lists (3,000)"
    elif pr.get("capped"):
        row["unknown_reason"] = "the PR has 250 or more commits; GitHub lists only 250"
    elif undated:
        row["unknown_reason"] = f"{undated} of the PR's commits have no author date"
    else:
        row["fix_author"] = fix_author_of(counts["human"], counts["bot"], counts["unknown"])
        row["fix_author_ai_as_bot"] = fix_author_of(counts["human"] - human_ai, counts["bot"] + human_ai,
                                                    counts["unknown"])
        if row["fix_author"] in ("human", "both") and person_no_account == counts["human"]:
            row["fix_author_detail"] = NO_ACCOUNT_PERSON
        if row["fix_author"] == "unknown":
            row["unknown_reason"] = f"{counts['unknown']} commit(s) with no GitHub account, name or e-mail"
        changed = c.get("change_category") in CHANGED
        if changed and row["fix_author"] == "none":
            row["mismatch"] = ("07 found a change, but no commit after the review touched the file"
                               + (" (a merge commit did)" if row["merge_commit_touched_file"] else ""))
        elif not changed and row["fix_author"] not in ("none", "unknown"):
            row["mismatch"] = "commits touched the file, but 07 found no change (changed back?)"
    return row


def classify_all(comments: pd.DataFrame, records: Dict[Tuple[str, int], dict]) -> pd.DataFrame:
    rows = [classify(c, records.get((c["repo"], int(c["pr_number"]))))
            for c in comments.to_dict(orient="records")]
    return pd.DataFrame(rows).reindex(columns=FIX_COLUMNS)


# --------------------------------------------------------------------------------------------------------------------
# The Action's run behind a bot's commit (notebook 04's runs; no API calls)

def load_runs(runs_csv, comments: pd.DataFrame, chunksize: int = 250_000) -> pd.DataFrame:
    """Notebook 04's runs of the comments' PRs. The file has over 5 million rows: it is read in chunks, a few columns
    at a time, and only these repositories' rows are kept."""
    keys = set(zip(comments["repo"].str.lower(), comments["pr_number"].astype(int)))
    repos = {r for r, _ in keys}
    cols = ["action", "repo", "workflow_path", "run_id", "event", "conclusion", "created_at", "actor", "pr_number"]
    parts = []
    for chunk in pd.read_csv(runs_csv, usecols=cols, chunksize=chunksize,
                             dtype={"repo": str, "action": str, "event": str, "actor": str, "pr_number": "Int64",
                                    "run_id": "Int64"}):
        chunk = chunk[chunk["repo"].str.lower().isin(repos) & chunk["pr_number"].notna()]
        hit = [k in keys for k in zip(chunk["repo"].str.lower(), chunk["pr_number"].astype(int))]
        parts.append(chunk[hit])
    runs = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=cols)
    runs = runs[runs["conclusion"].astype(str) != "skipped"].copy()
    runs["repo_l"] = runs["repo"].str.lower()
    runs["pr_number"] = runs["pr_number"].astype(int)
    runs["t"] = runs["created_at"].map(rc.parse_time)
    return runs.sort_values("t").reset_index(drop=True)


def fix_trigger(event: Optional[str]) -> str:
    if event in MANUAL_FIX_EVENTS:
        return "manual"
    if event in AUTO_FIX_EVENTS:
        return "auto"
    return "unknown"


def add_bot_fix_triggers(fixes: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    """For comments with bot commits: the run of the PR's Action whose time covers each bot commit (it started at
    most RUN_WINDOW before the commit, or RUN_SLACK_BEFORE after; the latest such run), and its event.
    bot_fix_trigger: "manual" if any of those runs was started by a person's comment, review or dispatch, else
    "auto" if any was started by the PR opening or updating, else "unknown" (no such run, or another event)."""
    out = fixes.copy()
    by_pr = {k: d for k, d in runs.groupby(["action", "repo_l", "pr_number"])}
    cols = {"bot_fix_trigger": [], "bot_fix_events": [], "bot_fix_run_ids": [], "bot_fix_run_actors": [],
            "bot_fix_in_action_run": []}
    for r in out.itertuples(index=False):
        dates = [rc.parse_time(s) for s in str(r.bot_commit_dates or "").split("; ") if s and s != "nan"]
        if not dates:
            for k, v in cols.items():
                v.append(None if k == "bot_fix_in_action_run" else "")
            continue
        d = by_pr.get((r.action, str(r.repo).lower(), int(r.pr_number)))
        found = []
        for t in dates:
            if d is None or t is None:
                continue
            hit = d[(d["t"] <= t + rc.RUN_SLACK_BEFORE) & (d["t"] >= t - rc.RUN_WINDOW)]
            if len(hit):
                found.append(hit.iloc[-1])
        triggers = {fix_trigger(f["event"]) for f in found}
        cols["bot_fix_trigger"].append("manual" if "manual" in triggers else "auto" if "auto" in triggers
                                       else "unknown")
        cols["bot_fix_events"].append("; ".join(sorted({str(f["event"]) for f in found})))
        cols["bot_fix_run_ids"].append("; ".join(dict.fromkeys(str(f["run_id"]) for f in found)))
        cols["bot_fix_run_actors"].append("; ".join(sorted({str(f["actor"]) for f in found})))
        cols["bot_fix_in_action_run"].append(bool(found))
    for k, v in cols.items():
        out[k] = v
    return out.reindex(columns=FIX_COLUMNS)


# --------------------------------------------------------------------------------------------------------------------
# Checks

def summary(fixes: pd.DataFrame) -> pd.DataFrame:
    t = pd.crosstab(fixes["Source"], fixes["fix_author"], margins=True, margins_name="all")
    return t.reindex(columns=[c for c in ["human", "both", "bot", "none", "unknown", "all"] if c in t.columns],
                     fill_value=0)


def by_change(fixes: pd.DataFrame) -> pd.DataFrame:
    """Notebook 07's change category against the fix author (mismatches are off the diagonal)."""
    side = fixes["Source"].where(fixes["Source"] == HUMAN, "Actions")
    return pd.crosstab([side, fixes["change_category"]], fixes["fix_author"])


def _reason(s: pd.Series) -> pd.Series:
    return (s.fillna("").str.replace(r"^\d+ (commit|of the PR)", r"n \1", regex=True)
            .str.replace(r"details of \d+", "details of n", regex=True))


def reasons(fixes: pd.DataFrame) -> pd.DataFrame:
    """Why fix authors are still unknown, per source."""
    u = fixes[fixes["unknown_reason"].fillna("") != ""]
    return (u.assign(reason=_reason(u["unknown_reason"])).groupby(["Source", "reason"]).size().rename("comments")
            .reset_index())


def by_rule(fixes: pd.DataFrame) -> pd.DataFrame:
    """fix_author by source and by the rule that picked the commits after the comment."""
    rule = fixes["fix_author_rule"].fillna("").replace("", "(none)")
    t = pd.crosstab([fixes["Source"], rule.rename("rule")], fixes["fix_author"])
    return t.reindex(columns=[c for c in ["human", "both", "bot", "none", "unknown"] if c in t.columns], fill_value=0)


def no_account_table(fixes: pd.DataFrame) -> pd.DataFrame:
    """The git author names of commits without a GitHub account that were counted as people, with the comments they
    touched. Check that none is really a bot or a tool."""
    p = fixes[fixes["no_account_people"].fillna("") != ""].assign(
        person=lambda d: d["no_account_people"].str.split("; ")).explode("person")
    return (p.groupby("person").agg(comments=("Comment_URL", "size"), sources=("Source", lambda s: "; ".join(
        sorted(set(s))))).sort_values("comments", ascending=False).reset_index())


def bot_logins_table(fixes: pd.DataFrame) -> pd.DataFrame:
    b = fixes[fixes["bot_logins"].fillna("") != ""].assign(bot=lambda d: d["bot_logins"].str.split("; ")).explode("bot")
    return (b.groupby(["Source", "bot"]).agg(comments=("Comment_URL", "size"),
                                              reviewing_action=("bot_is_reviewing_action", lambda s: int(s.fillna(False).sum())))
            .reset_index().sort_values(["Source", "comments"], ascending=[True, False]).reset_index(drop=True))


def human_logins_with_bot(fixes: pd.DataFrame) -> pd.DataFrame:
    """Commit authors counted as people whose login contains "bot" (not Bot accounts, not in KNOWN_BOTS). The
    paper's filter for human *comments* drops such logins; check whether any is really a bot."""
    h = fixes[fixes["human_logins"].fillna("") != ""].assign(person=lambda d: d["human_logins"].str.split("; "))
    h = h.explode("person")
    h = h[h["person"].str.lower().str.contains("bot")]
    return h.groupby("person").size().rename("comments").reset_index()


def record(settings: dict, inputs: Dict[str, Path], fixes: pd.DataFrame, records: Dict[Tuple[str, int], dict],
           api_calls: int, code: dict) -> dict:
    prs = [r["pr"] for r in records.values()]
    return {
        "settings": settings,
        "code": code,
        "inputs": {k: {"path": str(p), "sha256": rc.sha256_file(p)} for k, p in inputs.items()},
        "comments": int(len(fixes)),
        "prs": len(records),
        "prs_unavailable": sum(p.get("status") != "ok" for p in prs),
        "prs_with_250_commits_or_more": sum(bool(p.get("capped")) for p in prs),
        "commit_details": sum(len(r["commits"]) for r in records.values()),
        "fix_author": {s: d["fix_author"].value_counts().to_dict() for s, d in fixes.groupby("Source")},
        "fix_author_rule": {s: d["fix_author_rule"].fillna("").replace("", "(none)").value_counts().to_dict()
                            for s, d in fixes.groupby("Source")},
        "fix_author_by_date": {s: d.loc[d["fix_author_rule"] == RULE_DATE, "fix_author"].value_counts().to_dict()
                               for s, d in fixes.groupby("Source")},
        "person_no_github_account": {s: int((d["fix_author_detail"] == NO_ACCOUNT_PERSON).sum())
                                     for s, d in fixes.groupby("Source")},
        "comments_with_rewritten_commits_by_date": int((fixes["rewritten_commits"].fillna(0) > 0).sum()),
        "still_unknown": {s: {"comments": int(len(d)), "unknown": int((d["fix_author"] == "unknown").sum()),
                              "unknown %": round(100 * float((d["fix_author"] == "unknown").mean()), 1) if len(d)
                              else None,
                              "reasons": _reason(d.loc[d["fix_author"] == "unknown", "unknown_reason"])
                              .value_counts().to_dict()}
                          for s, d in fixes.groupby("Source")},
        "unknown_reasons": fixes.loc[fixes["unknown_reason"] != "", "unknown_reason"].value_counts().to_dict(),
        "mismatches": fixes.loc[fixes["mismatch"] != "", "mismatch"].value_counts().to_dict(),
        "bot_fix_trigger": fixes.loc[fixes["bot_fix_trigger"].fillna("") != "", "bot_fix_trigger"].value_counts()
        .to_dict(),
        "api_calls_this_session": api_calls,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
    }


def code_commit(repo_root) -> dict:
    """The repository's commit, and whether notebooks/ has changes not committed yet."""
    def git(*args):
        try:
            return subprocess.run(["git", "-C", str(repo_root), *args], stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, universal_newlines=True, timeout=30).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""
    return {"commit": git("rev-parse", "HEAD"), "notebooks_changed": bool(git("status", "--porcelain", "--",
                                                                             "notebooks"))}


# --------------------------------------------------------------------------------------------------------------------
# RQ2 tables with the fix authors (notebook 07b's tables, from rq2_judge's functions)

VARIANTS = ("main", "(a) both counted as bot", "(b) AI co-author trailer counted as bot")
FIX_BUCKETS = [("by a person", ("human", "both")), ("bots only", ("bot",)), ("fix author unknown", ("unknown",)),
               ("no commit touched the file", ("none",))]


def load_labels(path) -> pd.DataFrame:
    """Notebook 07b's rq2_labels_<judge>.csv: notebook 07's comment columns and each comment's label."""
    d = pd.read_csv(path, dtype={"Comment_URL": str, "repo": str, "action": str, "Source": str, "label": str})
    missing = [c for c in ("Comment_URL", "Source", "action", "repo", "pr_number", "label") if c not in d.columns]
    if missing:
        raise ValueError(f"{path} lacks the columns {missing}; is it notebook 07b's rq2_labels_<judge>.csv?")
    d["label"] = d["label"].fillna("")
    return d


def with_fix_authors(labelled: pd.DataFrame, fixes: pd.DataFrame) -> pd.DataFrame:
    """The labelled comments with their fix author. Comments missing from `fixes` count as "unknown"."""
    cols = ["fix_author", "fix_author_ai_as_bot", "bot_is_reviewing_action", "bot_fix_trigger"]
    d = labelled.drop(columns=[c for c in cols if c in labelled.columns]).merge(
        fixes[["Comment_URL"] + cols], on="Comment_URL", how="left")
    d["fix_record"] = d["fix_author"].notna()
    d["fix_author"] = d["fix_author"].fillna("unknown")
    d["fix_author_ai_as_bot"] = d["fix_author_ai_as_bot"].fillna("unknown")
    return d


def variant_fix_author(d: pd.DataFrame, variant: str) -> pd.Series:
    if variant == "main":
        return d["fix_author"]
    if variant == VARIANTS[1]:
        return d["fix_author"].replace({"both": "bot"})
    if variant == VARIANTS[2]:
        return d["fix_author_ai_as_bot"]
    raise ValueError(f"variant is one of {VARIANTS}")


def _pct(x: float) -> float:
    return round(100 * x, 1) if not (isinstance(x, float) and math.isnan(x)) else math.nan


def addressed_split(groups_: Dict[str, pd.DataFrame], variants: Sequence[str] = VARIANTS) -> pd.DataFrame:
    """Per group and variant: notebook 07b's addressed share, split by who made the change. Denominator: the group's
    comments with a usable label, as in 07b. Intervals as rq2_judge.share: Wilson on n / design effect (PRs as
    clusters)."""
    rows = {}
    for name, d in groups_.items():
        d = d[d["label"].isin(kj.VALID_LABELS)]
        cluster = d["repo"].str.lower() + "#" + d["pr_number"].astype(str)
        addressed = d["label"].isin(rj.ADDRESSED)
        valid = d["label"].isin(rj.VALID)
        for variant in variants:
            fa = variant_fix_author(d, variant)
            person = addressed & fa.isin(("human", "both"))
            bots = addressed & (fa == "bot")
            s = rj.share(person, cluster)
            sb = rj.share(bots, cluster)
            sv = rj.share(person[valid], cluster[valid])
            bd = d[bots]
            row = {"comments": s["n"], "PRs": s["PRs"], "addressed (judge)": int(addressed.sum()),
                   "addressed %": _pct(addressed.mean()) if len(d) else math.nan,
                   "by a person %": _pct(s["share"]), "by a person 95% CI": rj._ci(s),
                   "design effect": round(s["deff"], 2) if not math.isnan(s["deff"]) else math.nan,
                   "by a person, % of valid": _pct(sv["share"]), "of valid 95% CI": rj._ci(sv),
                   "bots only %": _pct(sb["share"]), "bots only 95% CI": rj._ci(sb)}
            for label, values in FIX_BUCKETS[2:]:
                row[f"{label} %"] = _pct((addressed & fa.isin(values)).mean()) if len(d) else math.nan
            for label, values in FIX_BUCKETS:
                row[f"n {label}"] = int((addressed & fa.isin(values)).sum())
            row["n bots only: the reviewing Action"] = int(bd["bot_is_reviewing_action"].fillna(False)
                                                           .astype(bool).sum())
            for trig in ("manual", "auto", "unknown"):
                row[f"n bots only: {trig} trigger"] = int((bd["bot_fix_trigger"].fillna("unknown")
                                                           .replace("", "unknown") == trig).sum())
            rows[(name, variant)] = row
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index = pd.MultiIndex.from_tuples(out.index, names=["group", "variant"])
    return out


def table_ix_split(groups_: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """rq2_judge.table_ix (labels in percent of a group's labelled comments) with "Valid, addressed" split by who
    made the change, then the paper's rows."""
    t = rj.table_ix(groups_)
    for label, values in FIX_BUCKETS:
        col = []
        for name, d in groups_.items():
            d = d[d["label"].isin(kj.VALID_LABELS)]
            hit = d["label"].isin(rj.ADDRESSED) & d["fix_author"].isin(values)
            col.append(round(100 * hit.mean(), 1) if len(d) else math.nan)
        t[f"Valid, addressed: {label}"] = col
    return pd.concat([t, rj.PAPER_TABLE_IX])


def before_after(before: Dict[str, pd.DataFrame], after: Dict[str, pd.DataFrame],
                 split: pd.DataFrame) -> pd.DataFrame:
    """07b's addressed shares (all comments) next to the shares after the exclusions and after the split."""
    b, a = rj.addressed_table(before), rj.addressed_table(after)
    main = split.xs("main", level="variant")
    out = pd.DataFrame({
        "comments (07b)": b["comments"], "addressed % (07b)": b["addressed %"],
        "95% CI (07b)": b["addressed 95% CI"],
        "comments after exclusions": a["comments"].reindex(b.index), "addressed % after exclusions":
            a["addressed %"].reindex(b.index), "95% CI after exclusions": a["addressed 95% CI"].reindex(b.index),
        "addressed by a person %": main["by a person %"].reindex(b.index),
        "by a person 95% CI": main["by a person 95% CI"].reindex(b.index),
        "bots only %": main["bots only %"].reindex(b.index),
        "fix author unknown %": main["fix author unknown %"].reindex(b.index),
        "no commit touched the file %": main["no commit touched the file %"].reindex(b.index)})
    out["comments after exclusions"] = out["comments after exclusions"].fillna(0).astype(int)
    return out


def fix_author_by_label(labelled: pd.DataFrame) -> pd.DataFrame:
    d = labelled[labelled["label"].isin(kj.VALID_LABELS)]
    side = d["Source"].where(d["Source"] == HUMAN, "Actions")
    t = pd.crosstab([side, d["label"].map(kj.LABEL_NAMES)], d["fix_author"])
    return t.reindex(columns=[c for c in ["human", "both", "bot", "none", "unknown"] if c in t.columns], fill_value=0)
