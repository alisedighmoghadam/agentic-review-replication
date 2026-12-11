"""Stratified random sample of the PRs the top-5 Actions ran on (notebook 06, for RQ2).

Sun et al. analysed every comment they found. Here there are far too many PRs for that, so RQ2 works on a sample:

* Frame: data/action_prs.csv from notebook 04 (one row per Action and PR), minus three exclusions (`build_frame`).
* Strata: the five Actions, with the same target for each, because RQ2 compares Actions with one another.
* Random order: inside each stratum the PRs are sorted by a key computed from SEED and the PR (`draw_key`). It works
  like shuffling, but gives the same order on any computer, with any pandas or numpy version, and adding or removing
  other PRs does not move a PR's place relative to the others.
* Repository cap: walking that order, a repository gives at most `repo_cap` PRs to a stratum, so a few very large
  repositories cannot take over an Action's sample.
* Notebook 07 checks PRs in this order (pilot PRs first) and stops when a stratum has enough usable comments. Because
  the order is random, the PRs it keeps are a random sample of the eligible PRs of that Action.
"""
import hashlib
import math
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

import pandas as pd

# How notebook 04 linked a run to its PR (action_runs.resolve_run). A PR stays in the frame if at least one of its runs
# was linked by one of these. Left out: "_ambiguous" links (several PRs matched; the newest was taken) and
# "title_closed_pr" (a comment on a PR that had already been closed).
RELIABLE_LINKS = frozenset({"run_pull_requests", "head_sha", "head_branch", "title"})

SAMPLE_COLUMNS = ["action_rank", "tool_name", "action", "repo", "pr_number", "pr_url", "draw_order", "repo_rank",
                  "within_cap", "cap_order", "pilot", "n_runs", "n_success", "first_run_at", "last_run_at", "events",
                  "match_methods", "repo_prs_total", "repo_stars", "repo_language", "draw_key"]


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_inputs(action_prs_csv, mature_csv) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not Path(action_prs_csv).exists():
        raise FileNotFoundError(f"{action_prs_csv} not found: run notebook 04 to the end (step 5) first")
    prs = pd.read_csv(action_prs_csv, dtype={"repo": str, "action": str, "match_methods": str, "events": str})
    mature = pd.read_csv(mature_csv)
    return prs, mature


def multi_action_repos(mature: pd.DataFrame) -> set:
    """Repositories that use more than one of the studied Actions. Sun et al. dropped these ("to ensure a unique
    mapping between repository, configuration file, and action"): their comments can't be told apart."""
    actions = mature[mature["tool_type"].str.lower().str.startswith("action")]
    per_repo = actions.groupby(actions["name_with_owner"].str.lower())["tool"].nunique()
    return set(per_repo[per_repo > 1].index)


def has_reliable_link(match_methods, reliable: Iterable[str] = RELIABLE_LINKS) -> bool:
    methods = str(match_methods).split(";") if isinstance(match_methods, str) else []
    return any(m in reliable for m in methods)


def build_frame(prs: pd.DataFrame, mature: pd.DataFrame, require_success: bool = True,
                reliable: Iterable[str] = RELIABLE_LINKS) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """The sampling frame and a log of what each exclusion removed, per Action."""
    reliable = frozenset(reliable)
    steps = [("all PRs the Action ran on (notebook 04)", None)]
    multi = multi_action_repos(mature)
    steps.append(("repository uses more than one of the five Actions (as Sun et al.)",
                  lambda d: ~d["repo"].str.lower().isin(multi)))
    steps.append(("PR linked to the runs only by an uncertain match",
                  lambda d: d["match_methods"].map(lambda m: has_reliable_link(m, reliable))))
    if require_success:
        steps.append(("the Action never finished successfully on the PR", lambda d: d["n_success"] > 0))

    frame = prs.copy()
    log = []
    for label, keep in steps:
        before = frame.groupby("action").size()
        if keep is not None:
            frame = frame[keep(frame)]
        after = frame.groupby("action").size().reindex(before.index, fill_value=0)
        for action in before.index:
            log.append({"step": label, "action": action, "removed": int(before[action] - after[action]),
                        "remaining": int(after[action])})
    log = pd.DataFrame(log)
    log = log.pivot_table(index="step", columns="action", values="remaining", sort=False)
    log["all"] = log.sum(axis=1)

    meta = (mature.assign(key=mature["name_with_owner"].str.lower())
            .drop_duplicates("key")[["key", "prs_total", "stars", "language"]]
            .rename(columns={"prs_total": "repo_prs_total", "stars": "repo_stars", "language": "repo_language"}))
    frame = frame.assign(key=frame["repo"].str.lower()).merge(meta, on="key", how="left").drop(columns="key")
    if frame[["repo", "pr_number", "action"]].duplicated().any():
        raise ValueError("a PR appears twice for the same Action")
    return frame.reset_index(drop=True), log.astype(int)


def draw_key(seed, action: str, repo: str, pr_number) -> str:
    """A PR's place in the random order: SHA-256 of the seed and the PR, as hex."""
    return hashlib.sha256(f"{seed}|{action}|{repo.lower()}|{int(pr_number)}".encode("utf-8")).hexdigest()


def order_sample(frame: pd.DataFrame, seed, repo_cap: Optional[int] = 10, pilot_per_stratum: int = 30) -> pd.DataFrame:
    """Every frame PR in its stratum's random order, with the cap and pilot marks notebook 07 needs.

    draw_order  1, 2, ... within the Action, in random order
    repo_rank   how many PRs of the same repository come at or before this one in that order
    within_cap  repo_rank <= repo_cap; only these PRs can enter the sample
    cap_order   1, 2, ... over the within-cap PRs of the Action: the order notebook 07 checks them in
    pilot       the first `pilot_per_stratum` within-cap PRs of each Action, checked first to measure yields
    """
    df = frame.copy()
    df["draw_key"] = [draw_key(seed, a, r, n) for a, r, n in zip(df["action"], df["repo"], df["pr_number"])]
    df = df.sort_values(["action_rank", "draw_key"]).reset_index(drop=True)
    df["draw_order"] = df.groupby("action").cumcount() + 1
    df["repo_rank"] = df.groupby(["action", df["repo"].str.lower()]).cumcount() + 1
    df["within_cap"] = True if repo_cap is None else df["repo_rank"] <= repo_cap
    df["cap_order"] = pd.NA
    capped = df["within_cap"]
    df.loc[capped, "cap_order"] = df[capped].groupby("action").cumcount() + 1
    df["cap_order"] = df["cap_order"].astype("Int64")
    df["pilot"] = capped & (df["cap_order"] <= pilot_per_stratum).fillna(False)
    return df[[c for c in SAMPLE_COLUMNS if c in df.columns]]


def strata_summary(sample: pd.DataFrame) -> pd.DataFrame:
    """Per Action: frame size N_h, repositories, how concentrated the PRs are, and what the cap leaves."""
    rows = []
    total = len(sample)
    for (rank, action), d in sample.groupby(["action_rank", "action"]):
        per_repo = d.groupby(d["repo"].str.lower()).size().sort_values(ascending=False)
        capped = d[d["within_cap"]]
        rows.append({"action_rank": rank, "action": action, "PRs (N_h)": len(d), "repos": len(per_repo),
                     "largest repo share": per_repo.iloc[0] / len(d), "top-10 repos share": per_repo.iloc[:10].sum() / len(d),
                     "PRs within cap": len(capped), "repos within cap": capped["repo"].str.lower().nunique(),
                     "pilot PRs": int(d["pilot"].sum()), "weight N_h/N": len(d) / total})
    return pd.DataFrame(rows).set_index(["action_rank", "action"])


def comments_needed(margin: float = 0.05, p: float = 0.5, confidence_z: float = 1.96, design_effect: float = 1.0) -> int:
    """Comments needed to estimate a share (e.g. 'addressed') within +/- margin at the given confidence.
    p = 0.5 is the worst case. design_effect > 1 allows for comments of the same PR being alike."""
    return math.ceil(confidence_z ** 2 * p * (1 - p) / margin ** 2 * design_effect)


def prs_to_check(target_comments: int, checked_prs: int, usable_comments: int, safety: float = 1.15) -> Optional[int]:
    """After the pilot: how many PRs of a stratum to check to reach `target_comments` usable comments, given that
    `checked_prs` pilot PRs gave `usable_comments`. None if the pilot found no usable comment."""
    if usable_comments <= 0 or checked_prs <= 0:
        return None
    return math.ceil(target_comments / (usable_comments / checked_prs) * safety)


def design_record(settings: Dict, inputs: Dict[str, Path], log: pd.DataFrame, summary: pd.DataFrame) -> dict:
    """Everything needed to redo or report the sample: settings, input checksums, exclusions, strata."""
    return {
        "settings": settings,
        "inputs": {name: {"path": str(path), "sha256": sha256_file(path)} for name, path in inputs.items()},
        "exclusions": log.reset_index().to_dict(orient="records"),
        "strata": summary.reset_index().to_dict(orient="records"),
    }
