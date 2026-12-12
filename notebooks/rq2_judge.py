"""RQ2 with an open-weight judge (notebook 07b).

Notebook 07 collected the sampled PRs' review comments and built the judge's input (data/rq2_comments.csv.gz). Here
Sun et al.'s two-stage judge labels them. It is their package's own pipeline (prompts 3.12 and 4.7, skip rules,
answer parsers) with the open-weight model that did best on their 150 hand-labelled comments in notebook 05b, served
by vLLM exactly as in 05b (llm_judge.py). The labels then give the paper's Table IX for each Action and for the
human comments on the same PRs.

The package goes through an input file one comment at a time. To keep vLLM busy, the comments are split into
`shards` files, by a hash of the comment's URL so that a comment always lands in the same file, and every file x run
gets its own thread, as 05b does with its three comment sets x five runs.
"""
import collections
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import pandas as pd

import kev_judge as kj
import llm_judge as lj

SHARD_PREFIX = "rq2_shard_"
# The judge's input columns; the same list as review_comments.JUDGE_COLUMNS (notebook 07).
JUDGE_COLUMNS = ["Comment_URL", "Review_Start_Line", "Review_End_Line", "Original_Commit_id", "Merge_Commit_id",
                 "Diff_path", "New_path", "Body", "Diff_hunk", "Change_Until_Merged", "Source"]
HUMAN = "Human"
UNUSABLE = "unusable"
ADDRESSED = ("2,1", "2,2")
VALID = ("2,-1", "2,0", "2,1", "2,2")

# Sun et al., Table IX: labels of their whole dataset (gpt-4.1 -> o3-mini), percent of each source's comments.
TABLE_IX_COLUMNS = ["comments", "None", "General", "Invalid", "Valid-Uncertain", "Valid-Unaddressed",
                    "Valid, not addressed", "Valid-Partially", "Valid-Fully", "Valid, addressed"]
PAPER_TABLE_IX = pd.DataFrame(
    [[2831, 15.7, 24.8, 40.4, 0.2, 55.2, 55.4, 3.7, 0.5, 4.2],
     [773, 1.6, 18.1, 19.7, 0.1, 79.3, 79.4, 0.8, 0.1, 0.9],
     [713, 15.4, 7.4, 22.9, 2.2, 55.7, 57.9, 4.2, 15.0, 19.2],
     [169, 3.6, 2.4, 5.9, 2.4, 85.2, 87.6, 0.6, 5.9, 6.5],
     [1166, 15.9, 3.7, 19.6, 4.2, 16.3, 20.5, 4.0, 56.0, 60.0]],
    index=["Sun et al.: anc95/ChatGPT-CodeReview (file level)", "Sun et al.: mattzcarey/code-review-gpt (file level)",
           "Sun et al.: coderabbitai/ai-pr-reviewer (hunk level)", "Sun et al.: aidar-freeed/ai-codereviewer (hunk level)",
           "Sun et al.: Human"],
    columns=TABLE_IX_COLUMNS)


# --------------------------------------------------------------------------------------------------------------------
# Input

def load_comments(path) -> pd.DataFrame:
    comments = pd.read_csv(path, dtype={"Comment_URL": str, "repo": str, "action": str, "Source": str})
    missing = [c for c in JUDGE_COLUMNS + ["action", "repo", "pr_number"] if c not in comments.columns]
    if missing:
        raise ValueError(f"{path} lacks the columns {missing}; was it written by notebook 07?")
    if comments["Comment_URL"].duplicated().any():
        raise ValueError(f"{path} lists a comment twice")
    return comments


def shard_of(comment_url: str, shards: int) -> int:
    return int(hashlib.sha1(str(comment_url).encode("utf-8")).hexdigest(), 16) % shards


def check_settings(ws: lj.Workspace, settings: dict) -> dict:
    """settings.json on Drive. The number of shards can't change once labels exist (comments would move between
    output folders)."""
    path = ws.drive / "settings.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    if old.get("shards") not in (None, settings["shards"]) and any(ws.output.glob(f"{SHARD_PREFIX}*/*.csv")):
        raise ValueError(f"SHARDS was {old['shards']} when the labels on Drive were made; set it back to "
                         f"{old['shards']}")
    merged = dict(old, **settings)
    path.write_text(json.dumps(merged, indent=2, default=str))
    return merged


def write_shards(comments: pd.DataFrame, ws: lj.Workspace, shards: int) -> Dict[str, Path]:
    """The judge's input split into `shards` files under <Drive>/input/: file stem -> path."""
    folder = ws.drive / "input"
    folder.mkdir(parents=True, exist_ok=True)
    ids = comments["Comment_URL"].map(lambda u: shard_of(u, shards))
    files = {}
    for k in range(shards):
        part = comments.loc[ids == k, JUDGE_COLUMNS]
        if part.empty:
            continue
        stem = f"{SHARD_PREFIX}{k:02d}"
        path = folder / f"{stem}.csv"
        part.to_csv(path, index=False)
        files[stem] = path
    return files


# --------------------------------------------------------------------------------------------------------------------
# Choosing and running the judge

def validation_scores(validation_dir) -> pd.DataFrame:
    """Notebook 05b's comparison on the 150 hand-labelled comments: "Addressed vs. rest" averaged over the three sets."""
    f = Path(validation_dir) / "results" / "gold150_comparison.csv"
    if not f.exists():
        raise FileNotFoundError(f"{f} not found. Run notebook 05b first (the judge must be validated on the paper's "
                                f"hand labels), or name the model in JUDGE_MODELS instead of 'best'.")
    table = pd.read_csv(f, header=[0, 1], index_col=[0, 1])
    avg = table.xs("Average of three", level=1)
    return avg[[("Addressed vs. rest", "OA"), ("Addressed vs. rest", "Macro-F1")]].droplevel(0, axis=1)


def best_model(validation_dir, names: Sequence[str] = tuple(lj.MODELS)) -> Tuple[str, pd.DataFrame]:
    """The open-weight model with the highest "Addressed vs. rest" accuracy (mean of its runs) in notebook 05b."""
    scores = validation_scores(validation_dir)
    found = {}
    for name in names:
        label = next((j for j in scores.index if j.startswith(f"{name}, mean of")), None)
        if label is not None:
            found[name] = scores.loc[label, "OA"]
    if not found:
        raise ValueError(f"no results for {list(names)} in notebook 05b's comparison; run 05b for at least one")
    return max(found, key=found.get), scores


def _shard_labels(ws: lj.Workspace, spec: lj.ModelSpec, stem: str, run: int) -> Optional[pd.DataFrame]:
    """One shard's labels for one run (Comment_URL, stage1, label), or None if its final file isn't written yet.
    A comment whose Stage-1 answer couldn't be parsed (class -1) is "unusable" even if it then got a label: the
    package still runs Stage 2 for it, with an empty list of suggestions, or applies its "file unchanged" rule."""
    s2 = kj.package_output_file(ws.output, stem, spec.key, spec.key, run)
    if not s2.exists():
        return None
    final = pd.read_csv(s2, dtype=str)[["Comment_URL", "Resolution_Formated"]]
    s1 = ws.output / stem / f"Suggestion_{spec.key}_p=3.12({run})(f).csv"
    stage1 = (pd.read_csv(s1, dtype={"Comment_URL": str})[["Comment_URL", "Classification"]] if s1.exists()
              else pd.DataFrame(columns=["Comment_URL", "Classification"]))
    d = final.merge(stage1, on="Comment_URL", how="left")
    cls = pd.to_numeric(d["Classification"], errors="coerce")
    label = d["Resolution_Formated"].astype(str).str.strip()
    ok = cls.isin([0, 1, 2]) & label.isin(kj.VALID_LABELS)
    return pd.DataFrame({"Comment_URL": d["Comment_URL"], "stage1": cls, "label": label.where(ok, UNUSABLE)})


def output_status(ws: lj.Workspace, spec: lj.ModelSpec, files: Dict[str, Path], runs: Sequence[int]) -> pd.DataFrame:
    """Per run and shard: comments, how many have a final label, and how many of those are usable."""
    rows = []
    for run in runs:
        for stem, path in files.items():
            n = len(pd.read_csv(path, usecols=["Comment_URL"]))
            labels = _shard_labels(ws, spec, stem, run)
            labelled = 0 if labels is None else len(labels)
            usable = 0 if labels is None else int((labels["label"] != UNUSABLE).sum())
            rows.append({"run": run, "shard": stem, "comments": n, "labelled": labelled, "usable": usable})
    return pd.DataFrame(rows)


def is_complete(status: pd.DataFrame) -> bool:
    return bool(len(status)) and bool((status["labelled"] >= status["comments"]).all())


def run_model(ws: lj.Workspace, spec: lj.ModelSpec, package_root, files: Dict[str, Path], runs: Sequence[int],
              port: int = lj.DEFAULT_PORT, low_memory: bool = False, extra: Optional[dict] = None,
              log=print) -> pd.DataFrame:
    """Label every comment with one model: weights, vLLM, smoke test, the package's pipeline on every shard x run,
    stop. Finished comments are skipped, so running again resumes. Sessions go to results/run-<model>.json."""
    status = output_status(ws, spec, files, runs)
    if is_complete(status):
        log(f"{spec.name}: every comment has a label in runs {list(runs)}; nothing to do")
        return status
    log(f"{spec.name}: {int(status['labelled'].sum()):,} of {int(status['comments'].sum()):,} labels already done")
    info = {"runs": list(runs), "comments": int(status.groupby("run")["comments"].sum().iloc[0]),
            "shards": len(files), **(extra or {})}
    with lj.served_model(ws, spec, package_root, port, low_memory, session_info=info,
                         final_status=lambda: output_status(ws, spec, files, runs), log=log) as (pipeline, client, _):
        package_log, errors = lj.run_files(pipeline, client, spec, ws, files, runs, log)
        status = output_status(ws, spec, files, runs)
        log(f"{spec.name}: {int(status['labelled'].sum()):,} labels written, {int(status['usable'].sum()):,} usable; "
            f"{package_log.parse_warnings} parse warnings from the package (details: {package_log.path})")
        lj.raise_pipeline_errors(errors, len(files) * len(runs))
    return status


# --------------------------------------------------------------------------------------------------------------------
# Labels

def run_labels(ws: lj.Workspace, spec: lj.ModelSpec, files: Dict[str, Path], runs: Sequence[int]) -> pd.DataFrame:
    """One row per comment and run: Stage-1 class and final label ("unusable" as in _shard_labels)."""
    parts = []
    for run in runs:
        for stem in files:
            labels = _shard_labels(ws, spec, stem, run)
            if labels is not None:
                parts.append(labels.assign(run=run))
    if not parts:
        return pd.DataFrame(columns=["Comment_URL", "run", "stage1", "label"])
    return pd.concat(parts, ignore_index=True)[["Comment_URL", "run", "stage1", "label"]]


def final_labels(labels: pd.DataFrame, runs: Sequence[int]) -> pd.DataFrame:
    """Each comment's label: with one run, that run's; with several, the most frequent usable label (ties go to the
    earliest run). `agreement` is the share of runs that gave it."""
    rows = []
    for url, d in labels.sort_values("run").groupby("Comment_URL", sort=False):
        usable = [x for x in d["label"] if x != UNUSABLE]
        if usable:
            label, count = collections.Counter(usable).most_common(1)[0]
        else:
            label, count = UNUSABLE, 0
        rows.append({"Comment_URL": url, "label": label, "agreement": count / len(runs), "runs_labelled": len(d)})
    return pd.DataFrame(rows, columns=["Comment_URL", "label", "agreement", "runs_labelled"])


def labelled_comments(comments: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """The comments with their label ("" if not labelled yet)."""
    out = comments.drop(columns=[c for c in ("Body", "Diff_hunk", "Change_Until_Merged") if c in comments.columns])
    out = out.merge(labels, on="Comment_URL", how="left")
    out["label"] = out["label"].fillna("")
    return out


# --------------------------------------------------------------------------------------------------------------------
# Tables

def groups(labelled: pd.DataFrame, action_order: Sequence[str]) -> Dict[str, pd.DataFrame]:
    """The comment groups RQ2 compares: each Action's comments, the human comments on that Action's PRs, and all
    human comments."""
    out = {}
    for action in action_order:
        out[action] = labelled[labelled["Source"] == action]
    for action in action_order:
        h = labelled[(labelled["Source"] == HUMAN) & (labelled["action"] == action)]
        if len(h):
            out[f"Human, on {action} PRs"] = h
    h = labelled[labelled["Source"] == HUMAN]
    if len(h):
        out["Human, all sampled PRs"] = h
    return out


def table_ix(groups_: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """The paper's Table IX: each label's share of a group's labelled comments, in percent."""
    rows = {}
    for name, d in groups_.items():
        lab = d["label"][d["label"].isin(kj.VALID_LABELS)]
        n = len(lab)
        share = {c: (lab == c).sum() / n * 100 if n else float("nan") for c in kj.VALID_LABELS}
        rows[name] = [n, share["0"], share["1"], share["0"] + share["1"], share["2,-1"], share["2,0"],
                      share["2,-1"] + share["2,0"], share["2,1"], share["2,2"], share["2,1"] + share["2,2"]]
    out = pd.DataFrame.from_dict(rows, orient="index", columns=TABLE_IX_COLUMNS)
    out["comments"] = out["comments"].astype(int)
    return out.round(1)


def wilson(p: float, n: float, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0 or math.isnan(p):
        return float("nan"), float("nan")
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def share(hit: pd.Series, cluster: pd.Series, z: float = 1.96) -> dict:
    """A share with a 95% interval that allows for comments of the same PR being alike: the design effect deff is
    the cluster-robust variance (PRs as clusters) over the simple-random-sample variance, and the Wilson interval
    uses the effective size n / deff (deff is at least 1)."""
    hit = hit.astype(bool)
    n = len(hit)
    if n == 0:
        return {"n": 0, "PRs": 0, "share": float("nan"), "low": float("nan"), "high": float("nan"), "deff": float("nan")}
    p = hit.mean()
    by = pd.DataFrame({"y": hit.astype(int), "c": cluster.values}).groupby("c")["y"].agg(["sum", "count"])
    m = len(by)
    deff = 1.0
    if m > 1 and 0 < p < 1:
        var = m / (m - 1) * ((by["sum"] - p * by["count"]) ** 2).sum() / n ** 2
        deff = max(1.0, var / (p * (1 - p) / n))
    low, high = wilson(p, n / deff, z)
    return {"n": n, "PRs": m, "share": p, "low": low, "high": high, "deff": deff}


def addressed_table(groups_: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Per group: valid and addressed shares of all labelled comments with 95% intervals, and the addressed share
    of valid comments (the paper reports addressed shares of all comments, Table IX)."""
    rows = {}
    for name, d in groups_.items():
        d = d[d["label"].isin(kj.VALID_LABELS)]
        cluster = d["repo"].str.lower() + "#" + d["pr_number"].astype(str)
        a = share(d["label"].isin(ADDRESSED), cluster)
        v = share(d["label"].isin(VALID), cluster)
        valid = d[d["label"].isin(VALID)]
        av = share(valid["label"].isin(ADDRESSED), valid["repo"].str.lower() + "#" + valid["pr_number"].astype(str))
        rows[name] = {"comments": a["n"], "PRs": a["PRs"],
                      "repos": int(d["repo"].str.lower().nunique()) if len(d) else 0,
                      "valid %": 100 * v["share"], "addressed %": 100 * a["share"],
                      "addressed 95% CI": _ci(a), "design effect": round(a["deff"], 2),
                      "addressed % of valid": 100 * av["share"], "of valid 95% CI": _ci(av)}
    return pd.DataFrame.from_dict(rows, orient="index").round(1)


def _ci(s: dict) -> str:
    if s["n"] == 0 or math.isnan(s["low"]):
        return ""
    return f"{100 * s['low']:.1f}-{100 * s['high']:.1f}"


def label_by_change(labelled: pd.DataFrame) -> pd.DataFrame:
    """Labels by what happened to the file after the comment (notebook 07's Table V categories). Comments on files
    that didn't change can't be addressed: the package labels valid ones "Valid-Unaddressed" without asking."""
    d = labelled[labelled["label"].isin(kj.VALID_LABELS)]
    t = pd.crosstab([d["Source"].where(d["Source"] == HUMAN, "Actions"), d["change_category"]],
                    d["label"].map(kj.LABEL_NAMES))
    return t.reindex(columns=[kj.LABEL_NAMES[c] for c in kj.VALID_LABELS], fill_value=0)
