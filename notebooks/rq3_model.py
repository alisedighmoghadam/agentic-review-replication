"""RQ3 (notebook 08b): which factors go with a review comment being addressed?

Sun et al.'s method, from their package (address_feature_matrix/) and the paper's Section IV-C, applied to notebook
08's features and notebook 07b's labels:
  1. Labels (shape_labels_and_feature_under_LLM.py): "Valid-Partially" and "Valid-Fully" are addressed (1),
     "Valid-Unaddressed" is not (0). Other labels are left out. With rule "human" (not in the paper), an addressed
     comment counts only when a person made at least one of the commits that changed the file after the review
     (notebook 07c); those fixed by bots only are left out, and so are comments of any label whose fix author is
     unknown.
  2. LDA topics of the comment text (lda_optuna_perplexity.py, extract_topic_with_LDA.py):
     - the text is reduced to spaCy lemmas, without code;
     - the number of topics (5-10) and the two priors are tuned with Optuna for the lowest perplexity (50 trials,
       each the mean of 5 fits);
     - the final model is fitted after removing words that only one project uses;
     - each topic is named from its 10 most typical comments, with the paper's prompt (describe_topic.py).
  3. AutoSpearman on the numeric features (select_feature_with_autospearman.py, which calls the R package Rnalytica):
     for each pair with Spearman |rho| > 0.7, drop the feature more correlated with the others; then drop features
     with VIF >= 5.
  4. Random Forest with stratified 5-fold cross-validation, and SHAP's TreeExplainer on each test fold
     (analyze_feature_importance_with_rf.py):
     - importance is the mean |SHAP value|;
     - direction is the Pearson r between a feature's values and its SHAP values;
     - the model is fitted once on all comments (Table XI) and once on the Actions' comments alone (Table XII).
  5. Addressing rates by trigger, model, code ratio and the author's earlier commits (Tables XIII-XVI).

Differences from the package, all small:
  - the Optuna tuning fits scikit-learn's LDA rather than gensim's, so that one LDA implementation is used throughout.
    The priors are searched in [0.001, 1], the values scikit-learn accepts, rather than [0.001, 10];
  - SHAP's background is 100 training rows per fold, drawn with the seed (current shap's default size); on the
    package's data this gives the paper's ranking;
  - words that only one project uses are found over all comments before any is changed. The package removes them
    while reading the comments one by one, so its early comments keep more words;
  - AutoSpearman is a Python port. On the package's own data it removes the same 9 features as the paper.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

HUMAN = "Human"
FILE_LEVEL_ACTIONS = frozenset({"anc95/ChatGPT-CodeReview"})   # as review_comments.FILE_LEVEL_ACTIONS
ADDRESSED = ("2,1", "2,2")
NOT_ADDRESSED = ("2,0",)
SEED = 42

# The numeric features AutoSpearman looks at, in the paper's column order. As in the package, true/false features,
# categories and the topic probabilities are not passed to it.
NUMERIC = ["Repo_Total_File_Number", "Repo_Total_File_Size", "Repo_Total_PR_Number", "Repo_Total_Issue_Number",
           "Repo_Total_NonBot_Contributor_Number", "File_Depth", "Author_Past_Commit_Count",
           "Commit_Accumulated_Changed_File_Count", "Commit_Accumulated_Total_Change_Line_Count",
           "Commit_Accumulated_Total_Add_Line_Count", "Commit_Accumulated_Total_Del_Line_Count",
           "Commit_Base_Total_Line_Count", "File_Change_Line_Count", "File_Add_Line_Count", "File_Del_Line_Count",
           "File_Base_Line_Count", "Comment_Adds", "Comment_Dels", "Comment_Changes", "Timeline_Index",
           "Cumulative_Prior_Text_Length", "Text_Length", "Code_Total_Length", "Code_Text_Ratio"]
BINARY = ["Author_Is_Anonymous", "Author_Is_Bot", "Is_Programming_File", "Has_Inline_Code", "Has_Multiline_Code"]
PAPER_REMOVED = ["Repo_Total_File_Number", "Repo_Total_PR_Number", "Commit_Accumulated_Changed_File_Count",
                 "Commit_Accumulated_Total_Change_Line_Count", "Commit_Accumulated_Total_Add_Line_Count",
                 "File_Change_Line_Count", "Comment_Changes", "Timeline_Index", "Code_Total_Length"]
GROUP_ORDER = ["source", "repo", "modification", "comment"]
GROUP_TITLES = {"source": "Source", "repo": "Repository", "modification": "Modification", "comment": "Comment"}

# The paper's results (Section IV-C and the package's statistics/RQ3/*.xlsx).
PAPER_MODELS = pd.DataFrame(
    {"comments": [3879, 2990], "addressed %": [25.1, 9.2], "features": [36, 33], "accuracy": [0.8858, 0.9171],
     "macro F1": [0.8462, 0.6472]},
    index=["Sun et al.: all comments", "Sun et al.: AI comments only"])
PAPER_TRIGGER = pd.DataFrame(
    [[2886, 9.0, 104, 14.4, ">0.05"], [1595, 6.8, 86, 12.8, "<=0.05"], [602, 0.5, 18, 22.2, "<=0.05"],
     [534, 25.7, None, None, ""], [155, 7.1, None, None, ""]],
    index=["Sun et al.: all four Actions", "Sun et al.: anc95/ChatGPT-CodeReview", "Sun et al.: mattzcarey/code-review-gpt",
           "Sun et al.: coderabbitai/ai-pr-reviewer", "Sun et al.: aidar-freeed/ai-codereviewer"],
    columns=["auto", "auto addressed %", "manual", "manual addressed %", "Fisher p"])
PAPER_MODEL_SERIES = pd.DataFrame(
    [[1435, 5.4, 1555, 12.6, "<=0.05"], [1431, 5.5, 250, 16.4, "<=0.05"], [None, None, 620, 1.1, ""],
     [4, 0.0, 530, 25.8, ">0.05"], [None, None, 155, 7.1, ""]],
    index=PAPER_TRIGGER.index, columns=["GPT-3.5", "GPT-3.5 addressed %", "GPT-4", "GPT-4 addressed %", "Fisher p"])
PAPER_CODE_RATIO = pd.DataFrame(
    [[642, 4.2, 320, 71.2], [669, 7.2, 61, 65.6], [635, 5.7, 95, 75.8], [621, 10.5, 107, 78.5], [423, 23.2, 306, 89.9]],
    index=["(-0.00, 0.00]", "(0.00, 0.11]", "(0.11, 0.26]", "(0.26, 0.52]", "(0.52, 1.00]"],
    columns=["Actions", "Actions addressed %", "Human", "Human addressed %"])
PAPER_PRIOR_COMMITS = pd.DataFrame(
    [[218, 16.1, 558, 80.1], [639, 16.1, 140, 82.1], [642, 12.1, 131, 71.8], [763, 4.5, 32, 81.2], [728, 3.3, 28, 60.7]],
    index=["(-0.00, 30]", "(30, 124]", "(124, 319]", "(319, 1013]", "(1013, 4316]"],
    columns=["Actions", "Actions addressed %", "Human", "Human addressed %"])


# --------------------------------------------------------------------------------------------------------------------
# Setup

def ensure_packages(packages: Dict[str, str], log: Callable = print) -> Dict[str, str]:
    """pip-installs the modules that are missing ({module: pip name}) and returns each one's version."""
    import importlib.util
    import subprocess
    import sys
    from importlib.metadata import version
    missing = [pip for module, pip in packages.items() if importlib.util.find_spec(module) is None]
    if missing:
        log(f"installing {', '.join(missing)}")
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *missing], check=True)
        importlib.invalidate_caches()
    return {pip: version(pip) for pip in packages.values()}


def find_labels(results_dir, judge: Optional[str] = None) -> Path:
    """Notebook 07b's rq2_labels_<judge>.csv; without `judge`, the only one there is."""
    results_dir = Path(results_dir)
    if judge:
        path = results_dir / f"rq2_labels_{judge}.csv"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run notebook 07b with that judge")
        return path
    found = sorted(results_dir.glob("rq2_labels_*.csv"))
    if not found:
        raise FileNotFoundError(f"no rq2_labels_<judge>.csv in {results_dir}: run notebook 07b first")
    if len(found) > 1:
        raise ValueError(f"several judges' labels in {results_dir} ({[p.name for p in found]}); set JUDGE")
    return found[0]


# --------------------------------------------------------------------------------------------------------------------
# Labels

def load_labels(path) -> pd.DataFrame:
    """Notebook 07b's rq2_labels_<model>.csv: one label per comment ("2,0", "2,1", ... or "unusable")."""
    labels = pd.read_csv(path, dtype={"Comment_URL": str, "label": str})
    if not {"Comment_URL", "label"} <= set(labels.columns):
        raise ValueError(f"{path} has no Comment_URL / label columns; is it notebook 07b's rq2_labels_<model>.csv?")
    return labels[["Comment_URL", "label"]].assign(label=lambda d: d["label"].fillna(""))


def load_exclusions(path) -> pd.DataFrame:
    """Notebook 07c's rq2_exclusions.csv: comments by other tools' bots, credited to an Action by mistake."""
    exclusions = pd.read_csv(path, dtype={"Comment_URL": str})
    if "Comment_URL" not in exclusions.columns:
        raise ValueError(f"{path} has no Comment_URL column; is it notebook 07c's rq2_exclusions.csv?")
    return exclusions


def drop_excluded(df: pd.DataFrame, exclusions: Optional[pd.DataFrame]) -> pd.DataFrame:
    """`df` without the excluded comments."""
    if exclusions is None or exclusions.empty:
        return df
    return df[~df["Comment_URL"].isin(exclusions["Comment_URL"])].reset_index(drop=True)


# Notebook 07c's fix authors: who made the commits that changed the commented file after the review.
FIX_AUTHOR_RULES = ("human", "any")
PERSON_FIX = ("human", "both")          # at least one commit by a person
FIX_AUTHOR_NAMES = {"human": "by a person", "both": "by a person", "bot": "bots only",
                    "unknown": "fix author unknown", "none": "no commit touched the file"}


def load_fix_authors(path) -> pd.DataFrame:
    """Notebook 07c's rq2_fix_authors.csv.gz: Comment_URL and fix_author (human, bot, both, none or unknown)."""
    fixes = pd.read_csv(path, usecols=["Comment_URL", "fix_author"], dtype={"Comment_URL": str, "fix_author": str})
    if not fixes["Comment_URL"].is_unique:
        raise ValueError(f"{path} has more than one row for some comments")
    return fixes


def _with_fix_author(d: pd.DataFrame, fix_authors: Optional[pd.DataFrame]) -> pd.DataFrame:
    if fix_authors is None:
        raise ValueError('FIX_AUTHOR_RULE = "human" needs notebook 07c\'s fix authors')
    d = d.drop(columns=["fix_author"], errors="ignore").merge(fix_authors[["Comment_URL", "fix_author"]],
                                                              on="Comment_URL", how="left")
    d["fix_author"] = d["fix_author"].fillna("unknown")   # no record: the fix cannot be credited to anyone
    return d


def _check_rule(rule: str) -> None:
    if rule not in FIX_AUTHOR_RULES:
        raise ValueError(f"FIX_AUTHOR_RULE must be one of {FIX_AUTHOR_RULES}, not {rule!r}")


def label_summary(features: pd.DataFrame, labels: pd.DataFrame, fix_authors: Optional[pd.DataFrame] = None,
                  rule: str = "any") -> pd.DataFrame:
    """Per source: comments, how many have a definite label (addressed or not), and the share addressed. With
    rule "human", the Valid-Partially/Fully comments are split by notebook 07c's fix author, and only those with a
    person's commit count as addressed; the others are left out. Valid-Unaddressed comments whose fix author is
    unknown are left out too, and "fix author unknown, all labels" counts both kinds."""
    _check_rule(rule)
    d = features[["Comment_URL", "Source"]].merge(labels, on="Comment_URL", how="left")
    d["label"] = d["label"].fillna("")
    if rule == "human":
        d = _with_fix_author(d, fix_authors)
    rows = {}
    for source, g in d.groupby("Source", sort=False):
        not_addressed = g["label"].isin(NOT_ADDRESSED)
        addressed = g["label"].isin(ADDRESSED)
        row = {"comments": len(g), "Valid-Unaddressed": int(not_addressed.sum()),
               "Valid-Partially/Fully": int(addressed.sum()),
               "Valid-Uncertain (left out)": int((g["label"] == "2,-1").sum()),
               "None/General (left out)": int(g["label"].isin(["0", "1"]).sum()),
               "no usable label (left out)": int((~g["label"].isin(["0", "1", "2,-1", "2,0", "2,1", "2,2"])).sum())}
        if rule == "human":
            by = g.loc[addressed, "fix_author"]
            row["addressed by a person"] = int(by.isin(PERSON_FIX).sum())
            for kind in ("bot", "unknown", "none"):
                row[f"addressed, {FIX_AUTHOR_NAMES[kind]} (left out)"] = int((by == kind).sum())
            unknown = not_addressed & (g["fix_author"] == "unknown")
            row["Valid-Unaddressed, fix author unknown (left out)"] = int(unknown.sum())
            row["fix author unknown, all labels (left out)"] = int((by == "unknown").sum() + unknown.sum())
            addressed = addressed & g["fix_author"].isin(PERSON_FIX)
            not_addressed = not_addressed & ~unknown
        modelled = int(not_addressed.sum() + addressed.sum())
        row["modelled"] = modelled
        row["addressed %"] = round(addressed.sum() / modelled * 100, 1) if modelled else math.nan
        rows[source] = row
    out = pd.DataFrame(rows).T
    total = out.drop(columns="addressed %").sum()
    hits = total["addressed by a person"] if rule == "human" else total["Valid-Partially/Fully"]
    total["addressed %"] = round(hits / total["modelled"] * 100, 1) if total["modelled"] else math.nan
    out.loc["all"] = total
    return out


def modelling_set(features: pd.DataFrame, labels: pd.DataFrame, fix_authors: Optional[pd.DataFrame] = None,
                  rule: str = "any") -> pd.DataFrame:
    """The comments with a definite label, and Change_Label (1 = addressed).

    rule "any" (the paper's): Valid-Partially/Fully is addressed and Valid-Unaddressed is not.
    rule "human": Valid-Partially/Fully is addressed only when at least one commit that changed the file after the
    review was a person's (notebook 07c's fix_author "human" or "both"). Those fixed by bots only, or with no commit
    touching the file ("none"), are left out. Comments whose fix author is unknown are left out whatever their label,
    so that the exclusion is the same for addressed and not addressed comments. Valid-Unaddressed with a known (or no)
    fix author stays not addressed."""
    _check_rule(rule)
    d = features.merge(labels, on="Comment_URL", how="inner")
    d = d[d["label"].isin(ADDRESSED + NOT_ADDRESSED)].copy()
    if rule == "human":
        d = _with_fix_author(d, fix_authors)
        d = d[(d["fix_author"] != "unknown")
              & (d["label"].isin(NOT_ADDRESSED) | d["fix_author"].isin(PERSON_FIX))].copy()
    d["Change_Label"] = d["label"].isin(ADDRESSED).astype(int)
    return d.reset_index(drop=True)


# --------------------------------------------------------------------------------------------------------------------
# Source features: trigger and model

SMALL_MODEL = re.compile(r"haiku|mini|nano|flash|lite|gpt-3\.5|(?<![\w.])\d{1,2}b\b", re.I)
KNOWN_MODEL = re.compile(r"claude|sonnet|opus|gpt|(?<![a-z])o\d|codex|gemini|deepseek|qwen|llama|mistral|grok|kimi|"
                         r"glm|minimax", re.I)


def model_tier(source: str, action: str, model, default_tiers: Dict[str, Optional[str]],
               overrides: Dict[str, str]) -> str:
    """"frontier" or "small" (the paper's GPT-4 vs GPT-3.5), "unknown", or "human".
    - A model the workflow names: "small" if its name says so (haiku, mini, nano, flash, lite, gpt-3.5, ≤99B);
      "frontier" for any other known family.
    - No model in the workflow: the Action's default, from `default_tiers`.
    - A model set by an expression (${{ vars.X }}): unknown.
    `overrides` maps exact model names to a tier."""
    if source == HUMAN:
        return "human"
    name = "" if model is None or (isinstance(model, float) and math.isnan(model)) else str(model).strip()
    if not name:
        return default_tiers.get(action) or "unknown"
    if name in overrides:
        return overrides[name]
    if "${{" in name:
        return "unknown"
    if SMALL_MODEL.search(name):
        return "small"
    return "frontier" if KNOWN_MODEL.search(name) else "unknown"


def add_source_columns(df: pd.DataFrame, trigger_rule: str = "event", default_tiers=None, overrides=None) -> pd.DataFrame:
    """Adds Trigger ("auto" / "manual" / "unknown" / "human") and Model_Tier."""
    if trigger_rule not in ("event", "paper"):
        raise ValueError('trigger_rule is "event" or "paper"')
    out = df.copy()
    out["Trigger"] = out["Trigger_Mode" if trigger_rule == "event" else "Trigger_Mode_Paper"].fillna("unknown")
    out["Model_Tier"] = [model_tier(s, a, m, default_tiers or {}, overrides or {})
                         for s, a, m in zip(out["Source"], out["action"], out["Model_Configured"])]
    return out


def model_tier_table(df: pd.DataFrame) -> pd.DataFrame:
    a = df[df["Source"] != HUMAN].copy()
    a["Model_Configured"] = a["Model_Configured"].fillna("").replace("", "(the Action's default)")
    return (a.groupby(["Source", "Model_Configured", "Model_Tier"]).size().rename("comments").reset_index()
            .sort_values(["Source", "comments"], ascending=[True, False]).reset_index(drop=True))


def can_use_binary(df: pd.DataFrame) -> bool:
    """The package's test before turning the AI-specific model's trigger and model one-hots into one 0/1 feature
    each: every known trigger is auto or manual, and every known model tier is one of two. (Unknowns become 0, as
    the package's missing values do.)"""
    a = df[df["Source"] != HUMAN]
    return (set(a["Trigger"]) - {"unknown"} <= {"auto", "manual"}
            and set(a["Model_Tier"]) - {"unknown"} <= {"frontier", "small"})


def encode_source(df: pd.DataFrame, binary: bool = False) -> pd.DataFrame:
    """Source features as in the package's build_action_features: trigger and model one-hots (all zero for humans
    and unknowns), Is_Human, Is_File_Level_Action and one column per Action. `binary` (AI-specific model):
    Trigger_Is_Manual and Model_Is_Frontier instead of the one-hots."""
    if binary:
        parts = [(df["Trigger"] == "manual").astype(int).rename("Trigger_Is_Manual"),
                 (df["Model_Tier"] == "frontier").astype(int).rename("Model_Is_Frontier")]
    else:
        trig = pd.get_dummies(df["Trigger"], prefix="Trigger").astype(int)
        model = pd.get_dummies(df["Model_Tier"], prefix="Model").astype(int)
        trig = trig.drop(columns=[c for c in ("Trigger_human", "Trigger_unknown") if c in trig.columns])
        model = model.drop(columns=[c for c in ("Model_human", "Model_unknown") if c in model.columns])
        parts = [trig, model]
    parts.append((df["Source"] == HUMAN).astype(int).rename("Is_Human"))
    parts.append(df["Source"].isin(FILE_LEVEL_ACTIONS).astype(int).rename("Is_File_Level_Action"))
    actions = pd.get_dummies(df["Source"], prefix="Source").astype(int)
    parts.append(actions.drop(columns=[c for c in actions.columns if c == f"Source_{HUMAN}"]))
    return pd.concat(parts, axis=1)


def group_of(feature: str) -> str:
    if feature.startswith(("Repo_",)):
        return "repo"
    if feature.startswith(("Is_Human", "Is_File_Level_Action", "Source_", "Trigger_", "Model_")):
        return "source"
    if feature.startswith(("Author_", "Commit_", "File_", "Is_Programming_File", "Comment_")):
        return "modification"
    return "comment"   # Timeline_Index, Cumulative_Prior_Text_Length, text, code, LDA topics


# --------------------------------------------------------------------------------------------------------------------
# The feature matrix

def feature_matrix(df: pd.DataFrame, kept_numeric: Sequence[str], topic_columns: Sequence[str] = (),
                   ai_specific: bool = False, binary: bool = False) -> Tuple[pd.DataFrame, List[str]]:
    """The model's input in the package's column order (repository, modification, text, file, source, topics).
    Numeric features only if AutoSpearman kept them. Author_Past_Commit_Count's gaps become 0 as in the package.
    Columns identical to an earlier one are dropped and returned. With one file-level Action, for example,
    Is_File_Level_Action and that Action's Source_ column are the same."""
    kept = set(kept_numeric)
    d = df.copy()
    if "Author_Past_Commit_Count" in d:
        d["Author_Past_Commit_Count"] = d["Author_Past_Commit_Count"].fillna(0)
    order = (["Repo_Total_File_Number", "Repo_Total_File_Size", "Repo_Total_PR_Number", "Repo_Total_Issue_Number",
              "Repo_Total_NonBot_Contributor_Number"]
             + ["Author_Is_Anonymous", "Author_Is_Bot", "Author_Past_Commit_Count",
                "Commit_Accumulated_Changed_File_Count", "Commit_Accumulated_Total_Change_Line_Count",
                "Commit_Accumulated_Total_Add_Line_Count", "Commit_Accumulated_Total_Del_Line_Count",
                "Commit_Base_Total_Line_Count", "File_Change_Line_Count", "File_Add_Line_Count", "File_Del_Line_Count",
                "File_Base_Line_Count", "Comment_Adds", "Comment_Dels", "Comment_Changes", "Timeline_Index",
                "Cumulative_Prior_Text_Length"]
             + ["Text_Length", "Has_Inline_Code", "Has_Multiline_Code", "Code_Total_Length", "Code_Text_Ratio"]
             + ["Is_Programming_File", "File_Depth"])
    cols = [c for c in order if (c in kept if c in NUMERIC else c in BINARY)]
    X = d[cols].apply(lambda s: s.astype(float))
    source = encode_source(d, binary=binary)
    if ai_specific:
        source = source.drop(columns=["Is_Human"])
    X = pd.concat([X, source.astype(float), d[list(topic_columns)].astype(float)], axis=1)
    dropped, seen = [], {}
    for c in list(X.columns):
        key = X[c].to_numpy().tobytes()
        if key in seen:
            dropped.append(f"{c} (same as {seen[key]})")
            X = X.drop(columns=c)
        else:
            seen[key] = c
    return X, dropped


def complete_rows(df: pd.DataFrame, columns: Sequence[str]) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """(rows with every column present, how many each source loses). Earlier commits are exempt: their gaps become
    0, as in the package."""
    cols = [c for c in columns if c != "Author_Past_Commit_Count"]
    ok = df[cols].notna().all(axis=1)
    lost = df[~ok].groupby("Source").size().rename("left out: a feature is missing")
    kept = df[ok].groupby("Source").size().rename("modelled")
    out = df[ok].reset_index(drop=True)
    if "Author_Past_Commit_Count" in out:
        out["Author_Past_Commit_Count"] = out["Author_Past_Commit_Count"].fillna(0)
    return out, pd.concat([kept, lost], axis=1).fillna(0).astype(int)


# --------------------------------------------------------------------------------------------------------------------
# AutoSpearman (Jiarpakdee et al., ICSME 2018; the R package Rnalytica in the paper)

def vif(data: pd.DataFrame) -> pd.Series:
    """Variance inflation factors: the diagonal of the inverse correlation matrix (= 1 / (1 - R^2) of each feature
    regressed on the others)."""
    corr = np.corrcoef(data.to_numpy(dtype=float), rowvar=False)
    try:
        inv = np.linalg.inv(corr)
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(corr)
    return pd.Series(np.diag(inv), index=data.columns)


def autospearman(df: pd.DataFrame, metrics: Sequence[str], spearman_threshold: float = 0.7,
                 vif_threshold: float = 5.0) -> Tuple[List[str], pd.DataFrame]:
    """(kept features, one row per removal). Constant features go first. Then, while some pair has Spearman |rho|
    above the threshold, the most correlated pair loses the feature with the higher mean |rho| with the other
    features. As in Rnalytica, that mean is over every feature given, removed ones included; averaging over the
    remaining features instead keeps Commit_Accumulated_Total_Add_Line_Count on the paper's data. Then, while the
    highest VIF is at or above its threshold, that feature goes."""
    data = df[list(metrics)].astype(float)
    if data.isna().any().any():
        raise ValueError(f"missing values in {list(data.columns[data.isna().any()])}: use complete_rows first")
    steps = []
    current = []
    for m in metrics:
        if data[m].nunique(dropna=True) <= 1:
            steps.append({"step": "constant", "removed": m, "kept": "", "value": math.nan})
        else:
            current.append(m)
    every = list(current)
    corr_all = data[every].corr(method="spearman").abs()
    while len(current) > 1:
        corr = corr_all.loc[current, current]
        arr = corr.to_numpy().copy()
        np.fill_diagonal(arr, 0)
        i, j = np.unravel_index(np.nanargmax(arr), arr.shape)
        top = arr[i, j]
        if not top > spearman_threshold:
            break
        a, b = current[min(i, j)], current[max(i, j)]
        mean_a = corr_all.loc[a, [m for m in every if m != a]].mean()
        mean_b = corr_all.loc[b, [m for m in every if m != b]].mean()
        remove, keep = (a, b) if mean_a > mean_b else (b, a)
        steps.append({"step": "Spearman", "removed": remove, "kept": keep, "value": round(float(top), 3)})
        current.remove(remove)
    while len(current) > 1:
        v = vif(data[current])
        worst = v.idxmax()
        if not v[worst] >= vif_threshold:
            break
        steps.append({"step": "VIF", "removed": worst, "kept": "", "value": round(float(v[worst]), 2)})
        current.remove(worst)
    return current, pd.DataFrame(steps, columns=["step", "removed", "kept", "value"])


# --------------------------------------------------------------------------------------------------------------------
# Random Forest + SHAP

def _class1(shap_values) -> np.ndarray:
    """SHAP values for the "addressed" class, whatever shape this shap version returns."""
    if isinstance(shap_values, list):
        return np.asarray(shap_values[1])
    arr = np.asarray(shap_values)
    return arr[..., 1] if arr.ndim == 3 else arr


def cross_validate(X: pd.DataFrame, y: Sequence[int], seed: int = SEED, folds: int = 5,
                   background: Optional[int] = 100, log: Callable = print) -> dict:
    """The package's train_rf_with_tfidf_and_structured_5fold without TF-IDF (as the paper ran it): a Random Forest
    with scikit-learn's defaults and random_state=seed on each fold; SHAP values for each test fold from an
    interventional TreeExplainer whose background is the fold's training rows. Recent shap versions use 100 of them
    (shap's default); here they are sampled with the seed. `background=None` uses them all (about 30 times slower).
    On the package's data, 100 rows give the paper's rankings (Spearman 0.98 for both models)."""
    import shap
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score, f1_score
    from sklearn.model_selection import StratifiedKFold

    Xv, yv = X.to_numpy(dtype=float), np.asarray(y, dtype=int)
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
    rows, shap_parts, x_parts, idx_parts = [], [], [], []
    for k, (train, test) in enumerate(skf.split(Xv, yv), 1):
        model = RandomForestClassifier(random_state=seed).fit(Xv[train], yv[train])
        pred = model.predict(Xv[test])
        rows.append({"fold": k, "accuracy": accuracy_score(yv[test], pred),
                     "macro F1": f1_score(yv[test], pred, average="macro")})
        if background is None:
            bg = shap.maskers.Independent(Xv[train], max_samples=len(train))
        else:
            bg = shap.sample(Xv[train], min(background, len(train)), random_state=seed)
        explainer = shap.TreeExplainer(model, data=bg, feature_perturbation="interventional")
        shap_parts.append(_class1(explainer.shap_values(Xv[test], check_additivity=False)))
        x_parts.append(Xv[test])
        idx_parts.append(test)
        log(f"    fold {k}: accuracy {rows[-1]['accuracy']:.3f}, macro F1 {rows[-1]['macro F1']:.3f}")
    return {"folds": pd.DataFrame(rows), "shap": np.vstack(shap_parts), "X": np.vstack(x_parts),
            "rows": np.concatenate(idx_parts), "names": list(X.columns), "n": len(yv),
            "addressed": float(yv.mean())}


def metrics_row(cv: dict, name: str) -> pd.DataFrame:
    f = cv["folds"]
    return pd.DataFrame({"comments": [cv["n"]], "addressed %": [round(cv["addressed"] * 100, 1)],
                         "features": [len(cv["names"])], "accuracy": [round(f["accuracy"].mean(), 4)],
                         "macro F1": [round(f["macro F1"].mean(), 4)]}, index=[name])


def _pearson(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) == 0 or np.std(y) == 0:
        return math.nan
    return float(np.corrcoef(x, y)[0, 1])


def importance(cv: dict) -> pd.DataFrame:
    """Every feature's SHAP importance (mean |SHAP|), direction (Pearson r of feature and SHAP values) and rank, ties
    sharing a rank as in the package."""
    abs_mean = np.abs(cv["shap"]).mean(axis=0)
    rows = [{"feature": n, "group": group_of(n), "importance": float(abs_mean[j]),
             "direction": _pearson(cv["X"][:, j], cv["shap"][:, j])} for j, n in enumerate(cv["names"])]
    out = pd.DataFrame(rows).sort_values("importance", ascending=False, kind="mergesort").reset_index(drop=True)
    ranks = []
    for i, v in enumerate(out["importance"]):
        ranks.append(ranks[-1] if i and abs(v - out["importance"][i - 1]) < 1e-9 else i + 1)
    out.insert(0, "rank", ranks)
    return out


def group_summary(imp: pd.DataFrame) -> pd.DataFrame:
    g = imp.groupby("group")["importance"].agg(features="size", total="sum", mean="mean")
    return g.reindex([x for x in GROUP_ORDER if x in g.index]).round(4)


def top_table(imp: pd.DataFrame, top: int = 10) -> pd.DataFrame:
    """The paper's Tables XI/XII: the top features, under their group with the group's total and mean |SHAP|."""
    rows = []
    groups = group_summary(imp)
    for g in GROUP_ORDER:
        if g not in groups.index:
            continue
        s = groups.loc[g]
        rows.append({"feature": f"{GROUP_TITLES[g]} features ({int(s['features'])}): "
                                f"sum |phi| = {s['total']:.4f}; mean |phi| = {s['mean']:.4f}",
                     "rank": "", "importance (|phi|)": "", "direction (r)": ""})
        for r in imp[(imp["group"] == g) & (imp["rank"] <= top)].itertuples():
            rows.append({"feature": f"    {r.feature}", "rank": r.rank, "importance (|phi|)": round(r.importance, 4),
                         "direction (r)": round(r.direction, 2) if not math.isnan(r.direction) else ""})
    return pd.DataFrame(rows).set_index("feature")


def paper_ranks(package_root, which: str = "main") -> pd.DataFrame:
    """The paper's full feature ranking from the package (statistics/RQ3/Main_Model.xlsx or AI_Specific_Model.xlsx)."""
    name = {"main": "Main_Model.xlsx", "ai": "AI_Specific_Model.xlsx"}[which]
    t = pd.read_excel(Path(package_root) / "statistics" / "RQ3" / name, sheet_name="All_Feature_Rank")
    t.columns = ["rank", "feature", "importance", "direction"]
    t["feature"] = t["feature"].astype(str).str.rstrip(":").str.strip()
    return t


def compare_with_paper(imp: pd.DataFrame, paper: pd.DataFrame) -> pd.DataFrame:
    """Our rank, importance and direction next to the paper's, for features both models have."""
    m = imp.merge(paper, on="feature", how="inner", suffixes=("", " (paper)"))
    cols = ["feature", "group", "rank", "rank (paper)", "importance", "importance (paper)", "direction",
            "direction (paper)"]
    m = m[cols].sort_values("rank").reset_index(drop=True)
    m["same direction"] = np.sign(m["direction"]) == np.sign(m["direction (paper)"])
    return m.round({"importance": 4, "importance (paper)": 4, "direction": 2, "direction (paper)": 2})


def shap_plot(cv: dict, path, max_display: int = 20) -> None:
    import matplotlib.pyplot as plt
    import shap
    plt.figure()
    shap.summary_plot(cv["shap"], cv["X"], feature_names=cv["names"], show=False, max_display=max_display)
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close("all")


# --------------------------------------------------------------------------------------------------------------------
# Tables XIII-XVI: addressing rates

def _rate(d: pd.DataFrame) -> Tuple[int, float]:
    return len(d), (round(d["Change_Label"].mean() * 100, 1) if len(d) else math.nan)


def rates_by(df: pd.DataFrame, column: str, a: str, b: str) -> pd.DataFrame:
    """Tables XIII/XIV: for the Actions' comments, addressing rate when `column` is `a` vs `b`, per Action and in
    total, with Fisher's exact test where both have comments."""
    from scipy.stats import fisher_exact
    act = df[df["Source"] != HUMAN]
    rows = {}
    for name, d in [("all Actions", act)] + list(act.groupby("Source")):
        da, db = d[d[column] == a], d[d[column] == b]
        (na, ra), (nb, rb) = _rate(da), _rate(db)
        p = math.nan
        if na and nb:
            p = fisher_exact([[int(da["Change_Label"].sum()), na - int(da["Change_Label"].sum())],
                              [int(db["Change_Label"].sum()), nb - int(db["Change_Label"].sum())]])[1]
        rows[name] = {a: na, f"{a} addressed %": ra, b: nb, f"{b} addressed %": rb,
                      "Fisher p": round(p, 4) if not math.isnan(p) else ""}
    return pd.DataFrame.from_dict(rows, orient="index")


def quantile_edges(values: pd.Series, q: int = 5) -> List[float]:
    """Quantile bin edges. When the smallest value fills a bin or more (many comments without code have ratio 0),
    it gets a bin of its own and the rest are split into q - 1 quantiles, which is how the paper's Table XV looks."""
    v = values.dropna().astype(float)
    lo = v.min()
    if (v == lo).mean() >= 1 / q:
        rest = v[v > lo]
        inner = list(np.quantile(rest, np.linspace(0, 1, q))[1:]) if len(rest) else []
        edges = [lo - 1e-9, lo] + inner
    else:
        edges = list(np.quantile(v, np.linspace(0, 1, q + 1)))
        edges[0] -= 1e-9
    return sorted(set(edges))


def bin_labels(edges: Sequence[float], digits: int = 2) -> List[str]:
    """"[min, e1]", "(e1, e2]", ...: the first bin includes the smallest value."""
    f = lambda v: f"{v:.{digits}f}"   # noqa: E731
    return [f"[{f(edges[0] + 1e-9)}, {f(edges[1])}]"] + [f"({f(lo)}, {f(hi)}]" for lo, hi in zip(edges[1:-1], edges[2:])]


def binned_rates(df: pd.DataFrame, column: str, q: int = 5, digits: int = 2) -> pd.DataFrame:
    """Tables XV/XVI: addressing rates of the Actions' and the humans' comments in quantile bins of `column`
    (bins from all modelled comments)."""
    edges = quantile_edges(df[column], q)
    labels = bin_labels(edges, digits)
    d = df.assign(bin=pd.cut(df[column].astype(float), edges, include_lowest=True,
                             labels=labels if len(set(labels)) == len(labels) else None))
    rows = {}
    for b, g in d.groupby("bin", observed=False):
        (na, ra), (nh, rh) = _rate(g[g["Source"] != HUMAN]), _rate(g[g["Source"] == HUMAN])
        rows[str(b)] = {"Actions": na, "Actions addressed %": ra, "Human": nh, "Human addressed %": rh}
    return pd.DataFrame.from_dict(rows, orient="index")


# --------------------------------------------------------------------------------------------------------------------
# LDA topics

_CODE_BLOCK = re.compile(r"```[\s\S]*?```")
_CODE_INLINE = re.compile(r"`[^`]+`")


def load_spacy(model: str = "en_core_web_sm", log: Callable = print):
    import spacy
    try:
        return spacy.load(model, disable=["parser", "ner"])
    except OSError:
        log(f"downloading spaCy's {model}")
        from spacy.cli import download
        download(model)
        return spacy.load(model, disable=["parser", "ner"])


def lemmas(texts: Sequence[str], nlp, batch_size: int = 64) -> List[List[str]]:
    """The package's preprocess_comment: code removed, then spaCy's lemmas of every token that is not punctuation
    or space. (The parser and named entities are switched off; lemmas don't use them.)"""
    cleaned = [_CODE_INLINE.sub(" ", _CODE_BLOCK.sub(" ", str(t or ""))) for t in texts]
    return [[t.lemma_ for t in doc if not t.is_punct and not t.is_space]
            for doc in nlp.pipe(cleaned, batch_size=batch_size)]


def project_specific_words(tokens: Sequence[Sequence[str]], projects: Sequence[str]) -> set:
    """Words that appear in the comments of exactly one project."""
    where: Dict[str, set] = {}
    for toks, p in zip(tokens, projects):
        for w in set(toks):
            where.setdefault(w, set()).add(p)
    return {w for w, ps in where.items() if len(ps) == 1}


def lda_documents(df: pd.DataFrame, nlp) -> Tuple[List[List[str]], List[str], set]:
    """(lemmas of each comment, the text the final LDA is fitted on, the words removed from it). The text is the
    lemmas without the words that only one repository's comments use (the package's remove_unique)."""
    tokens = lemmas(df["Cleaned_Body"].fillna("").tolist(), nlp)
    unique = project_specific_words(tokens, df["repo"].str.lower().tolist())
    texts = [" ".join(w for w in t if w not in unique) for t in tokens]
    return tokens, texts, unique


def topic_columns(k: int) -> List[str]:
    return [f"LDA_Topic_Prob_{i}" for i in range(k)]


def add_topics(df: pd.DataFrame, probabilities: np.ndarray) -> pd.DataFrame:
    """The comments with LDA_Topic_Prob_<i> and LDA_Topic (the most likely topic)."""
    out = df.copy()
    cols = topic_columns(probabilities.shape[1])
    out[cols] = probabilities
    out["LDA_Topic"] = probabilities.argmax(axis=1)
    return out


def fingerprint(obj) -> str:
    """A short hash of JSON-able data, to tie a saved search to its input."""
    import hashlib
    import json
    return hashlib.md5(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:10]


def tune_lda(tokens: Sequence[Sequence[str]], trials: int = 50, runs: int = 5, k_range: Tuple[int, int] = (5, 10),
             prior_range: Tuple[float, float] = (0.001, 1.0), seed: int = SEED, record=None, log: Callable = print):
    """The package's Optuna search (lda_optuna_perplexity.py): number of topics in k_range, alpha and beta
    log-uniform in prior_range, each trial scored by the mean perplexity of `runs` fits (10 passes, all words kept).
    The package searched [0.001, 10] with gensim; scikit-learn's LDA, which fits the final model in the package
    too, accepts no prior above 1. (The paper's chosen priors, 0.094 and 0.183, are below 1.)
    With `record` (a CSV path), every finished trial is written there and a rerun continues from them; the later
    suggestions of a resumed search can differ from those of an uninterrupted one."""
    import optuna
    from sklearn.decomposition import LatentDirichletAllocation
    from sklearn.feature_extraction.text import CountVectorizer

    X = CountVectorizer(tokenizer=lambda s: s, preprocessor=lambda s: s, lowercase=False,
                        token_pattern=None).fit_transform([list(t) for t in tokens])
    lo, hi = prior_range
    dists = {"num_topics": optuna.distributions.IntDistribution(k_range[0], k_range[1]),
             "alpha": optuna.distributions.FloatDistribution(lo, hi, log=True),
             "beta": optuna.distributions.FloatDistribution(lo, hi, log=True)}

    def objective(trial):
        k = trial.suggest_int("num_topics", k_range[0], k_range[1])
        alpha = trial.suggest_float("alpha", lo, hi, log=True)
        beta = trial.suggest_float("beta", lo, hi, log=True)
        scores = []
        for r in range(runs):
            lda = LatentDirichletAllocation(n_components=k, doc_topic_prior=alpha, topic_word_prior=beta,
                                            learning_method="batch", max_iter=10, random_state=seed + r)
            scores.append(lda.fit(X).perplexity(X))
        return float(np.mean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed))
    if record is not None and Path(record).exists():
        for r in pd.read_csv(record).itertuples():
            study.add_trial(optuna.trial.create_trial(
                params={"num_topics": int(r.num_topics), "alpha": float(r.alpha), "beta": float(r.beta)},
                distributions=dists, value=float(r.perplexity)))

    def finished(study, trial):
        done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
        if record is not None:
            pd.DataFrame([{"trial": i + 1, **t.params, "perplexity": t.value} for i, t in enumerate(done)]
                         ).to_csv(record, index=False)
        if len(done) % 5 == 0:
            log(f"    {len(done)} trials: best perplexity {study.best_value:.1f} {study.best_params}")

    todo = trials - len(study.trials)
    if todo > 0:
        log(f"    {len(study.trials)} trials done, {todo} to go")
        study.optimize(objective, n_trials=todo, callbacks=[finished])
    return study


def fit_lda(texts: Sequence[str], k: int, alpha: float, beta: float, seed: int = SEED):
    """The package's LDATopicModeler: CountVectorizer(stop_words="english", min_df=3, max_df=0.5) and sklearn's
    batch LDA. Returns (vectorizer, lda, topic probabilities per comment)."""
    from sklearn.decomposition import LatentDirichletAllocation
    from sklearn.feature_extraction.text import CountVectorizer
    vectorizer = CountVectorizer(stop_words="english", min_df=3, max_df=0.5)
    X = vectorizer.fit_transform(texts)
    lda = LatentDirichletAllocation(n_components=k, random_state=seed, learning_method="batch",
                                    doc_topic_prior=alpha, topic_word_prior=beta)
    return vectorizer, lda, lda.fit_transform(X)


def top_words(vectorizer, lda, n: int = 10) -> pd.DataFrame:
    names = vectorizer.get_feature_names_out()
    return pd.DataFrame({"topic": range(lda.n_components),
                         "top words": [" ".join(names[i] for i in comp.argsort()[::-1][:n]) for comp in lda.components_]}
                        ).set_index("topic")


def remove_code(comment: str) -> str:
    """describe_topic.py's remove_code_blocks."""
    comment = re.sub(r"```[\s\S]*?```", " ", str(comment))
    comment = re.sub(r"`[^`]+`", " ", comment)
    return re.sub(r"\s+", " ", comment).strip()


def topic_prompt(comments: Sequence[str]) -> str:
    """The paper's prompt (describe_topic.py) for naming a topic from its 10 most typical comments."""
    import json
    comment_list = "\n".join(f"Comment-{i+1}: {json.dumps(c, ensure_ascii=False)}" for i, c in enumerate(comments))
    return f"""You are a software engineering and NLP expert. Below are 10 representative code review comments that belong to the same latent topic identified by LDA topic modeling.
Your task is to analyze these comments and generate a short, specific, and distinctive topic label that captures the shared theme across them.

Guidelines:
- The label should reflect the main technical concern, bug pattern, or improvement target discussed in the comments.
- Keep it concise (2–5 words) and highly specific—avoid vague terms like "general feedback" or "common issues".
- Prefer actionable or semantic terms developers would recognize, such as:
    - Null check handling
    - Boundary condition fix
    - Logging verbosity level
- Provide a short explanation, summarizing the shared focus of these comments.

Here are the representative comments:
{comment_list}

Output format:
Topic Label:
Explanation:

Output:"""


def topic_examples(df: pd.DataFrame, topic_columns: Sequence[str], n: int = 10) -> Dict[int, List[str]]:
    """Each topic's n comments with the highest probability, code removed, as in describe_topic.py."""
    out = {}
    for i, col in enumerate(topic_columns):
        top = df.dropna(subset=["Cleaned_Body"]).sort_values(col, ascending=False, kind="mergesort").head(n)
        out[i] = [remove_code(c) for c in top["Cleaned_Body"]]
    return out


def parse_topic_answer(text: str) -> Tuple[str, str]:
    if "Topic Label:" in text and "Explanation:" in text:
        return (text.split("Topic Label:")[-1].split("Explanation:")[0].strip(), text.split("Explanation:")[-1].strip())
    return "[PARSE ERROR]", text


def describe_topics(prompts: Dict[int, str], model: str, api_key: str) -> pd.DataFrame:
    """Names the topics with an OpenAI model, called as the package's call_llm does (one user message, the API's
    default settings)."""
    from openai import OpenAI
    client = OpenAI(api_key=api_key)
    rows = []
    for topic, prompt in prompts.items():
        answer = client.chat.completions.create(model=model, messages=[{"role": "user", "content": prompt}])
        text = (answer.choices[0].message.content or "").strip()
        label, explanation = parse_topic_answer(text)
        rows.append({"topic": topic, "label": label, "explanation": explanation, "model": answer.model})
    return pd.DataFrame(rows).set_index("topic")
