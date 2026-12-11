"""Sun et al.'s two-stage "was this review comment addressed?" judge, asked of Kev instead of a generative LLM.

Sun et al. (arXiv 2508.18771, RQ2) label each review comment in two stages, using an LLM:
  Stage 1  comment + reviewed change                -> None / General / Valid                       (prompt 3.12)
  Stage 2  Valid comment + file changes until merge -> Not / Partly / Fully Addressed, Not Enough Info (prompt 4.7)
Both stages end in a multiple-choice answer, so each becomes one Kev `choice` question:
  * instructions: the paper's task text, minus its "Output Format" part (Kev returns probabilities, not text);
  * options:      the paper's category names, described with the paper's own sentences (checked word for word);
  * state:        the paper's "Input:" block, built by the package's own describe_review / describe_code_change.
One deviation: the paper's Stage 1 also writes out the list of valid suggestions and Stage 2 judges that list. Kev
cannot write text, so Stage 2 judges the whole comment (its "Review Comment" input line is reworded to say so).
The skip rules are the package's (llm_analysis/analyze_addressed_status.py): no Stage 2 for None/General comments, and
a Valid comment whose file did not change before the merge is "2,0" (not addressed) without asking Kev.

Labels use the package's codes: "0" None, "1" General, "2,-1" Valid-Uncertain, "2,0" Valid-Unaddressed,
"2,1" Valid-Partially, "2,2" Valid-Fully. Metrics follow llm_analysis/evaluation.py (Table VII of the paper).

Command line (after `kev_setup.py all`; on a GPU node):
    python kev_judge.py gold-eval --work-dir ~/kev_work --start-server
"""
import argparse
import concurrent.futures
import csv
import importlib
import json
import re
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd
import requests

import kev_setup as ks

VALID_LABELS = ("0", "1", "2,-1", "2,0", "2,1", "2,2")
LABEL_NAMES = {"0": "None", "1": "General", "2,-1": "Valid-Uncertain", "2,0": "Valid-Unaddressed",
               "2,1": "Valid-Partially", "2,2": "Valid-Fully"}

# Sun et al.'s 150 hand-labelled comments: source -> file stem in llm_analysis/input/ and llm_analysis/labeled/(resolved)
GOLD_SETS = {
    "file_level": "sampled_file_level_review",
    "hunk_level": "sampled_patch_level_review",
    "human": "sampled_human_review",
}
SOURCE_NAMES = {"file_level": "File-level action", "hunk_level": "Hunk-level action", "human": "Human",
                "average": "Average of three"}
# The only input columns the judge reads (the package's sampled files also hold the human labels; those are dropped).
INPUT_COLUMNS = ["Comment_URL", "Diff_path", "New_path", "Body", "Diff_hunk", "Change_Until_Merged"]

# Option name (what Kev reads) -> (label code, description). The descriptions are the paper's own sentences;
# PaperPrompts checks that each appears word for word in the package's prompt text.
STAGE1_OPTIONS = {
    "Not Contain Any Issues Or Suggestions": ("0", "The review comment contains no issues or suggestions."),
    "Only Contain General Issues Or Suggestions": ("1", "The review comment only contains general issues or suggestions."),
    "Contain Valid Issues Or Suggestions": ("2", "The review comment contains at least one valid issues or suggestions."),
}
STAGE2_OPTIONS = {
    "Not Addressed": ("0", "None of the issues or suggestions have been addressed by the Subsequent Code Changes."),
    "Partly Addressed": ("1", "Some but not all issues or suggestions have been addressed."),
    "Fully Addressed": ("2", "All issues or suggestions have been addressed."),
    "Not Enough Information": ("-1", "If the code relevant to the Review Comment has been completely removed in the "
                                     "Subsequent Code Changes, and it is not possible to determine whether the removal "
                                     "was an intentional response to the comment"),
}
S1_PROB_COLUMNS = {"Not Contain Any Issues Or Suggestions": "p_none",
                   "Only Contain General Issues Or Suggestions": "p_general",
                   "Contain Valid Issues Or Suggestions": "p_valid"}
S2_PROB_COLUMNS = {"Not Addressed": "p_not_addressed", "Partly Addressed": "p_partly", "Fully Addressed": "p_fully",
                   "Not Enough Information": "p_not_enough_info"}

STAGE1_MODULE, STAGE1_TASK = "llm_analysis.extract_suggestion_prompter_3", "task_description_for_indentify_suggestion"
STAGE2_MODULE, STAGE2_TASK = "llm_analysis.analyze_addressed_prompter_4", "task_description_for_analyze_addressed"
ITEMS_LINE = "- Review Comment: A list of issues or suggestions for the above changes.\n"
COMMENT_LINE = "- Review Comment: A comment for the above changes, which may includes issues or suggestions."

# Longest input Kev-0.8B/4B/9B are validated on (model cards); Kev-27B holds to 65,536.
KEV_VALIDATED_TOKENS = 8192

OUTPUT_COLUMNS = ["source", "comment_id", "final_label", "rule", "path_prob",
                  "s1_choice", "s1_confidence", "p_none", "p_general", "p_valid", "s1_input_tokens", "s1_latency_ms",
                  "s2_choice", "s2_confidence", "p_not_addressed", "p_partly", "p_fully", "p_not_enough_info",
                  "s2_input_tokens", "s2_latency_ms", "error"]

PAPER_JUDGES = {  # name -> (Stage-1 model, Stage-2 model) as named in the package's output files
    "gpt-4.1 -> o3-mini (paper's choice)": ("openai-gpt-4.1", "openai-o3-mini"),
    "DeepSeek-V3 -> DeepSeek-R1 (open weights)": ("deepseek-v3", "deepseek-r1"),
}


# --------------------------------------------------------------------------------------------------------------------
# The paper's prompts, as Kev questions

def _cut_output_format(task: str) -> str:
    cut = task.find("\n\nOutput Format:")
    if cut < 0:
        raise ValueError("the package's prompt has no 'Output Format' section")
    return task[:cut]


def _blank(value) -> bool:
    return value is None or (not isinstance(value, str) and pd.isna(value)) or value == ""


class PaperPrompts:
    """The package's prompt text and input builders (prompts 3.12 and 4.7), turned into Kev questions and states."""

    def __init__(self, package_root):
        root = str(Path(package_root).resolve())
        sys.path.insert(0, root)
        try:
            self.p3 = importlib.import_module(STAGE1_MODULE)
            self.p4 = importlib.import_module(STAGE2_MODULE)
        finally:
            sys.path.remove(root)
        for module in (self.p3, self.p4):
            if not str(Path(module.__file__).resolve()).startswith(root):
                raise ImportError(f"{module.__name__} came from {module.__file__}, not from {root}; restart the kernel")
        task1, task2 = getattr(self.p3, STAGE1_TASK), getattr(self.p4, STAGE2_TASK)
        for options, task in ((STAGE1_OPTIONS, task1), (STAGE2_OPTIONS, task2)):
            for name, (_, description) in options.items():
                if name not in task or description not in task:
                    raise ValueError(f"option {name!r} or its description is not in the package's prompt")
        if COMMENT_LINE not in task1 or ITEMS_LINE not in task2:
            raise ValueError("the package's prompts changed: the 'Review Comment' input lines were not found")
        self.stage1_instructions = _cut_output_format(task1)
        self.stage2_instructions = _cut_output_format(task2).replace(ITEMS_LINE, COMMENT_LINE + "\n")
        self.questions1 = {"validity": {"type": "choice", "instructions": self.stage1_instructions,
                                        "criteria": {n: d for n, (_, d) in STAGE1_OPTIONS.items()}}}
        self.questions2 = {"addressed": {"type": "choice", "instructions": self.stage2_instructions,
                                         "criteria": {n: d for n, (_, d) in STAGE2_OPTIONS.items()}}}

    def stage1_state(self, row: dict) -> str:
        """The paper's Stage-1 "Input:" block (extract_suggestion.py passes the raw CSV values)."""
        return self.p3.describe_review(row["Diff_path"], row["Diff_hunk"], row["Body"])

    def stage2_state(self, row: dict) -> str:
        """The paper's Stage-2 "Input:" block, with the whole comment where the paper puts Stage 1's suggestion list."""
        new_path = "" if _blank_nan(row.get("New_path")) else row.get("New_path")
        change = "" if _blank_nan(row.get("Change_Until_Merged")) else row.get("Change_Until_Merged")
        review = self.p4.describe_review(row["Diff_path"], row["Diff_hunk"], row["Body"], row["Body"])
        return review + "\n\n" + self.p4.describe_code_change(change, row["Diff_path"], new_path)

    @staticmethod
    def no_change(row: dict) -> bool:
        """The package's 'No change happened' rule: no rename and no diff between the reviewed and merged file."""
        return _blank(row.get("New_path")) and _blank(row.get("Change_Until_Merged"))


def _blank_nan(value) -> bool:
    """pd.isna, as analyze_addressed_status.py uses for New_path / Change_Until_Merged (an empty string is kept)."""
    return value is None or (not isinstance(value, str) and pd.isna(value))


# --------------------------------------------------------------------------------------------------------------------
# Talking to Kev

class KevError(RuntimeError):
    """Kev could not be reached or answered oddly; the comment is left for a rerun."""


class KevRefused(ValueError):
    """Kev rejected the request (HTTP 422), e.g. an input over 65,536 tokens; retrying will not help."""


class KevClient:
    """POST /v1/systemone (TypeSafe's System One API, as served by `python -m kev.serve`). Thread-safe."""

    def __init__(self, base_url: str = f"http://127.0.0.1:{ks.DEFAULT_PORT}", api_key: Optional[str] = None,
                 model_name: str = "kev-latest", timeout: float = 600, retries: int = 4, backoff: float = 5):
        self.base_url = base_url.rstrip("/")
        self.api_key, self.model_name = api_key, model_name
        self.timeout, self.retries, self.backoff = timeout, retries, backoff
        self._local = threading.local()

    def _session(self) -> requests.Session:
        session = getattr(self._local, "session", None)
        if session is None:
            session = self._local.session = requests.Session()
            if self.api_key:
                session.headers["Authorization"] = f"Bearer {self.api_key}"
        return session

    def models(self) -> dict:
        r = self._session().get(self.base_url + "/v1/models", timeout=30)
        r.raise_for_status()
        return r.json()

    def ask(self, state: str, questions: dict) -> dict:
        body = {"state": state, "model": self.model_name, "questions": questions}
        last = None
        for attempt in range(self.retries + 1):
            if attempt:
                time.sleep(self.backoff * attempt)
            try:
                r = self._session().post(self.base_url + "/v1/systemone", json=body, timeout=self.timeout)
            except requests.RequestException as e:
                last = f"{type(e).__name__}: {e}"
                continue
            if r.status_code == 422:
                raise KevRefused(r.text[:1000])
            if r.status_code == 429 or r.status_code >= 500:
                last = f"HTTP {r.status_code}: {r.text[:300]}"
                continue
            if r.status_code != 200:
                raise KevError(f"HTTP {r.status_code}: {r.text[:300]}")
            try:
                return r.json()
            except ValueError as e:
                raise KevError(f"response is not JSON: {r.text[:300]}") from e
        raise KevError(f"no answer after {self.retries + 1} tries: {last}")


def check_served_model(models_json: dict, model: str) -> dict:
    """The server's own description of what it serves; raise if it is not `model`."""
    cards = models_json.get("models") or [{}]
    card = cards[0]
    if card.get("run") != model:
        raise RuntimeError(f"the server serves {card.get('run')!r}, not {model!r}")
    return card


def _answer(response: dict, question: str, options: dict) -> Tuple[str, Dict[str, float], float]:
    try:
        answer = response["answers"][question]
        choice = answer["choice"]
        probs = {k: float(v) for k, v in answer["probabilities"].items()}
    except (KeyError, TypeError, ValueError) as e:
        raise KevError(f"unexpected answer format: {str(response)[:300]}") from e
    if choice not in options:
        raise KevError(f"Kev chose {choice!r}, which is not one of the options")
    return choice, probs, float(answer.get("confidence", float("nan")))


def judge_comment(client: KevClient, prompts: PaperPrompts, row: dict, id_col: str = "Comment_URL") -> dict:
    """Label one comment. Raises KevError if Kev is unreachable; a 422 refusal is recorded as final_label 'error'."""
    out = {c: "" for c in OUTPUT_COLUMNS}
    out.update(source=row.get("source", ""), comment_id=row[id_col])
    try:
        r1 = client.ask(prompts.stage1_state(row), prompts.questions1)
    except KevRefused as e:
        out.update(final_label="error", rule="refused", error=f"stage 1: {e}")
        return out
    choice1, p1, conf1 = _answer(r1, "validity", STAGE1_OPTIONS)
    out.update({S1_PROB_COLUMNS[k]: v for k, v in p1.items() if k in S1_PROB_COLUMNS})
    out.update(s1_choice=choice1, s1_confidence=conf1, s1_input_tokens=r1.get("usage", {}).get("input_tokens", ""),
               s1_latency_ms=r1.get("latency_ms", ""))
    code1 = STAGE1_OPTIONS[choice1][0]
    if code1 != "2":
        out.update(final_label=code1, rule="not_valid", path_prob=p1[choice1])
        return out
    if prompts.no_change(row):
        out.update(final_label="2,0", rule="no_change", path_prob=p1[choice1])
        return out
    try:
        r2 = client.ask(prompts.stage2_state(row), prompts.questions2)
    except KevRefused as e:
        out.update(final_label="error", rule="refused", error=f"stage 2: {e}")
        return out
    choice2, p2, conf2 = _answer(r2, "addressed", STAGE2_OPTIONS)
    out.update({S2_PROB_COLUMNS[k]: v for k, v in p2.items() if k in S2_PROB_COLUMNS})
    out.update(s2_choice=choice2, s2_confidence=conf2, s2_input_tokens=r2.get("usage", {}).get("input_tokens", ""),
               s2_latency_ms=r2.get("latency_ms", ""), final_label="2," + STAGE2_OPTIONS[choice2][0], rule="stage2",
               path_prob=p1[choice1] * p2[choice2])
    return out


def read_judgements(path) -> pd.DataFrame:
    return pd.read_csv(path, dtype={"source": str, "comment_id": str, "final_label": str, "rule": str,
                                    "s1_choice": str, "s2_choice": str, "error": str})


def run_judge(client: KevClient, prompts: PaperPrompts, rows: pd.DataFrame, out_csv, id_col: str = "Comment_URL",
              workers: int = 4, max_failures_in_a_row: int = 5, progress_every: int = 25, log=print) -> pd.DataFrame:
    """Judge every row not yet in `out_csv`, appending one line per comment as it finishes (rerun to resume)."""
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out_csv.exists() and out_csv.stat().st_size:
        with open(out_csv, newline="", encoding="utf-8") as f:
            done = {r["comment_id"] for r in csv.DictReader(f)}
    records = [r for r in rows.to_dict("records") if str(r[id_col]) not in done]
    log(f"{len(done)} comments already judged in {out_csv.name}; {len(records)} to go")
    write_header = not done and not (out_csv.exists() and out_csv.stat().st_size)
    failures, written, started = 0, 0, time.time()
    with open(out_csv, "a", newline="", encoding="utf-8") as f, \
            concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_COLUMNS)
        if write_header:
            writer.writeheader()
        futures = {pool.submit(judge_comment, client, prompts, r, id_col): r for r in records}
        try:
            for future in concurrent.futures.as_completed(futures):
                try:
                    result = future.result()
                except KevError as e:
                    failures += 1
                    log(f"[skipped, will retry on rerun] {futures[future][id_col]}: {e}")
                    if failures >= max_failures_in_a_row:
                        raise KevError(f"{failures} failures in a row: is the Kev server still up? "
                                       "Fix it and rerun; finished comments are kept.") from e
                    continue
                failures = 0
                writer.writerow(result)
                f.flush()
                written += 1
                if written % progress_every == 0 or written == len(records):
                    log(f"{written}/{len(records)} judged ({time.time() - started:.0f} s)")
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    return read_judgements(out_csv)


# --------------------------------------------------------------------------------------------------------------------
# Gold labels and metrics (as llm_analysis/evaluation.py computes them)

def clean_comment_url(url) -> str:
    return re.sub(r"^[^h]*", "", str(url).strip()).replace(" ", "")


def load_gold(package_root) -> pd.DataFrame:
    """The 150 hand-labelled comments: the judge's input columns, plus `source` and the hand label `gold`."""
    llm = Path(package_root) / "llm_analysis"
    parts = []
    for source, stem in GOLD_SETS.items():
        inputs = pd.read_csv(llm / "input" / f"{stem}.csv", dtype={"Comment_URL": str})[INPUT_COLUMNS]
        labels = pd.read_csv(llm / "labeled" / f"(resolved){stem}.csv", dtype=str)
        labels = pd.DataFrame({"key": labels["Comment_URL"].map(clean_comment_url),
                               "gold": labels["Final Result"].str.strip()})
        part = inputs.assign(key=inputs["Comment_URL"].map(clean_comment_url)).merge(labels, on="key", how="inner")
        if len(part) != len(inputs) or part["key"].duplicated().any():
            raise ValueError(f"{stem}: {len(inputs)} inputs but {len(part)} matched labels")
        parts.append(part.drop(columns="key").assign(source=source))
    gold = pd.concat(parts, ignore_index=True)
    if not gold["gold"].isin(VALID_LABELS).all():
        raise ValueError(f"unexpected gold labels: {sorted(set(gold['gold']) - set(VALID_LABELS))}")
    return gold


def _addressed(label: str) -> str:
    return "addressed" if label in ("2,1", "2,2") else "not_addressed"


def _valid(label: str) -> str:
    return "valid" if label.startswith("2") else "not_valid"


VIEWS = ("6-class", "Stage-1 (validity)", "Stage-2 (addressing)", "Addressed vs. rest")
METRICS = ("OA", "Macro-F1")
COLUMNS = pd.MultiIndex.from_tuples([(v, m) for v in VIEWS for m in METRICS])


def _views(y_true: Sequence[str], y_pred: Sequence[str]) -> Dict[str, Tuple[List[str], List[str]]]:
    both_valid = [(t, p) for t, p in zip(y_true, y_pred) if t.startswith("2") and p.startswith("2")]
    return {
        "6-class": (list(y_true), list(y_pred)),
        "Stage-1 (validity)": ([_valid(t) for t in y_true], [_valid(p) for p in y_pred]),
        # Stage 2 is scored only on comments both the hand label and the judge call Valid, as in the paper.
        "Stage-2 (addressing)": ([_addressed(t) for t, _ in both_valid], [_addressed(p) for _, p in both_valid]),
        "Addressed vs. rest": ([_addressed(t) for t in y_true], [_addressed(p) for p in y_pred]),
    }


def accuracy(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    return sum(t == p for t, p in zip(y_true, y_pred)) / len(y_true) if len(y_true) else float("nan")


def macro_f1(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    """scikit-learn's f1_score(average='macro'): mean F1 over every label seen in either list."""
    labels = sorted(set(y_true) | set(y_pred))
    if not labels:
        return float("nan")
    scores = []
    for label in labels:
        tp = sum(t == label and p == label for t, p in zip(y_true, y_pred))
        fp = sum(t != label and p == label for t, p in zip(y_true, y_pred))
        fn = sum(t == label and p != label for t, p in zip(y_true, y_pred))
        scores.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0)
    return sum(scores) / len(scores)


def score_labels(y_true: Sequence[str], y_pred: Sequence[str]) -> Dict[Tuple[str, str], float]:
    out = {}
    for view, (t, p) in _views(y_true, y_pred).items():
        out[(view, "OA")] = accuracy(t, p)
        out[(view, "Macro-F1")] = macro_f1(t, p)
    return out


def score_by_source(pred: pd.DataFrame, gold: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Scores per source plus their average (rows), by view and metric (columns). `pred` needs comment_id and
    final_label. Like the paper, comments without a usable label are left out; `info` counts them."""
    p = pd.DataFrame({"key": pred["comment_id"].map(clean_comment_url), "final_label": pred["final_label"]})
    if p["key"].duplicated().any():
        raise ValueError("a comment has more than one prediction")
    m = gold[["Comment_URL", "gold", "source"]].assign(key=gold["Comment_URL"].map(clean_comment_url))
    m = m.merge(p, on="key", how="left")
    usable = m["final_label"].isin(VALID_LABELS)
    info = {"missing": int(m["final_label"].isna().sum()),
            "unusable": int((~usable & m["final_label"].notna()).sum()),
            "n": {s: int((usable & (m["source"] == s)).sum()) for s in GOLD_SETS}}
    m = m[usable]
    rows = []
    for source in GOLD_SETS:
        sub = m[m["source"] == source]
        scores = score_labels(list(sub["gold"]), list(sub["final_label"]))
        rows.append([scores[c] for c in COLUMNS])
    table = pd.DataFrame(rows, index=list(GOLD_SETS), columns=COLUMNS)
    table.loc["average"] = table.mean()
    return table, info


def package_output_file(out_dir, stem: str, stage1_model: str, stage2_model: str, run: int) -> Path:
    """Where the package's pipeline_for_sample.py writes one run's final labels for one comment set."""
    return (Path(out_dir) / stem /
            f"Addressed_{stage2_model}_p=4.7({run})_based_Suggestion_{stage1_model}_p=3.12({run})(f).csv")


def read_package_run(out_dir, stage1_model: str, stage2_model: str, run: int) -> Optional[pd.DataFrame]:
    """One run's final labels for all 150 comments (comment_id, final_label), or None if a comment set is missing."""
    parts = []
    for stem in GOLD_SETS.values():
        f = package_output_file(out_dir, stem, stage1_model, stage2_model, run)
        if not f.exists():
            return None
        d = pd.read_csv(f, dtype=str)
        parts.append(pd.DataFrame({"comment_id": d["Comment_URL"],
                                   "final_label": d["Resolution_Formated"].str.strip()}))
    return pd.concat(parts, ignore_index=True)


def paper_judge_scores(package_root, gold: pd.DataFrame, stage1_model: str, stage2_model: str,
                       runs: Sequence[int] = (1, 2, 3, 4, 5), out_dir=None) -> Tuple[pd.DataFrame, int]:
    """The same scores for one LLM pair, from outputs in the package's format, averaged over its runs. `out_dir`
    defaults to the package's own llm_analysis/output (the paper's runs)."""
    out_dir = Path(out_dir) if out_dir is not None else Path(package_root) / "llm_analysis" / "output"
    tables = []
    for run in runs:
        pred = read_package_run(out_dir, stage1_model, stage2_model, run)
        if pred is not None:
            tables.append(score_by_source(pred, gold)[0])
    if not tables:
        raise FileNotFoundError(f"no outputs for {stage1_model} -> {stage2_model} in {out_dir}")
    return sum(tables) / len(tables), len(tables)


def confidence_table(pred: pd.DataFrame, gold: pd.DataFrame,
                     thresholds: Sequence[float] = (0.0, 0.5, 0.7, 0.8, 0.9, 0.95)) -> pd.DataFrame:
    """If only comments whose answer path Kev is at least t sure of were auto-labelled: how many, and how accurate
    on 'addressed vs. rest'? path_prob = P(Stage-1 answer), times P(Stage-2 answer) when Stage 2 ran."""
    p = pd.DataFrame({"key": pred["comment_id"].map(clean_comment_url), "final_label": pred["final_label"],
                      "path_prob": pd.to_numeric(pred["path_prob"], errors="coerce")})
    m = gold.assign(key=gold["Comment_URL"].map(clean_comment_url)).merge(p, on="key")
    m = m[m["final_label"].isin(VALID_LABELS)]
    correct = m["gold"].map(_addressed) == m["final_label"].map(_addressed)
    rows = []
    for t in thresholds:
        keep = m["path_prob"] >= t
        rows.append({"min path_prob": t, "comments": int(keep.sum()), "coverage": keep.mean(),
                     "Addressed vs. rest OA": correct[keep].mean() if keep.any() else float("nan")})
    return pd.DataFrame(rows)


def length_report(pred: pd.DataFrame, limit: int = KEV_VALIDATED_TOKENS) -> pd.DataFrame:
    """Input sizes Kev saw per stage, and how many went past the length its model card validates."""
    rows = []
    for stage in ("s1", "s2"):
        tokens = pd.to_numeric(pred[f"{stage}_input_tokens"], errors="coerce").dropna()
        rows.append({"stage": stage, "requests": len(tokens), "median tokens": tokens.median(),
                     "max tokens": tokens.max(), f"over {limit:,}": int((tokens > limit).sum())})
    table = pd.DataFrame(rows).set_index("stage")
    table.loc["refused (422)", "requests"] = int((pred["rule"] == "refused").sum())
    return table


def comparison(kev_name: str, kev_scores: pd.DataFrame, baselines: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    """One table: every judge x source, in percent, like Table VII."""
    tables = {kev_name: kev_scores, **baselines}
    out = pd.concat(tables, names=["judge", "source"])
    out = out.rename(index=SOURCE_NAMES, level="source")
    return (out * 100).round(1)


def model_slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9.]+", "-", model).strip("-")


# --------------------------------------------------------------------------------------------------------------------
# The whole check in one call (used by the command line; the notebook runs the same steps cell by cell)

def gold_eval(work_dir, model: str = ks.DEFAULT_MODEL, start_server: bool = False, base_url: Optional[str] = None,
              port: int = ks.DEFAULT_PORT, api_key: Optional[str] = None, offline: bool = False, workers: int = 4,
              log=print) -> dict:
    work = ks.WorkDir(work_dir)
    package = ks.fetch_package(work, log=log)
    proc = None
    try:
        if start_server:
            ks.check_gpu(ks.gpu_report(work, log=log), model, log=log)
            proc = ks.start_server(work, model, port, api_key=api_key, offline=offline, log=log)
        base_url = base_url or f"http://127.0.0.1:{port}"
        card = check_served_model(ks.wait_ready(base_url, proc, api_key=api_key, log=log), model)
        log(f"Kev serves {card.get('run')} on {card.get('device')} ({card.get('backend')}, {card.get('dtype')})")
        client = KevClient(base_url, api_key=api_key)
        prompts = PaperPrompts(package)
        gold = load_gold(package)
        slug = model_slug(model)
        pred = run_judge(client, prompts, gold, work.outputs / f"kev_gold150_{slug}.csv", workers=workers, log=log)
    finally:
        ks.stop_server(proc, log=log)
    kev_scores, info = score_by_source(pred, gold)
    baselines = {name: paper_judge_scores(package, gold, s1, s2)[0] for name, (s1, s2) in PAPER_JUDGES.items()}
    table = comparison(f"Kev ({model})", kev_scores, baselines)
    report = {"model": model, "kev_ref": ks.KEV_REF, "server": card, "left_out": info,
              "finished": time.strftime("%Y-%m-%d %H:%M:%S")}
    table.to_csv(work.outputs / f"kev_gold150_{slug}_metrics.csv")
    confidence_table(pred, gold).to_csv(work.outputs / f"kev_gold150_{slug}_confidence.csv", index=False)
    (work.outputs / f"kev_gold150_{slug}_run.json").write_text(json.dumps(report, indent=2, default=str))
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        log(table.to_string())
        log(confidence_table(pred, gold).to_string(index=False))
        log(length_report(pred).to_string())
    log(f"left out of the scores: {info}")
    log(f"results in {work.outputs}")
    return {"table": table, "predictions": pred, "report": report}


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["gold-eval"])
    ap.add_argument("--work-dir", default="~/kev_work")
    ap.add_argument("--model", default=ks.DEFAULT_MODEL)
    ap.add_argument("--start-server", action="store_true", help="start Kev from work-dir/kev-env (else use --base-url)")
    ap.add_argument("--base-url", default=None, help=f"a running Kev server (default http://127.0.0.1:{ks.DEFAULT_PORT})")
    ap.add_argument("--port", type=int, default=ks.DEFAULT_PORT)
    ap.add_argument("--offline", action="store_true", help="don't contact the Hugging Face Hub (weights prefetched)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    gold_eval(a.work_dir, a.model, a.start_server, a.base_url, a.port, offline=a.offline, workers=a.workers)


if __name__ == "__main__":
    main()
