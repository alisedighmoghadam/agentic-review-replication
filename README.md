# Does AI code review lead to code changes? A replication with agentic GitHub Actions

This repository replicates Sun et al. (2025), *Does AI Code Review Lead to Code Changes? A Case Study of GitHub
Actions* ([arXiv 2508.18771](https://arxiv.org/abs/2508.18771)), for CISC 834 at Queen's University.

The paper studied 16 LLM review Actions in 178 mature repositories. It found that only 0.9–19.2% of the AI comments
led to a code change, against about 60% of human comments. Since then, agentic Actions have become common: they read
the repository, run tools and can push commits themselves. This replication asks the paper's three questions again,
with the paper's method and its replication package, about the **five most-used AI review Actions in December 2026**:

| Action | Kind | Workflow files found (notebook 01) |
|---|---|---|
| `anthropics/claude-code-action` | agentic | 25,216 |
| `openai/codex-action` | agentic | 1,536 |
| `google-github-actions/run-gemini-cli` | agentic | 1,206 |
| `anc95/ChatGPT-CodeReview` | classic LLM reviewer, one of the paper's 16 | 437 |
| `The-PR-Agent/pr-agent` | classic LLM reviewer | 388 |

**The research questions**
- **RQ1.** How are the Actions adopted, and how are they configured?
- **RQ2.** Do their review comments lead to code changes, compared with human comments on the same PRs?
- **RQ3.** Which factors go with a comment being addressed?

## Repository layout

| Path | Contents |
|---|---|
| `notebooks/` | The notebooks, numbered in the order they run, and the Python modules they import |
| `data/` | The inputs and outputs that fit in Git (see [Data](#data)) |
| `data/cache/` | GitHub API answers and Sun et al.'s package. Not in Git; the notebooks fill it as they run |
| `scripts/kev_gold_eval.slurm` | Notebook 05's steps as a batch job on the Queen's GPU cluster |
| `requirements.txt` | The packages for the notebooks that run on a Mac |

## The pipeline

Each notebook starts with an introduction: its method, how long it takes, its outputs, and a list headed
**"Differences from the paper, to report"**.

| Notebook | RQ | Runs on | What it does |
|---|---|---|---|
| `01_action_usage` | RQ1 | Mac | Counts how often each of the 579 Actions in `data/AI_PR_Review_Tools.csv` is used (GitHub code search), picks the top 5 and lists every repository that uses them |
| `02_app_usage` | – | Mac | The same for GitHub Apps. An extra outside this study's scope; it was not finished |
| `03_mature_repos` | RQ1 | Mac | Keeps repositories with more than 50 PRs (GraphQL) |
| `04_action_prs` | RQ1 | Mac | Lists the runs of every workflow file that uses one of the five Actions, and the PR each run was on |
| `04b_rq1_config` | RQ1 | Mac | The paper's configuration analysis: what each workflow file sets for the Action, and how that changed after setup |
| `05_kev_validation` | RQ2 | GPU (Colab or cluster) | Tests Kev as the judge on the paper's 150 hand-labelled comments |
| `05b_llm_validation_colab` | RQ2 | Colab, A100 | Tests two open-weight LLMs (gpt-oss-20b, Qwen3.6-27B) as the judge on the same 150 comments, with the package's own pipeline |
| `05c_api_validation_colab` | RQ2 | Colab, CPU | Tests three API models as the judge on the same comments (optional, billed) |
| `06_pr_sample` | RQ2 | Mac, no API | Stratified random sample of PRs: the same target number of comments for each Action |
| `07_rq2_comments` | RQ2 | Mac | Collects the inline review comments on the sampled PRs, applies the paper's filters and builds the judge's input |
| `07b_rq2_judge_colab` | RQ2 | Colab, A100 | Labels every comment with the paper's two-stage judge and the best model from 05b; the paper's Table IX |
| `07c_rq2_fix_authors` | RQ2 | Mac | Finds who made the change after each comment (a person or a bot), and recomputes 07b's tables with that split |
| `08_rq3_features` | RQ3 | Mac | Computes the paper's candidate features for every comment from 07 |
| `08b_rq3_model_colab` | RQ3 | Colab, CPU | LDA topics, AutoSpearman, Random Forest and SHAP; the paper's Tables XI–XVI |

How they depend on each other:

```
01 ─► 03 ─► 04 ─┬─► 04b                                   RQ1
                └─► 06 ─► 07 ─► 07b ─► 07c ─┐
                           └──────► 08 ─────┴─► 08b       RQ2, RQ3
05b ─► 07b       (05b's best model becomes 07b's judge; 05 and 05c are comparisons)
```

**The modules** in `notebooks/`:

| Module | Used by |
|---|---|
| `github_search.py` | Every Mac notebook: the GitHub REST and GraphQL client (token, rate limits, retries) |
| `action_runs.py` | 04 |
| `rq1_config.py` | 04b |
| `kev_setup.py` | 04b, 05–05c, 07, 07b, 08b: downloads Sun et al.'s replication package; installs and runs Kev for 05 |
| `kev_judge.py` | 05, 05b, 05c, 07b |
| `llm_judge.py`, `api_judge.py` | 05b and 07b; 05c |
| `pr_sampling.py` | 06 |
| `review_comments.py` | 07; its cache and file helpers are also used by 04b, 07c and 08 |
| `rq2_judge.py` | 07b and 07c |
| `fix_authors.py` | 07c |
| `rq3_features.py`, `rq3_model.py` | 08; 08b |

## Setup

### On a Mac (notebooks 01–04b, 06, 07, 07c, 08)

1. Python 3.9 (the notebooks were run with 3.9.6). Create an environment and install the packages:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
2. Put a GitHub token in a file named `.env` at the repository root:
   ```
   GITHUB_TOKEN=<your token>
   ```
   A token with no scopes is enough, since everything read is public. Leave out the `repo` scope: code search
   would also return private repositories the token can read. Without `.env`, the notebooks use `GH_TOKEN` or
   `gh auth token`. `.env` is in `.gitignore`.
3. Open a notebook in VS Code or Jupyter with this environment as the kernel, and run all cells.

Sun et al.'s replication package ([Zenodo record 19562450](https://zenodo.org/records/19562450)) is downloaded
the first time a notebook needs it, into `data/cache/rq2/sun2025/`. Every GitHub answer is cached under
`data/cache/`, so any notebook can be stopped and run again: it carries on from where it stopped. 16 GB of RAM is
enough. The large files are read in chunks.

### On Google Colab (notebooks 05, 05b, 05c, 07b, 08b)

Each Colab notebook clones this repository from GitHub, so **commit and push the files it needs first** (for
example `data/rq2_comments.csv.gz` before 07b). It saves everything to Google Drive and picks up where it stopped
if Colab disconnects.

| Notebook | Runtime | Colab secrets | Saves to |
|---|---|---|---|
| 05 | L4 or A100 GPU, or the cluster (`scripts/kev_gold_eval.slurm`) | none | `MyDrive/cisc834/kev_validation/` |
| 05b | A100 GPU, High-RAM (80 GB) | `GITHUB_TOKEN` | `MyDrive/cisc834/llm_validation/` |
| 05c | CPU | `GITHUB_TOKEN`, `DEEPSEEK_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` | `MyDrive/cisc834/api_validation/` |
| 07b | A100 GPU, High-RAM | `GITHUB_TOKEN` (or `GITHUB_API_KEY`) | `MyDrive/cisc834/rq2_judge/` |
| 08b | CPU | `GITHUB_TOKEN` (or `GITHUB_API_KEY`) | `MyDrive/cisc834/rq3_factors/` |

Between Colab and the Mac:
- After 07b, copy `MyDrive/cisc834/rq2_judge/results/rq2_labels_<judge>.csv` to `data/`. Notebook 07c's last section
  needs it. The labels used here are `data/rq2_labels_qwen3.6-27b.csv`.
- 08b reads 07b's labels from Drive, and notebooks 07c's and 08's outputs from GitHub.

## Data

The outputs of each notebook, in `data/`:

| File | Written by | In Git |
|---|---|---|
| `AI_PR_Review_Tools.csv` | input: the list of 700 AI review tools (579 Actions, 121 Apps) | yes |
| `action_usage_counts.csv`, `top5_actions_repos.csv` | 01 | yes |
| `top5_apps_query_probe.csv` | 02 | yes |
| `repo_stats.csv`, `mature_repos.csv` | 03 | yes |
| `action_workflows.csv` | 04 | yes |
| `action_prs.csv` (252 MB), `action_workflow_runs.csv.gz` (296 MB) | 04 | **no**, over GitHub's 100 MB limit |
| `rq1_adoption.csv`, `rq1_config_*.csv`, `rq1_config_files.csv.gz`, `rq1_config.json` | 04b | yes |
| `rq2_pr_sample.csv` (254 MB) | 06 | **no**, over the limit |
| `rq2_strata.csv`, `rq2_sampling_design.json` | 06 | yes |
| `rq2_comments.csv.gz`, `rq2_candidate_comments.csv.gz`, `rq2_checked_prs.csv`, `rq2_collection.json` | 07 | yes |
| `rq2_labels_qwen3.6-27b.csv` | 07b (copied from Drive) | yes |
| `rq2_exclusions.csv`, `rq2_fix_authors.csv.gz`, `rq2_fix_authors.json`, `rq2_*_fixauthors.csv`, `rq2_fix_author_by_label_*.csv` | 07c | yes |
| `rq3_features.csv.gz`, `rq3_features.json` | 08 | yes |
| `rq3_*` tables and records | 08b (on Drive, `MyDrive/cisc834/rq3_factors/`) | copied when final |

The data was collected in December 2026. GitHub keeps workflow runs for about 400 days, so notebook 04 sees PRs from
about October 2025 onwards.

## Reproducing the results

- **From the files in Git alone**, you can rerun the judge validation (05, 05b, 05c), the RQ2 labels (07b) and the
  RQ3 models (08b).
- **The other notebooks need notebook 04's local files**, which are too large for Git. Running 01 → 03 → 04 again
  makes them (04 alone takes several hours). The results will differ somewhat: GitHub's data changes, older runs
  expire, and repositories are deleted or made private.
- To redo everything, run the notebooks in this order: 01 → 03 → 04 → 04b; 05b (05 and 05c are optional); 06 → 07 →
  push → 07b → copy the labels → 07c → push → 08 → push → 08b.

## Differences from the paper

Each notebook lists its own; these are the main ones.

1. **The tools.** The five most-used Actions in December 2026, three of them agentic, instead of the paper's 16
   Actions. Only `anc95/ChatGPT-CodeReview` is in both studies.
2. **Activity** means a run of the Action's workflow on a PR (notebook 04). The paper counted comments by
   `github-actions[bot]`, but agentic Actions also post as `claude[bot]` or as a repository's own GitHub App.
3. **Sampling.** RQ2 and RQ3 use a stratified random sample of PRs with the same target per Action: 461 usable
   comments. The paper used every comment it found.
4. **The judge** is the paper's own two-stage pipeline and prompts from its package, run with an open-weight model
   (Qwen3.6-27B, one run) instead of gpt-4.1 and o3-mini, which are retired or about to be.
5. **Whose comments.** The human comments are from the same sampled PRs. Comments from other review products
   (CodeRabbit, Copilot and others) are left out, even when they appear inside an Action's run window.
6. **Who made the change.** Agentic Actions can commit fixes themselves, which the paper's Actions could not.
   Notebook 07c splits "addressed" by whether a person or a bot made the change. RQ3 counts a comment as addressed
   only if a person made at least one of the commits after it (`FIX_AUTHOR_RULE = "human"` in 08b; `"any"` gives the
   paper's rule).
7. **RQ1's parameter map** is new for these five Actions, with a tenth category, "Agent Permissions & Tools". Results
   are given per workflow file and per repository, since Claude Code's setup creates two workflow files.
8. **RQ3.** The trigger comes from the event that started the run. The model tiers "frontier" and "small" replace
   the paper's GPT-4 and GPT-3.5. The LDA search uses scikit-learn's prior range.

## Checks against the paper

Where possible, the code was first run on the paper's own data from its package:
- **RQ1 (04b):** the package's configuration code, as used here, gives all 16 of the paper's RQ1 numbers (147 of
  178 repositories customized, 68 unchanged, and so on).
- **RQ2 judge (05, 05b):** every candidate judge was scored on the paper's 150 hand-labelled comments, against
  the paper's own judges re-scored from the package (gpt-4.1 → o3-mini 91.5%, DeepSeek-V3 → R1 88.5% on "addressed
  vs. rest").
- **RQ3 features (08):** the text features and file depth match the package's values exactly, and the comment's
  added and deleted lines match for 96.7% of comments.
- **RQ3 models (08b):** AutoSpearman removes the paper's 9 features; accuracy and macro F1 are 0.886 and 0.847
  (paper: 0.886 and 0.846); the SHAP rankings correlate 0.98 with the paper's.

## Limitations

- Only public repositories, and only what GitHub's code search finds: default branches, files under 384 KB.
- Only inline review comments are judged, as in the paper. The agentic Actions' PR-level summary comments are left
  out.
- The judge was validated on the paper's 150 hand-labelled comments, which come from older Actions. It was not
  checked by hand on comments from the agentic Actions.
- RQ1 reads only the workflow file. PR-Agent and Claude Code can also be configured in files in the repository
  (`.pr_agent.toml`, `.claude/settings.json`).

## Reference

Sun et al. *Does AI Code Review Lead to Code Changes? A Case Study of GitHub Actions.* arXiv:2508.18771, 2025.
Replication package: [Zenodo record 19562450](https://zenodo.org/records/19562450).
