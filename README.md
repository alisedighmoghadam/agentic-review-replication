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

## Results in brief

The numbers come from the files in `data/`. Each notebook shows the full tables.

### RQ1: adoption and configuration (notebooks 01–04b)

| Action | Repositories | Mature (>50 PRs) | Mature, no run on a PR | Customized (repositories) | Unchanged since setup (files) |
|---|---|---|---|---|---|
| Claude Code | 17,345 | 7,531 | 26.6% | 94.7% | 9.0% |
| Codex | 1,071 | 459 | 54.9% | 99.0% | 13.5% |
| Gemini CLI | 676 | 203 | 51.2% | 97.8% | 9.2% |
| anc95 | 491 | 125 | 64.8% | 89.8% | 42.0% |
| PR-Agent | 350 | 143 | 6.3% | 93.4% | 20.7% |
| All five | 19,933 | 8,461 | 28.9% | 94.9% | 9.7% |
| Paper, 16 Actions | | 178 | 37.1%* | 82.6% | 38.2% |

\* The paper counted mature repositories that declared an Action but had no comments from it.

- **Almost every workflow customizes the Action:** 94.9% of repositories, against 82.6% in the paper. Part of this
  comes from setup templates. For example, Claude Code's review template already sets `prompt` and `claude_args`.
- **What workflows set has changed.** The paper's most common categories were Prompt Context Augmentation (58% of
  repositories), LLM Selection (53%) and Input Settings (39%). Here they are the new Agent Permissions & Tools
  category (82%: allowed tools, sandbox and permissions) and Prompt Customization (77%). LLM Selection follows at 37%.
- **Workflows keep changing.**
  - 90% of the files changed after the Action was added (paper: 62%), with 10.1 commits after setup on average
    (paper: 4.0).
  - 62% were last changed more than a month after setup (paper: 22%).
  - The most common changes are to the triggers (53% of the changed files), the prompt (43%), the Action's version
    (41%) and the agent's permissions and tools (38%).

### RQ2: do the comments lead to code changes? (notebooks 06–07c)

A comment is **addressed** when the paper's two-stage judge, run here with Qwen3.6-27B, labels it Valid-Partially
or Valid-Fully. **Addressed by a person** also requires that a person made at least one of the commits that changed
the file after the comment (notebook 07c).

| Comments by | Comments (PRs) | Addressed | Addressed by a person (95% CI) |
|---|---|---|---|
| Claude Code | 456 (87) | 56.4% | 54.8% (45.8–63.5) |
| Codex | 402 (67) | 57.5% | 54.2% (37.6–70.0) |
| Gemini CLI | 217 (54) | 47.5% | 46.1% (36.1–56.4) |
| anc95 | 73 (5) | 0.0% | 0.0% (0.0–5.0) |
| PR-Agent | 764 (48) | 79.3% | 78.7% (61.3–89.5) |
| Humans, on the same PRs | 382 (101) | 68.1% | 64.4% (57.0–71.1) |
| Paper: the 16 Actions | | 0.9–19.2% | |
| Paper: humans | | 60.0% | |

- **Most comments now lead to changes.** People addressed 46–55% of the agentic Actions' comments and 79% of
  PR-Agent's (most of them on one PR, see below), against at most 19% for the paper's Actions. Human comments: 64%
  (paper: 60%).
- **The intervals are wide** because they allow for comments on the same PR being alike. PR-Agent's 764 comments
  come from only 48 PRs, and anc95's 73 from just 5.
- **PR-Agent's rate rests mostly on one PR.** 610 of its 764 comments come from `bocklabs/datasluice` #85, where
  people addressed 87.5% of them. On its other 47 PRs, people addressed 43.5% of 154 comments, a little below the
  agentic Actions. For the other Actions, the largest PR holds at most 19% of an Action's comments, except anc95's
  (45%, none of them addressed).
- **Bots fixing the code themselves is rare.** For at most 0.4% of comments, only bots changed the file. But many of
  the commits counted as a person's carry an AI co-author trailer (such as `Co-Authored-By: Claude`). Counting those
  as bot commits lowers Claude Code's share to 33.3% and Codex's to 41.5%.

### RQ3: which factors go with a comment being addressed? (notebooks 08–08b)

| Random Forest | Comments | Addressed | Accuracy | Macro F1 | Paper: accuracy / macro F1 |
|---|---|---|---|---|---|
| All comments | 1,944 | 71.2% | 0.822 | 0.750 | 0.886 / 0.846 |
| The Actions' comments | 1,634 | 69.6% | 0.820 | 0.764 | 0.917 / 0.647 |

- **The most important features (SHAP), for all comments:**
  1. how many earlier commits the author of the reviewed code has (more experienced authors address fewer
     comments, as in the paper);
  2. the size, before the PR, of the files the PR changes;
  3. whether the comment came from a frontier model.
- **Who wrote the comment matters much less than in the paper.** The paper's top three (a human's comment, an
  automatic trigger, a file-level Action) rank 26th, 28th and 14th here.
- **Comments with more code in them are addressed more often.** For the Actions' comments, the rate goes from 59% for
  the fifth with the least code to 78% for the fifth with the most (Table XV).
- **Comments from small models are addressed less often:** 26% against 60% (Table XIV). This mostly reflects anc95
  and Gemini's Flash models.

## Repository layout

| Path | Contents |
|---|---|
| `notebooks/` | The notebooks, numbered in the order they run, and the Python modules they import |
| `data/` | The inputs and outputs that fit in Git (see [Data](#data)) |
| `data/colab/` | The result files the Colab notebooks saved to Google Drive (`MyDrive/cisc834/`), in the same folders |
| `data/cache/` | GitHub API answers and Sun et al.'s package. Not in Git; the notebooks fill it as they run |
| `scripts/kev_gold_eval.slurm` | Notebook 05's steps as a batch job on the Queen's GPU cluster |
| `requirements.txt` | The packages for the notebooks that run locally |
| `LICENSE`, `data/LICENSE.md` | The licenses: MIT for the code, CC BY 4.0 for the data (see [License](#license)) |

## The pipeline

Each notebook starts with an introduction: its method, how long it takes, its outputs, and a list headed
**"Differences from the paper"**. The notebooks are saved with the outputs of the runs behind the results, so they
can be read without running them. Two have no saved outputs: 05 (Kev's results are in
`data/colab/kev_validation/`) and 07 (its outputs are the `data/rq2_*` files it wrote).

| Notebook | RQ | Runs on | What it does |
|---|---|---|---|
| `01_action_usage` | RQ1 | Local | Counts how often each of the 579 Actions in `data/AI_PR_Review_Tools.csv` is used (GitHub code search), picks the top 5 and lists every repository that uses them |
| `02_app_usage` | – | Local | The same for GitHub Apps. An extra outside this study's scope; it was not finished |
| `03_mature_repos` | RQ1 | Local | Keeps repositories with more than 50 PRs (GraphQL) |
| `04_action_prs` | RQ1 | Local | Lists the runs of every workflow file that uses one of the five Actions, and the PR each run was on |
| `04b_rq1_config` | RQ1 | Local | The paper's configuration analysis: what each workflow file sets for the Action, and how that changed after setup |
| `05_kev_validation` | RQ2 | GPU (Colab or cluster) | Tests Kev as the judge on the paper's 150 hand-labelled comments |
| `05b_llm_validation_colab` | RQ2 | Colab, A100 | Tests two open-weight LLMs (gpt-oss-20b, Qwen3.6-27B) as the judge on the same 150 comments, with the package's own pipeline |
| `05c_api_validation_colab` | RQ2 | Colab, CPU | Tests three API models as the judge on the same comments (optional, billed) |
| `06_pr_sample` | RQ2 | Local, no API | Stratified random sample of PRs: the same target number of comments for each Action |
| `07_rq2_comments` | RQ2 | Local | Collects the inline review comments on the sampled PRs, applies the paper's filters and builds the judge's input |
| `07b_rq2_judge_colab` | RQ2 | Colab, A100 | Labels every comment with the paper's two-stage judge and the best model from 05b; the paper's Table IX |
| `07c_rq2_fix_authors` | RQ2 | Local | Finds who made the change after each comment (a person or a bot), and recomputes 07b's tables with that split |
| `08_rq3_features` | RQ3 | Local | Computes the paper's candidate features for every comment from 07 |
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
| `github_search.py` | Every local notebook: the GitHub REST and GraphQL client (token, rate limits, retries) |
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

### Locally (notebooks 01–04b, 06, 07, 07c, 08)

1. Python 3.9 (the notebooks were run with 3.9.6 on macOS). Create an environment and install the packages:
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

Each Colab notebook clones the repository named in its settings cell (`GITHUB_REPO`, `BRANCH`) and reads its input
files from the clone. To run one on inputs you made yourself (for example after running notebook 07 again), push
them to a fork and set `GITHUB_REPO` to it. The notebooks save everything to Google Drive, under `MyDrive/cisc834/`,
and pick up where they stopped if Colab disconnects. Open a notebook in Colab, set the runtime and the secrets
(key icon, left sidebar, with notebook access on), then **Runtime → Run all**.

| Notebook | Runtime | Colab secrets | Saves to `MyDrive/cisc834/` | Reads from Drive |
|---|---|---|---|---|
| 05 | L4 or A100 GPU, or the cluster (`scripts/kev_gold_eval.slurm`) | none | `kev_validation/` | – |
| 05b | A100 GPU, High-RAM (80 GB) | `GITHUB_TOKEN` | `llm_validation/` | 05's results, if there |
| 05c | CPU | `GITHUB_TOKEN`, `DEEPSEEK_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` | `api_validation/` | 05's and 05b's results, if there |
| 07b | A100 GPU, High-RAM | `GITHUB_TOKEN` (or `GITHUB_API_KEY`) | `rq2_judge/` | 05b's `results/gold150_comparison.csv`, to pick the judge |
| 08b | CPU | `GITHUB_TOKEN` (or `GITHUB_API_KEY`) | `rq3_factors/` | 07b's labels, `rq2_judge/results/rq2_labels_<judge>.csv` |

The `GITHUB_TOKEN` secret is needed even when the repository is public, because the clone cell always sends it. Any
token that can read the repository works.

**Running a Colab notebook without the ones before it.** `data/colab/` holds the result files of this study's Colab
runs, in the folders they had under `MyDrive/cisc834/`. Copy what a notebook reads into your Drive:
- for 07b, `data/colab/llm_validation/` to `MyDrive/cisc834/llm_validation/` (or set `JUDGE_MODELS = ["qwen3.6-27b"]`);
- for 08b, `data/rq2_labels_qwen3.6-27b.csv` to `MyDrive/cisc834/rq2_judge/results/`. To reuse this study's LDA
  search instead of running it again, also copy `data/colab/rq3_factors/lda_trials_63b2f96e80.csv` to
  `MyDrive/cisc834/rq3_factors/`.

**Between Colab and the local notebooks.** 07b's labels were copied from `MyDrive/cisc834/rq2_judge/results/` to
`data/rq2_labels_qwen3.6-27b.csv`, which notebook 07c's section 7 reads. 08b's results were copied from
`MyDrive/cisc834/rq3_factors/results_fixauthors/` to `data/`.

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
| `rq3_*` tables, records and SHAP plots | 08b (copied from `MyDrive/cisc834/rq3_factors/results_fixauthors/`) | yes |
| `colab/kev_validation/` | 05: Kev-4B's and Kev-9B's labels and scores on the paper's 150 hand-labelled comments | yes |
| `colab/llm_validation/results/` | 05b: the open-weight judges' scores next to the paper's judges, per-run scores, call statistics, confusion tables, run records (Hugging Face commit, vLLM version) | yes |
| `colab/api_validation/results/` | 05c: the API judges' scores, per-run scores, spending, confusion tables, settings | yes |
| `colab/rq2_judge/` | 07b: Table IX, addressed shares, labels by file change, call statistics, run record and settings | yes |
| `colab/rq3_factors/lda_trials_63b2f96e80.csv` | 08b: the 50 trials of the LDA search | yes |

The Colab notebooks' raw files (prompts and answers, logs) stayed on Google Drive and are not in this repository.

The data was collected in December 2026. GitHub keeps workflow runs for about 400 days, so notebook 04 sees PRs from
about October 2025 onwards.

## Reproducing the results

- **To check the results**, no run is needed. Every number in this README is in a file in `data/`, and the
  notebooks show the full tables in their saved outputs.
- **From the files in Git alone**, you can rerun:
  - the judge validation: 05 and 05b on a GPU, 05c with API keys (billed; this study's run cost $10.75);
  - the RQ2 labels: 07b, on an A100;
  - the RQ3 models: 08b, on a CPU. `data/rq3_record.json` lists the package versions, settings and input checksums
    of this study's run.
- **The other notebooks need three local files that are too large for Git:** notebook 04's `action_prs.csv` and
  `action_workflow_runs.csv.gz`, and notebook 06's `rq2_pr_sample.csv`. Running 01 → 03 → 04 → 06 again makes them
  (04 alone takes several hours). The results will differ somewhat: GitHub's data changes, older runs expire, and
  repositories are deleted or made private.
- **To redo everything**, run the notebooks in this order: 01 → 03 → 04 → 04b; 05b (05 and 05c are optional);
  06 → 07 → 07b → 07c → 08 → 08b. Before 07b, push 07's outputs to your fork; before 08b, push 07c's and 08's. After
  07b, copy its labels to `data/` for 07c's section 7 (see [Setup](#on-google-colab-notebooks-05-05b-05c-07b-08b)).
- **The judge samples** (temperature 0.6, Qwen's recommended setting), and vLLM doesn't promise identical results
  on a rerun, so a new 07b run gives slightly different labels.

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
- **RQ2 judge (05, 05b, 05c):** every candidate judge was scored on the paper's 150 hand-labelled comments. On
  "addressed vs. rest", averaged over the three comment sets:

  | Judge | Score |
  |---|---|
  | deepseek-v4-pro | 94.4% |
  | **Qwen3.6-27B (the judge used here)** | **93.6%** |
  | claude-sonnet-5.5 | 92.7% |
  | gpt-4.1 → o3-mini (the paper's judge, re-scored from its package) | 91.5% |
  | gpt-6.2-sol | 89.5% |
  | DeepSeek-V3 → R1 (re-scored from the package) | 88.5% |
  | gpt-oss-20b | 82.3% |
  | Kev-9B | 80.0% |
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
- Notebook 07 keeps every comment on a sampled PR, so one PR can dominate. `bocklabs/datasluice` #85 holds 610 of
  PR-Agent's 764 RQ2 comments, 28.5% of the comments in RQ3's all-comments model and 34.0% of those in the Actions
  model. RQ3's cross-validation splits comments, not PRs, as the paper's did, so that PR's comments fall in both the
  training and the test folds. This can make the accuracy look higher than it would be on new PRs, and lift features
  that are the same for all of a PR's comments, such as the author's earlier commits.

## License

- **Code** (notebooks, Python modules, scripts): [MIT](LICENSE).
- **Data** (`data/`): [CC BY 4.0](data/LICENSE.md). Text and code taken from GitHub repositories (review comments,
  diff hunks, workflow files) stay under their authors' terms.
- Sun et al.'s replication package is not included. The notebooks download it from Zenodo, and it stays under its
  own terms.

## Reference

Sun et al. *Does AI Code Review Lead to Code Changes? A Case Study of GitHub Actions.* arXiv:2508.18771, 2025.
Replication package: [Zenodo record 19562450](https://zenodo.org/records/19562450).
