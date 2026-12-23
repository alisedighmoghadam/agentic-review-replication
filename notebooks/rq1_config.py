"""RQ1: how the top-5 Actions are configured in their workflow files, and how that changed.

Helper for ``04b_rq1_config.ipynb``. It follows Sun et al.'s RQ1 method and reuses their package's code:

* ``yaml_parse/parser.py`` reads a workflow file with PyYAML, flattens it, and keeps three things
  (``focus_config_data``): the workflow's triggers (``on``), the ``if:`` of the job that uses the Action, and
  everything under the step that uses it;
* ``analyze_config_file/analyze_config_file.py`` sorts the step's parameters into categories with a map per Action
  (``action_config_map.py``). It does so for the file's latest version (does it set at least one optional
  parameter?) and, if the file changed after the Action was added, for the change from the first to the latest
  version.

``paper_check`` runs this module's version of those two steps on the package's own data and must give the paper's
numbers. ``CATEGORY_RULES`` is the map for the five Actions studied here, with a tenth category for agent settings.

GitHub (GraphQL, every answer cached as gzipped JSON under ``cache_dir/<owner>/<repo>/``):

* ``ConfigData.histories``: for each workflow file, the default branch's latest commit, the file's text there, and
  the commits that changed the file (``history(path:)``, 100 a page, newest first);
* ``ConfigData.blobs``: the file's text at older commits, to find the commit that added the Action.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import math
import re
import shlex
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Set, Tuple

import pandas as pd

import review_comments as rc
import rq3_features as rf
from github_search import GitHubSearch, GitHubSearchError

# --------------------------------------------------------------------------------------------------------------------
# The Actions and the categories

CLAUDE = "anthropics/claude-code-action"
CODEX = "openai/codex-action"
GEMINI = "google-github-actions/run-gemini-cli"
ANC95 = "anc95/ChatGPT-CodeReview"
PR_AGENT = "The-PR-Agent/pr-agent"
ACTIONS = (CLAUDE, CODEX, GEMINI, ANC95, PR_AGENT)
AGENTIC = (CLAUDE, CODEX, GEMINI)

# The paper's nine categories (Table III), in its order, and a tenth for agent settings.
TASK = "Task Triggers & Modes"
INPUT = "Input Settings"
SERVICE = "LLM Service Settings"
MODEL = "LLM Selection"
HYPER = "LLM Hyperparameters"
PROMPT = "Prompt Customization"
CONTEXT = "Prompt Context Augmentation"
OUTPUT = "Output Settings"
OTHER = "Others"
AGENT = "Agent Permissions & Tools"   # not in the paper
CATEGORIES = [TASK, INPUT, SERVICE, MODEL, HYPER, PROMPT, CONTEXT, OUTPUT, OTHER, AGENT]
REQUIRED = "required"                 # keys, tokens and the like: not a customization (the package's required_item)

# The package's category names (action_config_map.py) in the paper's terms. Its task_config_parameter and
# task_trigger_parameter are the paper's one "Task Triggers & Modes".
PACKAGE_CATEGORIES = {"task_config_parameter": TASK, "task_trigger_parameter": TASK, "input_file_setting": INPUT,
                      "model_env": SERVICE, "model": MODEL, "model_parameter": HYPER, "prompt": PROMPT,
                      "prompt_setting": CONTEXT, "output_setting": OUTPUT, "other": OTHER,
                      "required_item": REQUIRED}

# What changed between the first and the latest version (the package's analyze_config_change_dimention): the
# categories, plus these four.
ACTION_REF = "Action reference (uses)"
STEP_NAME = "Step name"
TRIGGERS = "Workflow triggers (on, if)"
UNMAPPED = "Other step settings"
CHANGE_KINDS = [ACTION_REF, STEP_NAME, TRIGGERS, UNMAPPED] + CATEGORIES

# Time from the version that added the Action to the latest one, for files that changed (the paper's buckets: the
# package's data gives 50, 20 and 40 repositories with these bounds).
UNCHANGED = "unchanged"
WEEK = "within a week"      # under 7 days
MONTH = "within a month"    # 7 to 30 days
LATER = "after a month"     # over 30 days
LAST_CHANGE = [UNCHANGED, WEEK, MONTH, LATER]

# The paper's RQ1 numbers (Section IV-A), for paper_check.
PAPER_RQ1 = {"repositories": 178, "customized at least one": 147, f"set: {CONTEXT}": 103, f"set: {MODEL}": 95,
             f"set: {INPUT}": 70, "mean commits after setup": 4.0, UNCHANGED: 68, WEEK: 50, MONTH: 20, LATER: 40,
             "changed after setup": 110, f"changed: {MODEL}": 25, f"changed: {PROMPT}": 21, f"changed: {HYPER}": 13,
             f"changed: {TRIGGERS}": 50, f"changed: {ACTION_REF}": 12}

# --------------------------------------------------------------------------------------------------------------------
# The map for the five Actions

# A key, token or other secret: never a customization.
_CREDENTIAL = re.compile(r"(?:.*[_.\-])?(?:api[_\-]?key|key|token|secret|password|private[_\-]key|signing[_\-]key"
                         r"|credentials?|access[_\-]key[_\-]id)")

_RULES_SOURCE: Dict[str, List[Tuple[str, str]]] = {
    CLAUDE: [
        (r"anthropic_(federation_rule_id|organization_id|service_account_id|workspace_id|oidc_audience)",
         REQUIRED),   # how it signs in (workload identity federation), like Gemini's gcp_workload_identity_provider
        (r"allow_fork_prs|restrict_untrusted_prs", TASK),
        (r"include_comments_by_actor|exclude_comments_by_actor", INPUT),
        (r"trigger_phrase|assignee_trigger|label_trigger|mode|allowed_bots|allowed_non_write_users", TASK),
        (r"prompt|direct_prompt|override_prompt|custom_instructions", PROMPT),
        (r"claude_args:(systemprompt|appendsystemprompt|systempromptfile|appendsystempromptfile)", PROMPT),
        (r"model|anthropic_model|fallback_model|anthropic_small_fast_model|claude_model"
         r"|anthropic_default_(haiku|opus|sonnet)_model|claude_code_subagent_model", MODEL),
        (r"claude_args:(model|fallbackmodel)|settings:model", MODEL),
        (r"max_turns|timeout_minutes|max_thinking_tokens|claude_code_max_output_tokens", HYPER),
        (r"claude_args:(maxturns|maxbudgetusd|maxthinkingtokens|effort)", HYPER),
        (r"allowed_tools|disallowed_tools|mcp_config|additional_permissions|experimental_allowed_domains|plugins"
         r"|plugin_marketplaces|claude_code_disable_background_tasks|claude_code_subprocess_env_scrub", AGENT),
        (r"claude_args:(allowedtools|disallowedtools|tools|mcpconfig|strictmcpconfig|permissionmode"
         r"|dangerouslyskippermissions|allowdangerouslyskippermissions|adddir|permissionprompttool|agents|plugindir"
         r"|settingsources)", AGENT),
        (r"settings:(permissions|enableallprojectmcpservers|enabledmcpjsonservers|disabledmcpjsonservers|sandbox"
         r"|mcpservers)", AGENT),
        (r"use_bedrock|use_vertex|use_foundry|anthropic_base_url|anthropic_bedrock_base_url"
         r"|anthropic_vertex_project_id|cloud_ml_region|aws_region|claude_code_use_bedrock|claude_code_use_vertex",
         SERVICE),
        (r"use_sticky_comment|track_progress|include_fix_links|use_commit_signing|base_branch|branch_prefix"
         r"|branch_name_template|display_report|classify_inline_comments", OUTPUT),
        (r"claude_args:(outputformat|jsonschema|includepartialmessages)"
         r"|settings:(includecoauthoredby|outputstyle|attribution)", OUTPUT),
        (r"bot_id|bot_name|path_to_claude_code_executable|path_to_bun_executable|show_full_output|claude_env"
         r"|claude_args|settings", OTHER),
        (r"claude_args:(debug|verbose|settings)|settings:(env|hooks|cleanupperioddays|statusline)", OTHER),
        (r"otel_.+|claude_code_enable_telemetry|claude_code_enhanced_telemetry_beta|disable_telemetry"
         r"|disable_error_reporting|claude_code_disable_nonessential_traffic|claude_code_disable_experimental_betas"
         r"|disable_prompt_caching|api_timeout_ms", OTHER),
    ],
    CODEX: [
        (r"github[-_]oidc|identity[-_]provider[-_]id|oidc[-_]audience|service[-_]account[-_]id", REQUIRED),  # sign-in
        (r"allow[-_]users|allow[-_]bots|allow[-_]bot[-_]users", TASK),
        (r"prompt|prompt[-_]file", PROMPT),
        (r"model|codex[-_]args:(model|m|c/model)", MODEL),
        (r"effort|codex[-_]args:c/(model_reasoning_effort|model_reasoning_summary|model_verbosity"
         r"|model_max_output_tokens|reasoning/effort)", HYPER),
        (r"sandbox|safety[-_]strategy|codex[-_]user|permission[-_]profile", AGENT),
        (r"codex[-_]args:(sandbox|s|fullauto|dangerouslybypassapprovalsandsandbox|yolo|search|adddir"
         r"|c/web_search|c/web_search_request)", AGENT),
        (r"codex[-_]args:c/(sandbox_mode|approval_policy|sandbox_workspace_write/.*|mcp_servers/.*|tools/.*"
         r"|shell_environment_policy/.*)", AGENT),
        (r"responses[-_]api[-_]endpoint|codex[-_]args:(oss|ossprovider|c/model_provider|c/model_providers/.*)",
         SERVICE),
        (r"output[-_]file|output[-_]schema|output[-_]schema[-_]file"
         r"|codex[-_]args:(outputschema|json|outputlastmessage|o)", OUTPUT),
        (r"codex[-_]args:(image|i)", INPUT),
        (r"working[-_]directory|codex[-_]version|codex[-_]home|codex[-_]args"
         r"|codex[-_]args:(skipgitrepocheck|profile|p|cd|ephemeral)", OTHER),
    ],
    GEMINI: [
        (r"gcp_workload_identity_provider|gcp_service_account", REQUIRED),   # how it signs in, like role-to-assume
        (r"gcp_project_id|gcp_location|use_vertex_ai|use_gemini_code_assist|gcp_token_format"
         r"|gcp_access_token_scopes|google_cloud_project|google_cloud_location|google_genai_use_vertexai"
         r"|google_genai_use_gca", SERVICE),
        (r"gemini_model|settings:model|settings:model/(name|model)|gemini_args:(model|m)", MODEL),
        (r"settings:(maxsessionturns|model/maxsessionturns|model/thinkinglevel)", HYPER),
        (r"prompt", PROMPT),
        (r"extensions|settings:(tools|coretools|excludetools|allowedtools|mcpservers|mcp|sandbox|autoaccept"
         r"|security|allowmcpservers|excludemcpservers)|gemini_cli_trust_workspace|gemini_cli_auto_approve", AGENT),
        (r"gemini_args:(yolo|y|approvalmode|sandbox|s|allowedtools|allowedmcpservernames|extensions|e"
         r"|includedirectories)", AGENT),
        (r"settings:(context|contextfilename)", CONTEXT),
        (r"github_pr_number|github_issue_number", INPUT),
        (r"gemini_cli_version|gemini_debug|upload_artifacts|use_pnpm|workflow_name|settings|gemini_args"
         r"|settings:(telemetry|general|ui|usagestatisticsenabled|privacy|checkpointing)"
         r"|gemini_args:(debug|d|outputformat|o)", OTHER),
    ],
    ANC95: [   # the package's map for this Action, plus NLP_LANGUAGE (the paper's Table III example)
        (r"max_patch_length|ignore_patterns|include_patterns", INPUT),
        (r"azure_api_version|openai_api_endpoint", SERVICE),
        (r"model|azure_deployment", MODEL),
        (r"top_p|temperature|max_tokens", HYPER),
        (r"prompt", PROMPT),
        (r"language|nlp_language", CONTEXT),
        (r"use_github_models", SERVICE),
        (r"log_level", OTHER),
    ],
    PR_AGENT: [   # environment variables named section.key (or SECTION__KEY), lowercased
        (r"github_action(_config)?\.enable_output|artifact_instructions|artifact_path", OUTPUT),
        (r"github_action(_config)?\..+", TASK),
        (r"config\.(model|model_weak|model_reasoning|model_turbo|fallback_models)", MODEL),
        (r"config\.(temperature|custom_model_max_tokens|max_model_tokens|max_output_tokens|reasoning_effort"
         r"|seed)", HYPER),
        (r"(openai|azure|azure_ad|litellm|ollama|vertexai|aws|bedrock|huggingface|anthropic|gemini"
         r"|google_ai_studio|openrouter|deepseek|groq|xai|mistral|watsonx)\..+", SERVICE),
        (r"openai_(api_base|base_url)|aws_region_name|aws_use_imds|vertexai_(location|project)", SERVICE),
        (r".+\.extra_instructions", PROMPT),
        (r"config\.(response_language|language|repo_context_files|repo_context_max_lines"
         r"|repo_context_from_default_branch)", CONTEXT),
        (r"ignore\..+|config\.(patch_extra_lines_before|patch_extra_lines_after|large_patch_policy"
         r"|max_description_tokens|max_commits_tokens|enable_large_pr_handling)", INPUT),
        (r"config\.(publish_output|publish_output_progress|publish_output_no_suggestions|persistent_inline_comments)"
         r"|pr_(reviewer|code_suggestions|description|update_changelog|add_docs|questions|test|improve_component"
         r"|similar_issue|help|help_docs|generate_labels|custom_labels)\..+", OUTPUT),
        (r"config\.(verbosity_level|log_level|ai_timeout|git_provider|output_relevant_configurations"
         r"|config_branch|extra_config_url|retry_same_model_on_timeout|propagate_tool_errors)"
         r"|pr_agent_config_branch|pr_agent_extra_config_url|num_retries", OTHER),
    ],
}
CATEGORY_RULES: Dict[str, List[Tuple[re.Pattern, str]]] = {
    a: [(re.compile(p), c) for p, c in rules] for a, rules in _RULES_SOURCE.items()}


def normalize(action: str, name: str) -> str:
    """A parameter's name as the rules expect it: lowercased; for PR-Agent, SECTION__KEY and section-key (the
    package's flattening turns the dot in "section.key" into "-") both become section.key."""
    n = str(name).strip().lower()
    if action.lower() == PR_AGENT.lower():
        n = n.replace("__", ".").replace("-", ".")
    return n


class CategoryMap:
    """category(action, name, env) -> one of CATEGORIES, REQUIRED, or None (not in the map). ``env``: the name is
    one of the step's environment variables (env:), not one of its inputs (with:)."""

    def category(self, action: str, name: str, env: bool = False) -> Optional[str]:
        raise NotImplementedError


class RulesMap(CategoryMap):
    """This study's map: secrets first, then the Action's rules (CATEGORY_RULES), first match wins. For the agentic
    Actions, a step environment variable that no rule names gets ``agent_env`` (default: Prompt Context
    Augmentation). The agent inherits the step's environment, and workflows use such variables to hand the prompt
    the PR's number, title, changed files and so on. None leaves them out, as the paper's map left out names it did
    not list."""

    def __init__(self, rules: Optional[Dict[str, List[Tuple[re.Pattern, str]]]] = None,
                 agent_env: Optional[str] = CONTEXT):
        self.rules = {a.lower(): r for a, r in (rules or CATEGORY_RULES).items()}
        self.agent_env = agent_env
        self.agentic = {a.lower() for a in AGENTIC}

    def category(self, action: str, name: str, env: bool = False) -> Optional[str]:
        n = normalize(action, name)
        if _CREDENTIAL.fullmatch(n):
            return REQUIRED
        for pattern, cat in self.rules.get(action.lower(), []):
            if pattern.fullmatch(n):
                return cat
        if env and self.agent_env and action.lower() in self.agentic:
            return self.agent_env
        return None


class PackageMap(CategoryMap):
    """The package's map (action_config_map.config_map_for_required): exact, case-sensitive names."""

    ALIASES = {"freeedcom/ai-codereviewer": "aidar-freeed/ai-codereviewer"}

    def __init__(self, config_map: Dict[str, Dict[str, str]]):
        self.map = config_map

    def category(self, action: str, name: str, env: bool = False) -> Optional[str]:
        cat = self.map.get(self.ALIASES.get(action, action), {}).get(name)
        return None if cat is None else PACKAGE_CATEGORIES[cat]


# --------------------------------------------------------------------------------------------------------------------
# Settings that agentic Actions take inside one input (claude_args, codex-args, settings): split into their parts

def _flag(token: str) -> str:
    return re.sub(r"[^a-z0-9]", "", token.lower())


def _tokens(value: str) -> List[str]:
    """The words of a command line. A JSON array is read as the list of words. A quoted word that starts with "-"
    and holds spaces (an expression such as ``${{ x && '--model opus --effort high' }}``) is split again, and a flag
    written right after an expression's ``}}`` is a word of its own."""
    words = None
    if value.strip().startswith("["):
        try:
            arr = json.loads(value)
            words = [str(w) for w in arr] if isinstance(arr, list) else None
        except ValueError:
            words = None
    if words is None:
        value = re.sub(r"\}\}(?=\S)", "}} ", value)    # "${{ … }}--flag": the flag after an expression
        try:
            words = shlex.split(value, comments=True)
        except ValueError:      # unbalanced quotes
            words = value.split()
    out = []
    for w in words:
        out += w.split() if w.startswith("-") and re.search(r"\s", w) else [w]
    return out


def _cli_flags(value, config_flags: Tuple[str, ...] = ()) -> Dict[str, str]:
    """{flag: value} for the flags in a command-line string. ``config_flags`` (e.g. Codex's -c / --config) take
    key=value and give "c/<key>" (dots in the key become "/")."""
    out: Dict[str, str] = {}
    if not isinstance(value, str):
        return out
    tokens = _tokens(value)
    for i, tok in enumerate(tokens):
        if not tok.startswith("-") or tok in ("-", "--") or re.fullmatch(r"-\d+(\.\d+)?", tok):
            continue
        name, _, inline = tok.partition("=")
        following = tokens[i + 1] if i + 1 < len(tokens) and not tokens[i + 1].startswith("-") else ""
        val = inline or following
        if name in config_flags:
            key = val.split("=", 1)[0].strip().lower().replace(".", "/")
            if key:
                out[f"c/{key}"] = val.split("=", 1)[1] if "=" in val else ""
            continue
        if name == "-C":      # Codex: the directory to work in (-c is --config)
            out["cd"] = val
            continue
        out[_flag(name)] = val
    return out


def _json_object(value) -> Optional[dict]:
    if isinstance(value, dict):
        return value
    if not isinstance(value, str) or not value.strip().startswith("{"):
        return None           # a path to a settings file, or not JSON
    try:
        obj = json.loads(value)
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def claude_args_parts(value) -> Dict[str, str]:
    return _cli_flags(value)


def codex_args_parts(value) -> Dict[str, str]:
    return _cli_flags(value, config_flags=("-c", "--config"))


def claude_settings_parts(value) -> Dict[str, object]:
    obj = _json_object(value)
    return {} if obj is None else {_flag(k): v for k, v in obj.items()}


def gemini_settings_parts(value) -> Dict[str, object]:
    """Top-level keys; a "model" object gives model/<key> (e.g. model/name, model/maxsessionturns)."""
    obj = _json_object(value)
    out: Dict[str, object] = {}
    for k, v in (obj or {}).items():
        name = _flag(k)
        if name == "model" and isinstance(v, dict):
            out.update({f"model/{_flag(k2)}": v2 for k2, v2 in v.items()})
        else:
            out[name] = v
    return out


EXPANDERS: Dict[str, Dict[str, Callable]] = {
    CLAUDE: {"claude_args": claude_args_parts, "settings": claude_settings_parts},
    CODEX: {"codex-args": codex_args_parts, "codex_args": codex_args_parts},
    GEMINI: {"settings": gemini_settings_parts, "gemini_args": claude_args_parts},
}

# --------------------------------------------------------------------------------------------------------------------
# One version of a workflow file

_STEP_PARAM = re.compile(r"\.steps\[i\]\.(?:with|env)\.")
_STEP_ENV = re.compile(r"\.steps\[i\]\.env\.")


def uses_spelling(text: Optional[str], action: str) -> Optional[str]:
    """The Action's name as an uncommented ``uses:`` line writes it (``owner/repo`` with that line's capitals), or
    None if no such line. A ``@ref`` or ``/sub/path`` may follow."""
    if not text:
        return None
    pattern = re.compile(rf"\buses:\s*['\"]?({re.escape(action)})(?=[@/\s'\"]|$)", re.IGNORECASE)
    for line in text.splitlines():
        m = pattern.search(line)
        if m and "#" not in line[:m.start()]:
            return m.group(1)
    return None


def load_package_parser(package_root):
    """The package's yaml_parse/parser.py, imported from its file."""
    path = Path(package_root) / "yaml_parse" / "parser.py"
    spec = importlib.util.spec_from_file_location("sun2025_yaml_parser", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_package_map(package_root) -> Dict[str, Dict[str, str]]:
    path = Path(package_root) / "analyze_config_file" / "action_config_map.py"
    spec = importlib.util.spec_from_file_location("sun2025_action_config_map", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.config_map_for_required


def focus(text: Optional[str], mention: str, parser) -> Optional[dict]:
    """The package's focused configuration of one version: ``on`` keys, the job's ``if`` and the step's keys, with
    the job's name and the step's index replaced (jobs.jobName.steps[i]...). None if it can't be parsed (the
    package's fail_to_parse)."""
    flat = parser.get_config_data(text if text is not None else "No content found")
    if flat is None:
        return None
    return parser.focus_config_data(flat, mention)


def expand(action: str, focused: dict) -> dict:
    """``focused`` with each combined input (claude_args, codex-args, settings) replaced by its parts, written as
    "<key>:<part>". An input with no part that can be read stays as it is."""
    expanders = {k.lower(): f for k, f in EXPANDERS.get(action, {}).items()}
    out = {}
    for key, value in focused.items():
        end = key.split(".")[-1]
        fn = expanders.get(end.lower()) if _STEP_PARAM.search(key) else None
        parts = fn(value) if fn else {}
        if parts:
            out.update({f"{key}:{part}": v for part, v in parts.items()})
        else:
            out[key] = value
    return out


def parameter_name(key: str) -> str:
    """What the map looks up: the last part of the flattened key (the package's ``split(".")[-1]``)."""
    return key.split(".")[-1]


def is_env(key: str) -> bool:
    return bool(_STEP_ENV.search(key))


def step_parameters(config: dict) -> List[str]:
    """The step's inputs ("with:<name>") and environment variables ("env:<name>"), for the checks."""
    return sorted({("env:" if is_env(k) else "with:") + parameter_name(k) for k in config if _STEP_PARAM.search(k)})


def split_parameter(p: str) -> Tuple[str, bool]:
    """"env:NAME" -> ("NAME", True); "with:name" -> ("name", False)."""
    via, _, name = p.partition(":")
    return name, via == "env"


def categories(config: dict, action: str, cmap: CategoryMap) -> Set[str]:
    """The categories of the optional parameters set, as the package's analyze_final_config_dimention: every focused
    key whose last part is in the map, required items left out."""
    cats = {cmap.category(action, parameter_name(k), is_env(k)) for k in config}
    return {c for c in cats if c not in (None, REQUIRED)}


def change_kinds(before: dict, after: dict, action: str, cmap: CategoryMap, parser) -> Tuple[Set[str], List[str]]:
    """What changed from ``before`` to ``after``, as the package's analyze_config_change_dimention: the Action's
    reference, the step's name, the triggers (on, if), settings not in the map, and the categories. Also returns the
    changed keys' names."""
    kinds: Set[str] = set()
    names = []
    for diff in parser.compare_configs(before, after):
        key = diff[0]
        end = parameter_name(key)
        names.append(end)
        if end == "uses":
            kinds.add(ACTION_REF)
        elif end == "name":
            kinds.add(STEP_NAME)
        elif key.startswith("on") or end == "if":
            kinds.add(TRIGGERS)
        else:
            cat = cmap.category(action, end, is_env(key))
            if cat is None:
                kinds.add(UNMAPPED)
            elif cat != REQUIRED:
                kinds.add(cat)
    return kinds, sorted(set(names))


def declared_events(config: dict) -> List[str]:
    """The events in the workflow's ``on``, from the focused configuration."""
    events: Set[str] = set()
    for key, value in config.items():
        if key == "on":
            if isinstance(value, str):
                events.add(value)
            elif isinstance(value, list):
                events.update(str(v) for v in value)
        elif key.startswith("on."):
            events.add(key.split(".")[1])
    return sorted(events)


def last_change(commits_after_setup: Optional[int], days: Optional[float]) -> Optional[str]:
    if commits_after_setup is None:
        return None
    if commits_after_setup == 0:
        return UNCHANGED
    if days is None:
        return None
    if days < 7:
        return WEEK
    if days <= 30:
        return MONTH
    return LATER


def whole_days(start: Optional[str], end: Optional[str]) -> Optional[int]:
    t0, t1 = rc.parse_time(start), rc.parse_time(end)
    if t0 is None or t1 is None:
        return None
    return int((t1 - t0).total_seconds() // 86400)


# --------------------------------------------------------------------------------------------------------------------
# The paper's numbers from its package's data

def paper_check(package_root, parser=None) -> pd.DataFrame:
    """This module's final-configuration and change analysis on the package's own data (code_diff_stats.csv, 178
    mature repositories), with the package's map, next to the numbers in the paper's Section IV-A."""
    root = Path(package_root)
    parser = parser or load_package_parser(root)
    cmap = PackageMap(load_package_map(root))
    mentions = sorted(cmap.map) + list(PackageMap.ALIASES)
    valid: Set[str] = set()
    for action in cmap.map:
        f = root / "_data" / action.replace("/", "_") / "crawled_data" / "repo_mentioning(pr>=50).csv"
        if f.exists() and f.stat().st_size > 5:
            valid |= set(pd.read_csv(f, usecols=["Repository"])["Repository"])
    stats = pd.read_csv(root / "analyze_config_file" / "data" / "code_diff_stats.csv")
    stats = stats[stats["Repository"].isin(valid)]
    counts: Counter = Counter()
    for _, row in stats.iterrows():
        mention = next((m for m in mentions if m in row["Last_Commit_Content"]), None)
        counts["repositories"] += 1
        last = focus(row["Last_Commit_Content"], mention, parser) if mention else None
        cats = categories(last, mention, cmap) if last is not None else set()
        counts["customized at least one"] += bool(cats)
        for c in cats:
            counts[f"set: {c}"] += 1
        mods, days = int(row["Modification_Count"]), int(row["Time_Difference_(Days)"])
        counts["commits after setup"] += mods
        counts[last_change(mods, days)] += 1
        if mods > 0:
            counts["changed after setup"] += 1
            first = focus(row["Initial_Commit_Content"], mention, parser) if mention else None
            if first is not None and last is not None:
                kinds, _ = change_kinds(first, last, mention, cmap, parser)
                for k in kinds:
                    counts[f"changed: {k}"] += 1
    counts["mean commits after setup"] = round(counts["commits after setup"] / max(counts["repositories"], 1), 1)
    rows = [{"measure": k, "paper": v, "this code": counts.get(k, 0)} for k, v in PAPER_RQ1.items()]
    out = pd.DataFrame(rows, dtype=object)
    out["same"] = [a == b for a, b in zip(out["paper"], out["this code"])]
    return out


# --------------------------------------------------------------------------------------------------------------------
# GitHub, cached

HISTORY_FILES_PER_QUERY = 20   # workflow files per GraphQL query (a query that fails is split in two)
BLOBS_PER_QUERY = 25           # older versions per GraphQL query
HISTORY_PAGE = 100             # commits per page of history(path:)
MAX_HISTORY_PAGES = 30         # 3,000 commits; a file with more is flagged history_complete = False
SECONDS_PER_QUERY = 2.0        # rough, for the time estimate (pacing 0.75 s plus GitHub's answer)
_ALIAS = re.compile(r"^[rpb]\d+$")
ABSENT = rf.ABSENT


def _sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()


def graphql_batches(client: GitHubSearch, todo: list, size: int, build: Callable, pick: Callable, store: Callable,
                    log=print, what: str = "items") -> int:
    """Run ``todo`` through GraphQL ``size`` at a time (rq3_features' rule). ``build(batch)`` writes one alias per
    item (r0, p1, b2, ...); ``pick(data, i)`` returns item i's node. ``store(item, node, error, keep)`` gets ABSENT
    when the item could not be looked up. A query that fails as a whole is split in two, down to single items. An
    item that GitHub refuses (4xx) or whose part of the answer has an error is stored as unavailable; one that fails
    on server errors after the retries is not kept (keep=False), so the next run tries it again. Returns the number
    of queries."""
    queue = [todo[i:i + size] for i in range(0, len(todo), size)]
    queries = 0
    if todo:
        log(f"    {len(todo):,} {what} to look up (~{len(queue):,} GraphQL queries)")
    while queue:
        batch = queue.pop(0)
        queries += 1
        try:
            body = client.graphql(build(batch), max_retries=2)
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
                store(batch[0], ABSENT, str(exc)[:200], rc._permanent(exc) or exc.status == 200)
            continue
        errors = {}
        for e in body.get("errors") or []:
            alias = next((str(x) for x in e.get("path") or [] if _ALIAS.match(str(x))), None)
            if alias is not None:
                errors[int(alias[1:])] = e.get("type") or e.get("message") or "error"
        for i, item in enumerate(batch):
            if i in errors:
                store(item, ABSENT, errors[i], True)
            else:
                store(item, pick(data, i), "", True)
    return queries


def _repo_args(repo: str) -> str:
    owner, name = repo.split("/", 1)
    return f"owner: {json.dumps(owner)}, name: {json.dumps(name)}"


_BLOB_FIELDS = "__typename ... on Blob { isBinary isTruncated text }"
_HISTORY_FIELDS = "totalCount pageInfo { hasNextPage endCursor } nodes { oid committedDate authoredDate }"


class ConfigData:
    """The workflow files' histories and versions, cached under ``cache_dir/<owner>/<repo>/``."""

    def __init__(self, client: Optional[GitHubSearch], cache_dir, log=print):
        self.client = client
        self.cache = rc.Cache(cache_dir)
        self.files = rc.GitHubData(client, cache_dir)   # REST, for texts GraphQL truncates and for action.yml
        self.log = log
        self.queries = 0

    # ---- cache paths
    def history_path(self, repo: str, path: str) -> Path:
        return self.cache.path(repo, "history", _sha1(path) + ".json.gz")

    def blob_path(self, repo: str, sha: str, path: str) -> Path:
        return self.cache.path(repo, "blobs", sha, _sha1(path) + ".json.gz")

    def history(self, repo: str, path: str) -> Optional[dict]:
        return self.cache.get(self.history_path(repo, path))

    def blob(self, repo: str, sha: str, path: str) -> Optional[dict]:
        return self.cache.get(self.blob_path(repo, sha, path))

    def _need_client(self):
        if self.client is None:
            raise RuntimeError("no GitHub client: this ConfigData reads the cache only")

    def _text(self, repo: str, sha: str, path: str, node) -> dict:
        """A Blob node as {"status", "text"}; a truncated (large) text comes whole from the REST API."""
        if node is None:
            return {"status": "missing"}
        if node.get("__typename") != "Blob":
            return {"status": "unavailable", "error": str(node.get("__typename"))}
        if node.get("isBinary"):
            return {"status": "unavailable", "error": "binary"}
        if node.get("isTruncated"):
            full = self.files.file(repo, sha, path)
            return ({"status": "ok", "text": full["text"]} if full["status"] == "ok"
                    else {"status": "unavailable", "error": full.get("error", full["status"])})
        return {"status": "ok", "text": node.get("text") or ""}

    # ---- histories (and the latest version)
    def histories(self, items: Iterable[Tuple[str, str]]) -> None:
        """Fetch and cache what is not cached yet for each (repo, workflow path)."""
        todo = [it for it in dict.fromkeys(items) if not self.history_path(*it).exists()]
        if not todo:
            return
        self._need_client()
        paging: Dict[Tuple[str, str], dict] = {}

        def build(batch):
            parts = []
            for i, (repo, path) in enumerate(batch):
                p = json.dumps(path)
                parts.append(f"r{i}: repository({_repo_args(repo)}) {{ defaultBranchRef {{ name target {{ oid "
                             f"... on Commit {{ committedDate file(path: {p}) {{ object {{ {_BLOB_FIELDS} }} }} "
                             f"history(first: {HISTORY_PAGE}, path: {p}) {{ {_HISTORY_FIELDS} }} }} }} }} }}")
            return "query {\n" + "\n".join(parts) + "\n}"

        def pick(data, i):
            return ABSENT if data is None else data.get(f"r{i}")

        def store(item, node, error, keep):
            repo, path = item
            stamp = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            if node is ABSENT:
                rec = {"status": "unavailable", "error": error or "not looked up"}
            elif node is None:
                rec = {"status": "unavailable", "error": "repository not found"}
            elif not node.get("defaultBranchRef") or not (node["defaultBranchRef"].get("target") or {}).get("oid"):
                rec = {"status": "unavailable", "error": "no default branch"}
            else:
                ref = node["defaultBranchRef"]
                target = ref["target"]
                entry = target.get("file")
                final = self._text(repo, target["oid"], path, (entry or {}).get("object") if entry else None)
                hist = target.get("history") or {}
                rec = {"status": "ok" if final["status"] == "ok" else
                       ("file deleted" if final["status"] == "missing" else "unavailable"),
                       "default_branch": ref.get("name"), "tip": target["oid"], "tip_date": target.get("committedDate"),
                       "final": final, "total": hist.get("totalCount"),
                       "commits": [[n["oid"], n.get("committedDate"), n.get("authoredDate")]
                                   for n in hist.get("nodes") or []],
                       "history_complete": True, "fetched_at": stamp}
                if final["status"] not in ("ok", "missing"):
                    rec["error"] = final.get("error")
                page = hist.get("pageInfo") or {}
                if page.get("hasNextPage"):
                    rec["_cursor"], rec["_pages"] = page.get("endCursor"), 1
                    paging[item] = rec
                    return
            if keep:
                self.cache.put(self.history_path(repo, path), rec)

        self.queries += graphql_batches(self.client, todo, HISTORY_FILES_PER_QUERY, build, pick, store, self.log,
                                        "workflow files' histories")
        self._page(paging)

    def _page(self, paging: Dict[Tuple[str, str], dict]) -> None:
        """The rest of the long histories, page by page; each record is cached when its last page is in."""
        while paging:
            items = list(paging)

            def build(batch):
                parts = []
                for i, (repo, path) in enumerate(batch):
                    rec = paging[(repo, path)]
                    parts.append(f"p{i}: repository({_repo_args(repo)}) {{ object(oid: {json.dumps(rec['tip'])}) {{ "
                                 f"... on Commit {{ history(first: {HISTORY_PAGE}, after: {json.dumps(rec['_cursor'])}, "
                                 f"path: {json.dumps(path)}) {{ {_HISTORY_FIELDS} }} }} }} }}")
                return "query {\n" + "\n".join(parts) + "\n}"

            def pick(data, i):
                repo_node = None if data is None else data.get(f"p{i}")
                return ABSENT if repo_node is None else ((repo_node.get("object") or {}).get("history") or ABSENT)

            def store(item, node, error, keep):
                rec = paging.pop(item)
                done = True
                if node is ABSENT:
                    rec["history_complete"] = False
                    rec["history_error"] = error or "page not found"
                    if not keep:
                        return   # server trouble: not cached, the next run starts this file again
                else:
                    rec["commits"] += [[n["oid"], n.get("committedDate"), n.get("authoredDate")]
                                       for n in node.get("nodes") or []]
                    page = node.get("pageInfo") or {}
                    rec["_pages"] += 1
                    if page.get("hasNextPage"):
                        if rec["_pages"] < MAX_HISTORY_PAGES:
                            rec["_cursor"] = page.get("endCursor")
                            paging[item] = rec
                            done = False
                        else:
                            rec["history_complete"] = False
                if done:
                    rec.pop("_cursor", None)
                    rec.pop("_pages", None)
                    self.cache.put(self.history_path(*item), rec)

            self.queries += graphql_batches(self.client, items, HISTORY_FILES_PER_QUERY, build, pick, store,
                                            self.log, "pages of long histories")

    # ---- older versions
    def blobs(self, items: Iterable[Tuple[str, str, str]]) -> None:
        """Fetch and cache the text of each (repo, commit, path) not cached yet."""
        todo = [it for it in dict.fromkeys(items) if not self.blob_path(*it).exists()]
        if not todo:
            return
        self._need_client()

        def build(batch):
            parts = [f"b{i}: repository({_repo_args(repo)}) {{ object(expression: {json.dumps(sha + ':' + path)}) "
                     f"{{ {_BLOB_FIELDS} }} }}" for i, (repo, sha, path) in enumerate(batch)]
            return "query {\n" + "\n".join(parts) + "\n}"

        def pick(data, i):
            repo_node = None if data is None else data.get(f"b{i}")
            return ABSENT if repo_node is None else repo_node.get("object")

        def store(item, node, error, keep):
            repo, sha, path = item
            rec = ({"status": "unavailable", "error": error or "repository not found"} if node is ABSENT
                   else self._text(repo, sha, path, node))
            if keep:
                self.cache.put(self.blob_path(repo, sha, path), rec)

        self.queries += graphql_batches(self.client, todo, BLOBS_PER_QUERY, build, pick, store, self.log,
                                        "older versions of workflow files")

    # ---- the version that added the Action
    def _initial_state(self, repo: str, path: str, action: str) -> Optional[dict]:
        rec = self.history(repo, path)
        if not rec or rec.get("status") != "ok" or not rec.get("commits"):
            return None
        if uses_spelling(rec["final"].get("text"), action) is None:
            return None
        return {"commits": list(reversed(rec["commits"])), "final": rec["final"]["text"]}   # oldest first

    def initial_versions(self, files: Iterable[Tuple[str, str, str]], first_round: int = 1,
                         later_rounds: int = 5) -> None:
        """For each (repo, path, action), fetch older versions, oldest first, until one uses the Action. The newest
        commit's version is the latest text, which is known. A round fetches ``first_round`` versions per file, then
        ``later_rounds``; versions already cached cost nothing."""
        state = {}
        for repo, path, action in files:
            s = self._initial_state(repo, path, action)
            if s is not None and len(s["commits"]) > 1:
                state[(repo, path, action)] = dict(s, i=0)
        k = first_round
        while state:
            wanted = []
            for (repo, path, action), s in state.items():
                stop = min(s["i"] + k, len(s["commits"]) - 1)    # the newest commit's text is the final one
                wanted += [(repo, c[0], path) for c in s["commits"][s["i"]:stop]]
            self.blobs(wanted)
            for key in list(state):
                repo, path, action = key
                s = state[key]
                stop = min(s["i"] + k, len(s["commits"]) - 1)
                found = False
                for c in s["commits"][s["i"]:stop]:
                    b = self.blob(repo, c[0], path)
                    if b is None:          # a server error left it uncached: try again next run
                        found = True
                        break
                    if b.get("status") == "ok" and uses_spelling(b.get("text"), action) is not None:
                        found = True
                        break
                s["i"] = stop
                if found or s["i"] >= len(s["commits"]) - 1:
                    del state[key]
            k = later_rounds

    def initial_version(self, repo: str, path: str, action: str) -> dict:
        """{"status", "index" (oldest = 0), "commit", "text"} for the oldest cached version that uses the Action."""
        s = self._initial_state(repo, path, action)
        if s is None:
            return {"status": "no history"}
        commits = s["commits"]
        for i, c in enumerate(commits[:-1]):
            b = self.blob(repo, c[0], path)
            if b is None:
                return {"status": "not fetched"}
            if b.get("status") == "ok" and uses_spelling(b.get("text"), action) is not None:
                return {"status": "ok", "index": i, "commit": c, "text": b["text"]}
        return {"status": "ok", "index": len(commits) - 1, "commit": commits[-1], "text": s["final"]}


# --------------------------------------------------------------------------------------------------------------------
# Plan: what is still to fetch, from the cache only

def plan(data: ConfigData, workflows: pd.DataFrame) -> pd.Series:
    """Counts from the cache, before any call: histories still to fetch, and, for the cached ones, the older
    versions that the search for the version that added the Action needs at least (one per file that changed)."""
    items = list(zip(workflows["repo"], workflows["workflow_path"], workflows["action"]))
    missing = sum(1 for r, p, _ in items if not data.history_path(r, p).exists())
    multi = blobs_needed = 0
    for repo, path, action in items:
        s = data._initial_state(repo, path, action)
        if s is None or len(s["commits"]) < 2:
            continue
        multi += 1
        if not data.blob_path(repo, s["commits"][0][0], path).exists():
            blobs_needed += 1
    queries = math.ceil(missing / HISTORY_FILES_PER_QUERY) + math.ceil(blobs_needed / BLOBS_PER_QUERY)
    return pd.Series({
        "workflow files": len(items),
        "histories cached": len(items) - missing,
        "histories to fetch": missing,
        "cached files changed after their first commit": multi,
        "of those, oldest version still to fetch": blobs_needed,
        "GraphQL queries (at least)": queries,
        "minutes (rough)": round(queries * SECONDS_PER_QUERY / 60, 1),
    })


# --------------------------------------------------------------------------------------------------------------------
# Inputs: the Actions' repositories, mature repositories, workflow files and PRs from notebooks 01-04

def load_workflows(path) -> pd.DataFrame:
    """Notebook 04's workflow files of the top-5 Actions in mature repositories (files GitHub still had)."""
    w = pd.read_csv(path, usecols=["action_rank", "action", "repo", "workflow_path", "status", "kept_runs"])
    w = w[w["status"].eq("ok")].drop(columns="status")
    return w.drop_duplicates(["action", "repo", "workflow_path"]).reset_index(drop=True)


def pr_run_files(prs_csv, chunksize: int = 200_000) -> Set[Tuple[str, str, str]]:
    """(action, repo, workflow path) of every workflow file with a run on a PR (notebook 04's PRs file, read in
    chunks)."""
    out: Set[Tuple[str, str, str]] = set()
    for chunk in pd.read_csv(prs_csv, usecols=["action", "repo", "workflow_paths"], chunksize=chunksize,
                             dtype=str):
        for action, repo, paths in chunk.drop_duplicates().itertuples(index=False):
            for p in str(paths or "").split(";"):
                if p:
                    out.add((action, repo, p))
    return out


def mark_files(workflows: pd.DataFrame, pr_files: Set[Tuple[str, str, str]]) -> pd.DataFrame:
    """Adds ``ran_on_pr`` (the file had a run on a PR in notebook 04's run history) and ``paper_unique`` (the paper's
    rule: the repository uses one Action, in one file)."""
    w = workflows.copy()
    w["ran_on_pr"] = [(a, r, p) in pr_files for a, r, p in zip(w["action"], w["repo"], w["workflow_path"])]
    files = w.groupby(["action", "repo"])["workflow_path"].transform("size")
    actions = w.groupby("repo")["action"].transform("nunique")
    w["paper_unique"] = (files == 1) & (actions == 1)
    return w


def adoption_table(repos_csv, mature_csv, workflows: pd.DataFrame, prs_csv, chunksize: int = 200_000) -> pd.DataFrame:
    """The paper's Table IV for the five Actions, from notebooks 01, 03 and 04 (no API calls). Activity is a run of
    the Action's workflow on a PR within GitHub's run history (about 400 days), not a comment."""
    repos = pd.read_csv(repos_csv, usecols=["action", "repo"])
    mature = pd.read_csv(mature_csv, usecols=["tool", "repo"]).rename(columns={"tool": "action"})
    pr_counts: Counter = Counter()
    pr_repos: Dict[str, Set[str]] = {}
    for chunk in pd.read_csv(prs_csv, usecols=["action", "repo", "pr_number"], chunksize=chunksize):
        chunk = chunk.drop_duplicates()
        for action, g in chunk.groupby("action"):
            pr_counts[action] += len(g)
            pr_repos.setdefault(action, set()).update(g["repo"])
    ran = workflows[workflows["kept_runs"] > 0].groupby("action")["repo"].nunique()
    rows = []
    for action in ACTIONS:
        n_mature = int(mature["action"].eq(action).sum())
        with_pr = len(pr_repos.get(action, set()))
        rows.append({"action": action,
                     "repositories": int(repos["action"].eq(action).sum()),
                     "mature (>50 PRs)": n_mature,
                     "mature, workflow ran": int(ran.get(action, 0)),
                     "mature, ran on a PR": with_pr,
                     "PRs with a run": int(pr_counts.get(action, 0)),
                     "mature, no run on a PR": n_mature - with_pr,
                     "no run on a PR %": round(100 * (n_mature - with_pr) / n_mature, 1) if n_mature else None})
    out = pd.DataFrame(rows)
    total = out.drop(columns=["action", "no run on a PR %"]).sum()
    total["action"] = "All five"
    total["no run on a PR %"] = round(100 * total["mature, no run on a PR"] / total["mature (>50 PRs)"], 1)
    return pd.concat([out, total.to_frame().T], ignore_index=True)


# --------------------------------------------------------------------------------------------------------------------
# One row per workflow file

SET_COLUMNS = [f"set: {c}" for c in CATEGORIES]
CHANGED_COLUMNS = [f"changed: {k}" for k in CHANGE_KINDS]
FILE_COLUMNS = (["action_rank", "action", "repo", "workflow_path", "ran_on_pr", "paper_unique", "status", "error",
                 "default_branch", "snapshot_commit", "snapshot_date", "fetched_at", "action_ref", "model",
                 "model_source", "events", "customized"] + SET_COLUMNS
                + ["customized_env_rule_off", "context_env_rule_off", "agent_env_parameters",
                   "parameters", "unmapped_parameters", "commits", "history_complete", "initial_commit",
                   "initial_date", "last_commit", "last_date", "days", "commits_after_setup", "last_change",
                   "change_status", "changed_config"] + CHANGED_COLUMNS + ["changed_parameters"])


def file_row(data: ConfigData, wf: dict, cmap: CategoryMap, parser) -> dict:
    """Everything about one workflow file (``wf``: a row of mark_files)."""
    action, repo, path = wf["action"], wf["repo"], wf["workflow_path"]
    row = {c: None for c in FILE_COLUMNS}
    row.update({k: wf.get(k) for k in ("action_rank", "action", "repo", "workflow_path", "ran_on_pr",
                                        "paper_unique")})
    rec = data.history(repo, path)
    if rec is None:
        row["status"] = "not fetched"
        return row
    row.update(status=rec["status"], error=rec.get("error"), default_branch=rec.get("default_branch"),
               snapshot_commit=rec.get("tip"), snapshot_date=rec.get("tip_date"), fetched_at=rec.get("fetched_at"))
    if rec["status"] != "ok":
        return row
    text = rec["final"]["text"]
    mention = uses_spelling(text, action)
    if mention is None:
        row["status"] = "Action not in file"
        return row
    final = focus(text, mention, parser)
    if final is None:
        row["status"] = "unparsable"
        return row
    final = expand(action, final)
    wf_info = rf.parse_workflow(text, action)
    cats = categories(final, action, cmap)
    strict = _without_env_rule(cmap)
    cats_strict = categories(final, action, strict)
    params = step_parameters(final)
    row.update(action_ref=wf_info.get("action_ref"), model=wf_info.get("model"), model_source=wf_info.get("model_source"),
               events=";".join(declared_events(final)), customized=bool(cats),
               parameters=";".join(params),
               unmapped_parameters=";".join(p for p in params if cmap.category(action, *split_parameter(p)) is None))
    for c in CATEGORIES:
        row[f"set: {c}"] = c in cats
    row.update(customized_env_rule_off=bool(cats_strict), context_env_rule_off=CONTEXT in cats_strict,
               agent_env_parameters=";".join(
                   p for p in params if split_parameter(p)[1] and strict.category(action, *split_parameter(p)) is None
                   and cmap.category(action, *split_parameter(p)) is not None))
    commits = rec.get("commits") or []
    row.update(commits=len(commits), history_complete=rec.get("history_complete", True))
    if not commits:
        row["change_status"] = "no history"
        return row
    newest = commits[0]
    row.update(last_commit=newest[0], last_date=newest[1])
    first = data.initial_version(repo, path, action)
    if first["status"] != "ok":
        row["change_status"] = first["status"]
        return row
    after = len(commits) - 1 - first["index"]
    days = whole_days(first["commit"][1], newest[1])
    row.update(initial_commit=first["commit"][0], initial_date=first["commit"][1], days=days,
               commits_after_setup=after, last_change=last_change(after, days))
    if not rec.get("history_complete", True):
        row["change_status"] = "history incomplete"
    if after == 0:
        row["change_status"] = row["change_status"] or "unchanged"
        return row
    before = focus(first["text"], uses_spelling(first["text"], action) or mention, parser)
    if before is None:
        row["change_status"] = "first version unparsable"
        return row
    kinds, names = change_kinds(expand(action, before), final, action, cmap, parser)
    row.update(change_status=row["change_status"] or "compared", changed_config=bool(kinds),
               changed_parameters=";".join(names))
    for k in CHANGE_KINDS:
        row[f"changed: {k}"] = k in kinds
    return row


def _without_env_rule(cmap: CategoryMap) -> CategoryMap:
    if isinstance(cmap, RulesMap) and cmap.agent_env:
        strict = copy.copy(cmap)
        strict.agent_env = None
        return strict
    return cmap


def build_rows(data: ConfigData, workflows: pd.DataFrame, cmap: Optional[CategoryMap] = None, parser=None,
               log=print, progress_every: int = 2000) -> pd.DataFrame:
    cmap = cmap or RulesMap()
    rows = []
    for i, wf in enumerate(workflows.to_dict("records"), 1):
        rows.append(file_row(data, wf, cmap, parser))
        if i % progress_every == 0:
            log(f"    {i:,}/{len(workflows):,} files")
    return pd.DataFrame(rows, columns=FILE_COLUMNS)


# --------------------------------------------------------------------------------------------------------------------
# Tables

def _pct(n: float, d: float) -> Optional[float]:
    return round(100 * n / d, 1) if d else None


def _units(rows: pd.DataFrame, unit: str) -> pd.DataFrame:
    """The parsed files, or one row per (Action, repository) with "any of its files" for every flag."""
    ok = rows[rows["status"].eq("ok")]
    if unit == "file":
        return ok
    flags = ["customized"] + SET_COLUMNS + ["customized_env_rule_off", "context_env_rule_off"]
    ok = ok.assign(**{f: ok[f].fillna(False).astype(bool) for f in flags})
    return ok.groupby(["action_rank", "action", "repo"], as_index=False)[flags].any()


MEASURE_NAMES = {"customized": "customized at least one",
                 "customized_env_rule_off": "customized at least one, env rule off",
                 "context_env_rule_off": f"set: {CONTEXT}, env rule off"}
SUBSETS = {"all": None, "ran on a PR": "ran_on_pr", "paper's rule (one Action, one file)": "paper_unique"}


def final_long(rows: pd.DataFrame) -> pd.DataFrame:
    """Long table: for each subset, unit (file, repository) and Action, the share that sets at least one optional
    parameter, and each category."""
    out = []
    for subset, flag in SUBSETS.items():
        part = rows if flag is None else rows[rows[flag].fillna(False).astype(bool)]
        for unit in ("file", "repository"):
            u = _units(part, unit)
            for action in list(ACTIONS) + ["All five"]:
                g = u if action == "All five" else u[u["action"].eq(action)]
                n = len(g)
                out.append({"subset": subset, "unit": unit, "action": action, "measure": "units", "n": n,
                            "of": n, "percent": 100.0 if n else None})
                for col in ["customized"] + SET_COLUMNS + ["customized_env_rule_off", "context_env_rule_off"]:
                    k = int(g[col].fillna(False).astype(bool).sum())
                    measure = MEASURE_NAMES.get(col, col)
                    out.append({"subset": subset, "unit": unit, "action": action, "measure": measure, "n": k,
                                "of": n, "percent": _pct(k, n)})
    return pd.DataFrame(out)


def final_table(long: pd.DataFrame, subset: str = "all", unit: str = "file") -> pd.DataFrame:
    """The long table as "n (x%)" with the Actions as columns."""
    t = long[long["subset"].eq(subset) & long["unit"].eq(unit)].copy()
    t["cell"] = [f"{n:,}" if m == "units" else ("–" if pd.isna(p) else f"{n:,} ({p:.1f}%)")
                 for n, p, m in zip(t["n"], t["percent"], t["measure"])]
    order = ["units", "customized at least one"] + SET_COLUMNS + [MEASURE_NAMES["customized_env_rule_off"],
                                                                  MEASURE_NAMES["context_env_rule_off"]]
    return (t.pivot(index="measure", columns="action", values="cell")
             .reindex(index=order, columns=list(ACTIONS) + ["All five"]))


def evolution_table(rows: pd.DataFrame) -> pd.DataFrame:
    """Per Action: files whose first version was found, commits after setup, when the last change came, and what
    changed (as a share of the files that changed and could be compared)."""
    ok = rows[rows["status"].eq("ok") & rows["commits_after_setup"].notna()]
    out = {}
    for action in list(ACTIONS) + ["All five"]:
        g = ok if action == "All five" else ok[ok["action"].eq(action)]
        n = len(g)
        changed = g[g["commits_after_setup"] > 0]
        compared = changed[changed["changed_config"].notna()]
        col = {"files": n,
               "commits after setup, mean": round(g["commits_after_setup"].mean(), 2) if n else None,
               "commits after setup, median": g["commits_after_setup"].median() if n else None}
        for b in LAST_CHANGE:
            k = int(g["last_change"].eq(b).sum())
            col[b] = f"{k:,} ({_pct(k, n)}%)" if n else "–"
        col["changed, compared"] = len(compared)
        for kind in CHANGE_KINDS:
            k = int(compared[f"changed: {kind}"].fillna(False).astype(bool).sum())
            col[f"changed: {kind}"] = f"{k:,} ({_pct(k, len(compared))}%)" if len(compared) else "–"
        col["history incomplete"] = int((~g["history_complete"].fillna(True).astype(bool)).sum())
        out[action] = col
    return pd.DataFrame(out)


def evolution_long(rows: pd.DataFrame) -> pd.DataFrame:
    ok = rows[rows["status"].eq("ok") & rows["commits_after_setup"].notna()]
    out = []
    for action in list(ACTIONS) + ["All five"]:
        g = ok if action == "All five" else ok[ok["action"].eq(action)]
        n = len(g)
        compared = g[(g["commits_after_setup"] > 0) & g["changed_config"].notna()]
        out.append({"action": action, "measure": "files", "n": n, "of": n, "percent": 100.0 if n else None})
        out.append({"action": action, "measure": "commits after setup, mean",
                    "n": round(g["commits_after_setup"].mean(), 2) if n else None, "of": n, "percent": None})
        for b in LAST_CHANGE:
            k = int(g["last_change"].eq(b).sum())
            out.append({"action": action, "measure": b, "n": k, "of": n, "percent": _pct(k, n)})
        for kind in CHANGE_KINDS:
            k = int(compared[f"changed: {kind}"].fillna(False).astype(bool).sum())
            out.append({"action": action, "measure": f"changed: {kind}", "n": k, "of": len(compared),
                        "percent": _pct(k, len(compared))})
    return pd.DataFrame(out)


def parameters_table(rows: pd.DataFrame, cmap: Optional[CategoryMap] = None) -> pd.DataFrame:
    """Every step input and environment variable in the latest versions: how many files set it, and its category
    ("required" is not counted as a customization; "not in the map" is not counted at all)."""
    cmap = cmap or RulesMap()
    ok = rows[rows["status"].eq("ok")]
    counts: Counter = Counter()
    for action, params in zip(ok["action"], ok["parameters"].fillna("")):
        for p in params.split(";"):
            if p:
                counts[(action, p)] += 1
    files = ok.groupby("action").size()
    out = []
    for (a, p), n in counts.items():
        name, env = split_parameter(p)
        out.append({"action": a, "parameter": name, "via": "env" if env else "with", "files": n,
                    "percent of files": _pct(n, files.get(a, 0)),
                    "category": cmap.category(a, name, env) or "not in the map"})
    cols = ["action", "parameter", "via", "files", "percent of files", "category"]
    return (pd.DataFrame(out, columns=cols).sort_values(["action", "files", "parameter"], ascending=[True, False, True])
              .reset_index(drop=True))


def models_table(rows: pd.DataFrame, top: int = 8) -> pd.DataFrame:
    """The models the latest versions name (rq3_features.find_model), per Action. "(none)": the Action's default."""
    ok = rows[rows["status"].eq("ok")].copy()
    ok["model"] = ok["model"].fillna("").replace("", "(none)")
    out = []
    for action, g in ok.groupby("action"):
        vc = g["model"].value_counts()
        for model, n in vc.head(top).items():
            out.append({"action": action, "model": model, "files": int(n), "percent": _pct(n, len(g))})
        if len(vc) > top:
            out.append({"action": action, "model": f"({len(vc) - top} others)", "files": int(vc.iloc[top:].sum()),
                        "percent": _pct(vc.iloc[top:].sum(), len(g))})
    return pd.DataFrame(out)


EVENT_GROUPS = {"pull_request": "PR opened/updated", "pull_request_target": "PR opened/updated",
                "pull_request_review": "review or comment", "pull_request_review_comment": "review or comment",
                "issue_comment": "review or comment", "issues": "issues", "workflow_dispatch": "manual dispatch",
                "schedule": "schedule", "push": "push", "workflow_call": "called by another workflow"}


def events_table(rows: pd.DataFrame) -> pd.DataFrame:
    """The share of latest versions whose ``on`` lists each kind of event, per Action."""
    ok = rows[rows["status"].eq("ok")]
    out = {}
    for action in list(ACTIONS) + ["All five"]:
        g = ok if action == "All five" else ok[ok["action"].eq(action)]
        groups = [{EVENT_GROUPS.get(e, "other") for e in str(ev or "").split(";") if e} for ev in g["events"]]
        col = {"files": len(g)}
        for name in dict.fromkeys(list(EVENT_GROUPS.values()) + ["other"]):
            k = sum(name in s for s in groups)
            col[name] = f"{k:,} ({_pct(k, len(g))}%)" if len(g) else "–"
        out[action] = col
    return pd.DataFrame(out)


def status_table(rows: pd.DataFrame) -> pd.DataFrame:
    return (rows.groupby(["action", "status"]).size().unstack(fill_value=0)
                .reindex(list(ACTIONS)).fillna(0).astype(int))


# --------------------------------------------------------------------------------------------------------------------
# The inputs each Action declares (action.yml), to check the map

def action_refs(rows: pd.DataFrame, min_share: float = 0.02, top: int = 4) -> Dict[str, List[str]]:
    """Per Action, the ``uses: …@ref`` values of at least ``min_share`` of its files (at most ``top``), plus "main"."""
    ok = rows[rows["status"].eq("ok")]
    out = {}
    for action in ACTIONS:
        vc = ok.loc[ok["action"].eq(action), "action_ref"].fillna("").value_counts()
        n = vc.sum()
        refs = [r for r, k in vc.items() if r and n and k / n >= min_share][:top]
        out[action] = list(dict.fromkeys(refs + ["main"]))
    return out


def declared_inputs(data: ConfigData, refs: Dict[str, List[str]]) -> pd.DataFrame:
    """The inputs in each Action's action.yml (or action.yaml) at each ref: one REST call per file, cached."""
    yaml = rf.ensure_yaml()
    rows = []
    for action, rs in refs.items():
        for ref in rs:
            got = None
            for name in ("action.yml", "action.yaml"):
                f = data.files.file(action, ref, name)
                if f["status"] == "ok":
                    got = (name, f["text"])
                    break
            if got is None:
                rows.append({"action": action, "ref": ref, "input": None, "required": None, "status": "not found"})
                continue
            try:
                spec = yaml.safe_load(got[1]) or {}
            except yaml.YAMLError:
                spec = {}
            inputs = spec.get("inputs") if isinstance(spec, dict) else None
            if not inputs:
                rows.append({"action": action, "ref": ref, "input": None, "required": None,
                             "status": f"{got[0]}: no inputs"})
            for name, meta in (inputs or {}).items():
                meta = meta if isinstance(meta, dict) else {}
                rows.append({"action": action, "ref": ref, "input": str(name),
                             "required": bool(meta.get("required")), "status": "ok"})
    return pd.DataFrame(rows, columns=["action", "ref", "input", "required", "status"])


def inputs_check(declared: pd.DataFrame, params: pd.DataFrame, cmap: Optional[CategoryMap] = None) -> pd.DataFrame:
    """Each declared input with its category, the refs that declare it, whether any ref marks it required, and how
    many files set it. Inputs "not in the map", and required inputs the map counts as optional, need a look."""
    cmap = cmap or RulesMap()
    d = declared[declared["status"].eq("ok")]
    if d.empty:
        return pd.DataFrame(columns=["action", "input", "refs", "required", "category", "files", "look"])
    g = (d.groupby(["action", "input"])
          .agg(refs=("ref", lambda s: ";".join(sorted(set(s)))), required=("required", "max")).reset_index())
    with_params = params[params["via"].eq("with")] if not params.empty else params
    used = with_params.set_index(["action", "parameter"])["files"].to_dict() if not params.empty else {}
    g["category"] = [cmap.category(a, i) or "not in the map" for a, i in zip(g["action"], g["input"])]
    g["files"] = [int(used.get((a, i), 0)) for a, i in zip(g["action"], g["input"])]
    g["look"] = [("not in the map" if c == "not in the map" else
                  "required by the Action but counted" if r and c != REQUIRED else "")
                 for c, r in zip(g["category"], g["required"])]
    return g.sort_values(["action", "look", "files"], ascending=[True, False, False]).reset_index(drop=True)


# --------------------------------------------------------------------------------------------------------------------
# Record

def map_table() -> pd.DataFrame:
    """The map as a table, for the record and the report."""
    return pd.DataFrame([{"action": a, "pattern": p, "category": c}
                         for a, rules in _RULES_SOURCE.items() for p, c in rules]
                        + [{"action": "(all)", "pattern": _CREDENTIAL.pattern, "category": REQUIRED}])


def record(settings: dict, inputs: Dict[str, Path], rows: pd.DataFrame, check: pd.DataFrame, api_calls: int) -> dict:
    ok = rows[rows["status"].eq("ok")]
    return {"settings": settings,
            "inputs": {k: {"path": str(p), "sha256": rc.sha256_file(p)} for k, p in inputs.items()},
            "workflow_files": int(len(rows)),
            "status": rows["status"].value_counts().to_dict(),
            "snapshot": {"first": ok["fetched_at"].min() if len(ok) else None,
                         "last": ok["fetched_at"].max() if len(ok) else None},
            "change_status": ok["change_status"].value_counts().to_dict(),
            "paper_check_all_same": bool(check["same"].all()),
            "api_calls_this_session": int(api_calls),
            "created": time.strftime("%Y-%m-%d %H:%M:%S")}
