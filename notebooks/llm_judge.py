"""Sun et al.'s two-stage judge, run unchanged from their replication package, with open-weight LLMs on vLLM.

Sun et al. (arXiv 2508.18771, RQ2) label each review comment in two stages:
  Stage 1  comment + reviewed change            -> None / General / Valid, and a list of the valid items  (prompt 3.12)
  Stage 2  those items + file changes to merge  -> Not / Partly / Fully Addressed, Not Enough Information  (prompt 4.7)
Unlike kev_judge.py, nothing here re-implements the judge. The package's own pipeline runs as published
(llm_analysis/pipeline_for_sample.py, which calls extract_suggestion.py and analyze_addressed_status.py): its prompts,
skip rules, answer parsers and output files. Only the model behind its OpenAI-compatible client changes, to a vLLM
server on this machine.

Around the package, this module:
  * installs vLLM in its own virtual environment, so it can't clash with the notebook's packages;
  * downloads each model and records the exact Hugging Face commit; starts, checks and stops the server;
  * adds a client to the package's call_llm (a subclass of its OpenAIClient). It sends the same request (the prompt
    as one user message) and also records token counts, finish reasons and the model's reasoning text;
  * runs the five runs x three comment sets in parallel threads, one pipeline_for_review_file call each (the package
    runs them one after another), so vLLM can batch the requests;
  * scores the outputs with kev_judge's Table VII code.
Notebook 07b reuses the same parts (served_model, run_files) to label the RQ2 sample.
"""
import collections
import contextlib
import hashlib
import importlib
import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import types
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import pandas as pd

import kev_judge as kj
import kev_setup as ks

VLLM_SPEC = "vllm>=0.19.0"   # Qwen3.6 needs 0.19 or later (its model card); gpt-oss needs 0.10.1 or later
VLLM_PYTHON = "3.12"
DEFAULT_PORT = 8000
RUNS = (1, 2, 3, 4, 5)       # the paper ran every judge five times
MAX_MODEL_LEN = 65536        # the longest prompt is ~13k tokens, which leaves room for 32k tokens of reasoning + answer
MAX_TOKENS = 32768           # Qwen's card: 32,768 output tokens "for most queries"
COMMON_SERVE_ARGS = ["--max-model-len", str(MAX_MODEL_LEN), "--gpu-memory-utilization", "0.90", "--seed", "0"]
LOCAL_CLIENT = "local_vllm"  # client id added to the package's call_llm
EMPTY_RETRIES = 2            # re-ask, with another seed, when the model stops without a final answer
# Returned after the last empty answer. It matches none of the package's parsers, so the comment gets an unusable
# label and is left out of the scores (as the paper did with unparsable answers), instead of crashing its formatter.
NO_ANSWER = "[no final answer: the model stopped without one]"


@dataclass
class ModelSpec:
    name: str                 # short name used in the notebook
    key: str                  # name in the package's registry and output files; also vLLM's served model name
    repo: str                 # Hugging Face repository
    params: Dict              # request parameters; the package passes them to chat.completions.create
    serve_args: List[str]
    download_gb: float        # for the disk check
    full_gpu_gib: float = 0   # with less GPU memory than this, low_memory_args are added
    low_memory_args: List[str] = field(default_factory=list)
    ignore_patterns: List[str] = field(default_factory=list)
    revision: Optional[str] = None   # None: the latest commit (the one used is recorded)


MODELS = {
    "gpt-oss-20b": ModelSpec(
        name="gpt-oss-20b", key="vllm-gpt-oss-20b", repo="openai/gpt-oss-20b",
        # The package's o3-mini entry sends only reasoning_effort="medium" (o3-mini's temperature is fixed at 1).
        # gpt-oss is OpenAI's open-weight reasoning model, with the same effort levels and a default temperature of 1.
        params={"reasoning_effort": "medium", "max_tokens": MAX_TOKENS},
        serve_args=["--reasoning-parser", "openai_gptoss"],
        download_gb=14, ignore_patterns=["original/*", "metal/*"],   # copies of the weights for other runtimes
    ),
    "qwen3.6-27b": ModelSpec(
        name="qwen3.6-27b", key="vllm-qwen3.6-27b", repo="Qwen/Qwen3.6-27B",
        # Qwen's recommended thinking-mode settings for precise coding tasks (model card).
        params={"temperature": 0.6, "top_p": 0.95, "presence_penalty": 0.0, "max_tokens": MAX_TOKENS,
                "extra_body": {"top_k": 20, "min_p": 0.0, "repetition_penalty": 1.0}},
        serve_args=["--reasoning-parser", "qwen3", "--language-model-only"],   # text only: skip the vision encoder
        download_gb=58, full_gpu_gib=70,
        low_memory_args=["--quantization", "fp8"],   # 40 GB A100: 8-bit weights (~28 GB) instead of bf16 (~56 GB)
    ),
}


class Workspace:
    """Local disk for what can be rebuilt each session (vLLM, weights, the package); Drive for everything produced."""

    def __init__(self, local_root, drive_root):
        self.local = Path(local_root).expanduser()
        self.drive = Path(drive_root).expanduser()
        self.env = self.local / "vllm-env"
        self.hf = self.local / "hf"
        self.output = self.drive / "output"   # the package's own layout: output/<comment set>/<run files>
        self.logs = self.drive / "logs"
        self.results = self.drive / "results"
        for d in (self.local, self.output, self.logs, self.results):
            d.mkdir(parents=True, exist_ok=True)

    @property
    def python(self) -> str:
        return str(self.env / "bin" / "python")

    def __repr__(self):
        return f"Workspace(local={str(self.local)!r}, drive={str(self.drive)!r})"


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _run_logged(cmd: List[str], log_path: Path, log=print, env: Optional[Dict[str, str]] = None) -> None:
    """Run a command with its output appended to log_path; on failure, raise with the log's last lines."""
    cmd = [str(c) for c in cmd]
    log("$ " + " ".join(cmd))
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n===== {_now()}\n$ {' '.join(cmd)}\n")
        f.flush()
        code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env).returncode
    if code:
        raise RuntimeError(f"command failed (exit {code}); last lines of {log_path}:\n{ks.tail(log_path)}")


def hf_env(ws: Workspace) -> Dict[str, str]:
    return dict(os.environ, HF_HOME=str(ws.hf))


def ensure_openai(log=print) -> str:
    """The package's client needs the openai SDK in this kernel."""
    try:
        import openai
    except ImportError:
        log("installing the openai SDK in this kernel")
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "openai"], check=True)
        import openai
    return openai.__version__


# --------------------------------------------------------------------------------------------------------------------
# GPU, vLLM and the models

def gpu_info() -> Optional[dict]:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
                            "--format=csv,noheader,nounits"], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                           universal_newlines=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if r.returncode or not r.stdout.strip():
        return None
    name, total, used, driver = [x.strip() for x in r.stdout.splitlines()[0].split(",")]
    return {"name": name, "memory_gib": round(int(total) / 1024, 1), "used_gib": round(int(used) / 1024, 1),
            "driver": driver}


def check_gpu(gpu: Optional[dict], names: Sequence[str], log=print) -> Dict[str, bool]:
    """Which models need their low-memory settings on this GPU. Raises if there is no usable GPU."""
    if gpu is None:
        raise RuntimeError("no NVIDIA GPU: Runtime -> Change runtime type -> A100 GPU")
    log(f"GPU: {gpu['name']}, {gpu['memory_gib']} GiB (driver {gpu['driver']})")
    if gpu["memory_gib"] < 39:
        raise RuntimeError("this notebook needs an A100 (40 or 80 GB); choose it under Runtime -> Change runtime type")
    low = {}
    for name in names:
        spec = MODELS[name]
        low[name] = gpu["memory_gib"] < spec.full_gpu_gib
        if low[name]:
            log(f"[note] {name}: {gpu['memory_gib']} GiB is not enough for full precision; it will run with "
                f"{' '.join(spec.low_memory_args)}. For the full model, use the 80 GB A100 (turn on High-RAM).")
    return low


def vllm_version(ws: Workspace) -> Optional[str]:
    if not Path(ws.python).exists():
        return None
    r = subprocess.run([ws.python, "-c", "import vllm; print(vllm.__version__)"], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, universal_newlines=True)
    return r.stdout.strip() if r.returncode == 0 else None


def install_vllm(ws: Workspace, spec: str = VLLM_SPEC, python: str = VLLM_PYTHON, force: bool = False,
                 log=print) -> str:
    """vLLM in its own environment (ws.env); its install log goes to Drive. Returns the installed version."""
    version = None if force else vllm_version(ws)
    if version:
        log(f"vLLM {version} is already installed in {ws.env}")
        return version
    if force and ws.env.exists():
        shutil.rmtree(ws.env)
    uv = ks.uv_command(log)
    log_path = ws.logs / "install-vllm.log"
    log(f"installing {spec} (a few minutes); log: {log_path}")
    if not Path(ws.python).exists():
        _run_logged(uv + ["venv", "--python", python, str(ws.env)], log_path, log)
    _run_logged(uv + ["pip", "install", "--python", ws.python, spec, "--torch-backend=auto"], log_path, log)
    version = vllm_version(ws)
    if not version:
        raise RuntimeError(f"vLLM installed but does not import; see {log_path}")
    log(f"vLLM {version} installed")
    return version


_DOWNLOAD = r"""
import json, sys
from huggingface_hub import snapshot_download
repo, revision, ignore = sys.argv[1], sys.argv[2] or None, json.loads(sys.argv[3])
print("SNAPSHOT=" + snapshot_download(repo, revision=revision, ignore_patterns=ignore or None), flush=True)
"""


def _cache_dir(ws: Workspace, repo: str) -> Path:
    return ws.hf / "hub" / ("models--" + repo.replace("/", "--"))


def _make_room(ws: Workspace, spec: ModelSpec, log=print) -> None:
    """Free local disk for the download by deleting other models' cached weights (they can be downloaded again)."""
    if _cache_dir(ws, spec.repo).exists():
        return
    need = spec.download_gb + 10
    if shutil.disk_usage(str(ws.local)).free / 1e9 >= need:
        return
    hub = ws.hf / "hub"
    for other in sorted(hub.glob("models--*")) if hub.exists() else []:
        log(f"low disk: deleting cached weights {other.name}")
        shutil.rmtree(other, ignore_errors=True)
    free = shutil.disk_usage(str(ws.local)).free / 1e9
    if free < need:
        raise RuntimeError(f"{spec.repo} needs about {need:.0f} GB of free disk; only {free:.0f} GB left")


def download_model(ws: Workspace, spec: ModelSpec, log=print) -> Path:
    """Download (or reuse) the weights; returns the snapshot folder, whose name is the Hugging Face commit."""
    _make_room(ws, spec, log)
    log_path = ws.logs / f"download-{spec.name}.log"
    log(f"getting {spec.repo} ({spec.revision or 'latest'}, about {spec.download_gb:.0f} GB the first time)")
    _run_logged([ws.python, "-c", _DOWNLOAD, spec.repo, spec.revision or "", json.dumps(spec.ignore_patterns)],
                log_path, log, env=hf_env(ws))
    with open(log_path, encoding="utf-8", errors="replace") as f:
        snapshots = [line.strip()[len("SNAPSHOT="):] for line in f if line.startswith("SNAPSHOT=")]
    if not snapshots:
        raise RuntimeError(f"download finished without a snapshot path; see {log_path}")
    return Path(snapshots[-1])


_SERVERS: List[subprocess.Popen] = []


def serve_command(ws: Workspace, spec: ModelSpec, model_path, port: int, low_memory: bool) -> List[str]:
    return ([str(ws.env / "bin" / "vllm"), "serve", str(model_path), "--served-model-name", spec.key,
             "--host", "127.0.0.1", "--port", str(port)]
            + COMMON_SERVE_ARGS + spec.serve_args + (spec.low_memory_args if low_memory else []))


def _port_busy(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def stop_stale_servers(ws: Workspace, log=print) -> None:
    """Stop servers this module started, and any left over from before a kernel restart (only ones started from
    this notebook's vLLM environment)."""
    for proc in list(_SERVERS):
        stop_vllm(proc, log)
    subprocess.run(["pkill", "-f", f"{ws.env}/bin/vllm serve"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def start_vllm(ws: Workspace, cmd: List[str], spec: ModelSpec, port: int, log=print) -> subprocess.Popen:
    if _port_busy(port):
        log(f"port {port} is in use: stopping vLLM servers left from an earlier run")
        stop_stale_servers(ws, log)
        for _ in range(60):
            if not _port_busy(port):
                break
            time.sleep(1)
        else:
            raise RuntimeError(f"port {port} is still in use; restart the runtime or choose another PORT")
    log_path = ws.logs / f"vllm-{spec.name}.log"
    log_file = open(log_path, "a", encoding="utf-8")
    log_file.write(f"\n===== {_now()}\n$ {' '.join(cmd)}\n")
    log_file.flush()
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=hf_env(ws), start_new_session=True)
    proc.log_file, proc.log_path = log_file, log_path
    _SERVERS.append(proc)
    log(f"vLLM starting (pid {proc.pid}); its log: {log_path}")
    return proc


def wait_vllm(base_url: str, proc: Optional[subprocess.Popen], timeout: float = 3600, poll: float = 5,
              log=print) -> dict:
    """Wait until the server answers /v1/models (loading and compiling a 27B model takes several minutes)."""
    start = last_note = time.time()
    while True:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"vLLM exited with code {proc.returncode}; last lines of {proc.log_path}:\n"
                               f"{ks.tail(proc.log_path)}")
        try:
            return ks._get_json(base_url + "/v1/models", timeout=5)
        except Exception:
            pass
        if time.time() - start > timeout:
            raise TimeoutError(f"vLLM not ready after {timeout:.0f} s")
        if time.time() - last_note >= 60 and proc is not None:
            last_line = ks.tail(proc.log_path, 1).strip()[:160]
            log(f"  still loading ({time.time() - start:.0f} s): {last_line}")
            last_note = time.time()
        time.sleep(poll)


def stop_vllm(proc: Optional[subprocess.Popen], log=print) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        except ProcessLookupError:
            pass
        log(f"vLLM (pid {proc.pid}) stopped")
    log_file = getattr(proc, "log_file", None)
    if log_file is not None:
        log_file.close()
    if proc in _SERVERS:
        _SERVERS.remove(proc)


def wait_gpu_free(max_used_gib: float = 2.0, timeout: float = 90) -> None:
    """After stopping a server, wait until its GPU memory is released before starting the next model."""
    end = time.time() + timeout
    while time.time() < end:
        gpu = gpu_info()
        if gpu is None or gpu["used_gib"] <= max_used_gib:
            return
        time.sleep(3)


# --------------------------------------------------------------------------------------------------------------------
# The package's pipeline, wired to the local server

_ctx = threading.local()           # per thread: .run (1-5) and .stage (1 or 2), for the call record
_ACTIVE = {"recorder": None}      # the CallRecorder of the model being run


class RunStopped(Exception):
    """Raised in the worker threads after the cell is interrupted."""


class CallRecorder:
    """One JSON line per model call (on Drive): tokens, finish reason, latency and the model's reasoning text."""

    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.counts = collections.Counter()

    def add(self, record: dict) -> None:
        line = json.dumps(record, ensure_ascii=False)
        with self.lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
            self.counts[f"calls_stage{record.get('stage')}"] += 1
            self.counts["completion_tokens"] += record.get("completion_tokens") or 0
            if record.get("error"):
                self.counts["rejected"] += 1
            else:
                self.counts["no_answer"] += 0 if record.get("content_chars") else 1
            self.counts["cut_at_max_tokens"] += record.get("finish_reason") == "length"


def _reasoning_text(message) -> str:
    extra = getattr(message, "model_extra", None) or {}
    for name in ("reasoning_content", "reasoning"):
        value = extra.get(name, getattr(message, name, None))
        if isinstance(value, str) and value:
            return value
    return ""


def _record_call(model, prompt, seed, attempt, response, content, seconds) -> None:
    recorder = _ACTIVE["recorder"]
    if recorder is None:
        return
    choice, usage = response.choices[0], getattr(response, "usage", None)
    reasoning = _reasoning_text(choice.message)
    text = prompt if isinstance(prompt, str) else json.dumps(prompt, ensure_ascii=False)
    recorder.add({
        "time": _now(), "model": model, "stage": getattr(_ctx, "stage", None), "run": getattr(_ctx, "run", None),
        "seed": seed, "attempt": attempt, "prompt_sha1": hashlib.sha1(text.encode("utf-8")).hexdigest(),
        "prompt_chars": len(text), "finish_reason": choice.finish_reason,
        "prompt_tokens": getattr(usage, "prompt_tokens", None), "completion_tokens": getattr(usage, "completion_tokens", None),
        "latency_s": round(seconds, 2), "content_chars": len(content or ""), "reasoning_chars": len(reasoning),
        "reasoning": reasoning,
    })


def _record_rejection(model, prompt, seed, attempt, error, seconds) -> None:
    recorder = _ACTIVE["recorder"]
    if recorder is None:
        return
    text = prompt if isinstance(prompt, str) else json.dumps(prompt, ensure_ascii=False)
    recorder.add({
        "time": _now(), "model": model, "stage": getattr(_ctx, "stage", None), "run": getattr(_ctx, "run", None),
        "seed": seed, "attempt": attempt, "prompt_sha1": hashlib.sha1(text.encode("utf-8")).hexdigest(),
        "prompt_chars": len(text), "finish_reason": "rejected", "error": str(error)[:500],
        "latency_s": round(seconds, 2), "content_chars": 0, "reasoning_chars": 0, "reasoning": "",
    })


def _local_client_class(OpenAIClient):
    import openai

    class LocalVLLMClient(OpenAIClient):
        """The package's OpenAIClient.call (the prompt as one user message, the registry's parameters), plus a
        record of every call. When the model ends without a final answer it is asked again with another seed.

        vLLM refuses a request (HTTP 400) when the prompt plus max_tokens is longer than the context window. Such a
        request is sent once more without max_tokens, so the answer can use whatever room the prompt leaves; if it
        is refused again (the prompt alone is too long), the comment gets NO_ANSWER instead of stopping the run."""

        def call(self, model_name, input_data, is_messages=False, **kwargs):
            messages = input_data if is_messages else [{"role": "user", "content": input_data}]
            seed = kwargs.get("seed")
            without_max_tokens = False
            attempt = 0
            while attempt <= EMPTY_RETRIES:
                args = dict(kwargs)
                if without_max_tokens:
                    args.pop("max_tokens", None)
                if attempt and seed is not None:
                    args["seed"] = seed + 1000 * attempt
                start = time.time()
                try:
                    response = self.client.chat.completions.create(model=model_name, messages=messages, **args)
                except openai.BadRequestError as e:
                    _record_rejection(model_name, input_data, args.get("seed"), attempt, e, time.time() - start)
                    if not without_max_tokens and "max_tokens" in args:
                        without_max_tokens = True
                        continue
                    return NO_ANSWER
                content = dict(response.choices[0].message)["content"]   # exactly what the package reads
                _record_call(model_name, input_data, args.get("seed"), attempt, response, content, time.time() - start)
                if content and content.strip():
                    return content
                attempt += 1
            return NO_ANSWER

    return LocalVLLMClient


def _sdk_stand_ins() -> None:
    """call_llm imports every provider's SDK (anthropic, qianfan). Only its OpenAI client is used here, so empty
    stand-ins are enough when those SDKs aren't installed."""
    for name in ("anthropic", "qianfan"):
        try:
            importlib.import_module(name)
        except ImportError:
            sys.modules[name] = types.ModuleType(name)


def load_package_pipeline(package_root, base_url: str, timeout: float = 3600):
    """Import the package's pipeline_for_sample with its call_llm pointed at the local server. Returns
    (pipeline module, the package's client object for the local server)."""
    root = Path(package_root).resolve()
    paths = [str(root), str(root / "llm_analysis")]   # the package imports both ways (see pipeline_for_sample.py)
    _sdk_stand_ins()
    for p in reversed(paths):
        sys.path.insert(0, p)
    try:
        call_llm = importlib.import_module("call_llm")
        config = importlib.import_module("call_llm.config")
        providers = importlib.import_module("call_llm.providers")
        unified = importlib.import_module("call_llm.unified_client")
        config.CLIENT_CONFIGS[LOCAL_CLIENT] = {"type": LOCAL_CLIENT, "params": {
            "base_url": base_url.rstrip("/") + "/v1", "api_key": "local", "timeout": timeout, "max_retries": 0}}
        providers.CLIENT_TYPE_MAP[LOCAL_CLIENT] = _local_client_class(providers.OpenAIClient)
        # The package's UnifiedLLMClient starts a client for every provider in its registry (Claude, Azure, Qianfan,
        # ...). Start only the two used: "openai" (its modules pick an OpenAI model when imported; never called)
        # and the local server. Recent openai SDKs refuse the package's empty API key, so "openai" gets a
        # placeholder, in memory only.
        openai_params = config.CLIENT_CONFIGS["openai"]["params"]
        openai_params["api_key"] = openai_params.get("api_key") or "unused-placeholder"
        client = unified.UnifiedLLMClient.__new__(unified.UnifiedLLMClient)
        client.clients = {}
        for client_id in ("openai", LOCAL_CLIENT):
            client._init_single_client(client_id)
        call_llm._unified_client = client
        pipeline = importlib.import_module("pipeline_for_sample")
    finally:
        for p in paths:
            sys.path.remove(p)
    for module in (call_llm, pipeline, pipeline.suggestion_ectractor, pipeline.address_analyzer):
        if not str(Path(module.__file__).resolve()).startswith(str(root)):
            raise ImportError(f"{module.__name__} came from {module.__file__}, not {root}; restart the runtime")
    return pipeline, client.clients[LOCAL_CLIENT]


def register_model(spec: ModelSpec) -> None:
    """Add the model to the package's MODEL_REGISTRY, next to the paper's models (for the record and the
    package's get_model_function)."""
    registry = importlib.import_module("call_llm.registry")
    registry.MODEL_REGISTRY[spec.key] = {"client": LOCAL_CLIENT, "model_name": spec.key, "params": spec.params}


class _PackageLog:
    """Stands in for print() inside the package's modules: their per-comment messages go to a log file on Drive."""

    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.parse_warnings = 0

    def __call__(self, *args, sep=" ", end="\n", file=None, flush=False):
        text = sep.join(str(a) for a in args)
        with self.lock:
            if "Error parsing" in text or "[WARN]" in text:
                self.parse_warnings += 1
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(text + end)


def _dispatcher(stage: int, functions: Dict[int, object], stop: threading.Event):
    """The package modules' response_function: the calling thread's run picks the package completion function
    (each run has its own seed)."""

    def respond(prompt):
        if stop.is_set():
            raise RunStopped("stopped")
        _ctx.stage = stage
        return functions[_ctx.run](prompt)

    return respond


def smoke_test(local_client, spec: ModelSpec, log=print) -> str:
    """One short request through the same path as the pipeline."""
    _ctx.run, _ctx.stage = 0, "smoke"
    respond = local_client.get_completion_function(spec.key, dict(spec.params, seed=0), "prompt")
    answer = respond("Reply with the single word: ready")
    log(f"smoke test: {answer.strip()[:80]!r}")
    if answer == NO_ANSWER:
        raise RuntimeError("the model gave no final answer to a trivial prompt; check the vLLM log")
    return answer


def output_status(ws: Workspace, spec: ModelSpec, runs: Sequence[int] = RUNS) -> pd.DataFrame:
    """Per run and comment set: how many comments have a final label, and how many of those are usable."""
    rows = []
    for run in runs:
        for source, stem in kj.GOLD_SETS.items():
            f = kj.package_output_file(ws.output, stem, spec.key, spec.key, run)
            labels = pd.read_csv(f, dtype=str)["Resolution_Formated"].str.strip() if f.exists() else pd.Series([], dtype=str)
            rows.append({"run": run, "source": source, "labelled": len(labels),
                         "usable": int(labels.isin(kj.VALID_LABELS).sum())})
    return pd.DataFrame(rows)


def is_complete(status: pd.DataFrame, per_set: int = 50) -> bool:
    return bool((status["labelled"] >= per_set).all())


def gold_files(package_root) -> Dict[str, Path]:
    """Sun et al.'s three hand-labelled comment sets in the package: file stem -> input file."""
    inputs = Path(package_root).resolve() / "llm_analysis" / "input"
    return {stem: inputs / f"{stem}.csv" for stem in kj.GOLD_SETS.values()}


def run_files(pipeline, local_client, spec: ModelSpec, ws: Workspace, review_files: Dict[str, Path],
              runs: Sequence[int] = RUNS, log=print, progress_every: float = 60):
    """The package's pipeline_for_review_file for every run x review file, in parallel threads. Outputs go to
    ws.output/<file stem>/ in the package's own layout; finished comments are skipped, so rerunning resumes.
    Returns (the package's log, {(run, stem): error} for pipelines that stopped with an error)."""
    for stem in review_files:   # made here: the package's own makedirs would race between threads
        (ws.output / stem).mkdir(parents=True, exist_ok=True)
    functions = {run: local_client.get_completion_function(spec.key, dict(spec.params, seed=run), "prompt")
                 for run in runs}
    stop = threading.Event()
    package_log = _PackageLog(ws.logs / f"pipeline-{spec.name}.log")
    stage1, stage2 = pipeline.suggestion_ectractor, pipeline.address_analyzer
    for module, stage in ((stage1, 1), (stage2, 2)):
        module.llm_model = spec.key   # names the output files
        module.response_function = _dispatcher(stage, functions, stop)
        module.print = package_log
    errors = {}

    def work(run, stem, path):
        _ctx.run = run
        try:
            pipeline.pipeline_for_review_file(str(path), run)
        except BaseException as e:   # reported after all threads finish
            errors[(run, stem)] = e

    threads = [threading.Thread(target=work, args=(run, stem, path), daemon=True)
               for run in runs for stem, path in review_files.items()]
    recorder, start, old_cwd = _ACTIVE["recorder"], time.time(), os.getcwd()
    os.chdir(ws.drive)   # the package writes to output/<comment set>/ relative to the working directory
    try:
        for t in threads:
            t.start()
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(timeout=progress_every / len(threads))
            if any(t.is_alive() for t in threads) and recorder is not None:
                c, minutes = recorder.counts, (time.time() - start) / 60
                log(f"  {minutes:5.1f} min | stage-1 calls {c['calls_stage1']}, stage-2 calls {c['calls_stage2']} | "
                    f"{c['completion_tokens'] / max(minutes * 60, 1):.0f} tokens/s | empty answers {c['no_answer']} | "
                    f"pipelines finished {sum(not t.is_alive() for t in threads)}/{len(threads)}")
    except KeyboardInterrupt:
        stop.set()
        log("interrupted: finishing the requests in flight, then stopping (finished comments are kept)")
        for t in threads:
            t.join()
        raise
    finally:
        os.chdir(old_cwd)
    return package_log, errors


def raise_pipeline_errors(errors: dict, n_pipelines: int) -> None:
    if errors:
        first = next(iter(errors.values()))
        raise RuntimeError(f"{len(errors)} of {n_pipelines} pipelines stopped with an error, e.g. "
                           f"{type(first).__name__}: {first}. Run the cell again to continue where they stopped.")


def run_pipeline(pipeline, local_client, spec: ModelSpec, ws: Workspace, package_root, runs: Sequence[int] = RUNS,
                 log=print, progress_every: float = 60) -> pd.DataFrame:
    """The package's pipeline for every run x hand-labelled comment set (run_files), then their status."""
    files = gold_files(package_root)
    package_log, errors = run_files(pipeline, local_client, spec, ws, files, runs, log, progress_every)
    status = output_status(ws, spec, runs)
    log(f"{spec.name}: {int(status['labelled'].sum())} labels written, {int(status['usable'].sum())} usable; "
        f"{package_log.parse_warnings} parse warnings from the package (details: {package_log.path})")
    raise_pipeline_errors(errors, len(files) * len(runs))
    return status


@contextlib.contextmanager
def served_model(ws: Workspace, spec: ModelSpec, package_root, port: int = DEFAULT_PORT, low_memory: bool = False,
                 session_info: Optional[dict] = None, record_path=None, final_status=None, log=print):
    """Weights, vLLM server, the package's pipeline pointed at it, and a smoke test; yields (pipeline, local client,
    session). On exit the server is stopped and the session (Hugging Face commit, server arguments, call counts and
    `final_status()` if given) is appended to `record_path` (default results/run-<model>.json)."""
    model_path = download_model(ws, spec, log)
    cmd = serve_command(ws, spec, model_path, port, low_memory)
    session = {"started": _now(), "hf_repo": spec.repo, "hf_commit": model_path.name, "low_memory": low_memory,
               "serve_args": cmd[2:], "request_params": spec.params, **(session_info or {})}
    _ACTIVE["recorder"] = CallRecorder(ws.logs / f"calls-{spec.name}.jsonl")
    proc = start_vllm(ws, cmd, spec, port, log)
    try:
        base_url = f"http://127.0.0.1:{port}"
        session["served_models"] = [m.get("id") for m in wait_vllm(base_url, proc, log=log).get("data", [])]
        log(f"vLLM is serving {session['served_models']}")
        pipeline, local_client = load_package_pipeline(package_root, base_url)
        register_model(spec)
        smoke_test(local_client, spec, log)
        yield pipeline, local_client, session
    finally:
        stop_vllm(proc, log)
        wait_gpu_free()
        session.update(finished=_now(), calls=dict(_ACTIVE["recorder"].counts))
        if final_status is not None:
            session["status"] = final_status().to_dict(orient="records")
        info_path = Path(record_path) if record_path else ws.results / f"run-{spec.name}.json"
        info = json.loads(info_path.read_text()) if info_path.exists() else {"model": asdict(spec), "sessions": []}
        info["sessions"].append(session)
        info_path.write_text(json.dumps(info, indent=2, default=str))
        _ACTIVE["recorder"] = None


def run_model(ws: Workspace, spec: ModelSpec, package_root, runs: Sequence[int] = RUNS, port: int = DEFAULT_PORT,
              low_memory: bool = False, extra: Optional[dict] = None, log=print) -> dict:
    """Everything for one model: weights, server, smoke test, the pipeline, stop. Skips models already finished.
    Writes results/run-<model>.json, with one entry per session."""
    status = output_status(ws, spec, runs)
    if is_complete(status):
        log(f"{spec.name}: all {len(runs)} runs are already finished; nothing to do")
        return {"model": spec.name, "status": status}
    with served_model(ws, spec, package_root, port, low_memory, session_info={"runs": list(runs), **(extra or {})},
                      final_status=lambda: output_status(ws, spec, runs), log=log) as (pipeline, local_client, session):
        status = run_pipeline(pipeline, local_client, spec, ws, package_root, runs, log)
    return {"model": spec.name, "status": status, "session": session}


# --------------------------------------------------------------------------------------------------------------------
# Scores

def run_scores(ws: Workspace, gold: pd.DataFrame, spec: ModelSpec, runs: Sequence[int] = RUNS) -> pd.DataFrame:
    """Every run scored on its own (average of the three comment sets), to show how much the runs differ."""
    rows = []
    for run in runs:
        pred = kj.read_package_run(ws.output, spec.key, spec.key, run)
        if pred is None:
            continue
        table, info = kj.score_by_source(pred, gold)
        row = {f"{view}: {metric}": table.loc["average", (view, metric)] * 100 for view, metric in kj.COLUMNS}
        rows.append(dict(row, model=spec.name, run=run, unusable=info["unusable"] + info["missing"]))
    out = pd.DataFrame(rows)
    return out.set_index(["model", "run"]).round(1) if len(out) else out


def majority_labels(ws: Workspace, spec: ModelSpec, runs: Sequence[int] = RUNS) -> pd.DataFrame:
    """Each comment's most frequent usable label across the runs (ties go to the earliest run's label)."""
    preds = [p for p in (kj.read_package_run(ws.output, spec.key, spec.key, r) for r in runs) if p is not None]
    if not preds:
        return pd.DataFrame(columns=["comment_id", "final_label", "agreement", "runs"])
    labels = collections.defaultdict(list)
    for pred in preds:
        for cid, label in zip(pred["comment_id"].map(kj.clean_comment_url), pred["final_label"]):
            if label in kj.VALID_LABELS:
                labels[cid].append(label)
    rows = []
    for cid, found in labels.items():
        label, count = collections.Counter(found).most_common(1)[0]
        rows.append({"comment_id": cid, "final_label": label, "agreement": count / len(preds), "runs": len(preds)})
    return pd.DataFrame(rows)


def kev_predictions(kev_dir) -> Dict[str, pd.DataFrame]:
    """Notebook 05's Kev predictions, if its Drive folder is there (Drive's duplicate copies, "name 2.csv", skipped)."""
    out = {}
    kev_dir = Path(kev_dir) if kev_dir else None
    if kev_dir is None or not kev_dir.is_dir():
        return out
    for f in sorted(kev_dir.glob("kev_gold150_*.csv")):
        slug = f.stem[len("kev_gold150_"):]
        if re.search(r" \(?\d+\)?$", slug) or slug.endswith(("_metrics", "_confidence")):
            continue
        out[f"Kev ({slug})"] = pd.read_csv(f, dtype=str)
    return out


def comparison(ws: Workspace, package_root, gold: pd.DataFrame, names: Sequence[str], runs: Sequence[int] = RUNS,
               kev_dir=None) -> pd.DataFrame:
    """One table like the paper's Table VII, in percent: the open-weight models (mean of their runs, as the paper
    reports, and the majority label of the runs), the paper's two judges, and Kev if its results are on Drive."""
    tables = {}
    for name in names:
        spec = MODELS[name]
        try:
            mean, n = kj.paper_judge_scores(package_root, gold, spec.key, spec.key, runs, out_dir=ws.output)
        except FileNotFoundError:
            continue
        tables[f"{name}, mean of {n} runs"] = mean
        majority = majority_labels(ws, spec, runs)
        tables[f"{name}, majority of {n} runs"] = kj.score_by_source(majority, gold)[0]
    for label, (s1, s2) in kj.PAPER_JUDGES.items():
        tables[label] = kj.paper_judge_scores(package_root, gold, s1, s2)[0]
    for label, pred in kev_predictions(kev_dir).items():
        tables[label] = kj.score_by_source(pred, gold)[0]
    out = pd.concat(tables, names=["judge", "source"]).rename(index=kj.SOURCE_NAMES, level="source")
    return (out * 100).round(1)


def call_stats(ws: Workspace, names: Sequence[str]) -> pd.DataFrame:
    """From the call records: per model and stage, how long the answers were and how many ended without one."""
    rows = []
    for name in names:
        path = ws.logs / f"calls-{MODELS[name].name}.jsonl"
        if not path.exists():
            continue
        calls = pd.read_json(path, lines=True)
        calls = calls[calls["stage"].isin([1, 2])]
        for stage, d in calls.groupby("stage"):
            tokens = pd.to_numeric(d["completion_tokens"], errors="coerce")
            rows.append({"model": name, "stage": int(stage), "calls": len(d),
                         "re-asked (no answer)": int((d["attempt"] > 0).sum()),
                         "cut at max_tokens": int((d["finish_reason"] == "length").sum()),
                         "output tokens, median": tokens.median(), "output tokens, 90th pct": tokens.quantile(0.9),
                         "output tokens, max": tokens.max(),
                         "prompt tokens, max": pd.to_numeric(d["prompt_tokens"], errors="coerce").max(),
                         "seconds per call, median": d["latency_s"].median()})
    return pd.DataFrame(rows).set_index(["model", "stage"]) if rows else pd.DataFrame()


def confusion(gold: pd.DataFrame, pred: pd.DataFrame) -> pd.DataFrame:
    """Hand label (rows) x model label (columns), 6 classes, named."""
    m = gold.assign(key=gold["Comment_URL"].map(kj.clean_comment_url)).merge(
        pred.assign(key=pred["comment_id"].map(kj.clean_comment_url))[["key", "final_label"]], on="key")
    names = [kj.LABEL_NAMES[c] for c in kj.VALID_LABELS]
    table = pd.crosstab(m["gold"].map(kj.LABEL_NAMES), m["final_label"].map(kj.LABEL_NAMES),
                        rownames=["hand label"], colnames=["model"])
    return table.reindex(index=names, columns=names, fill_value=0)
