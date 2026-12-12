"""Sun et al.'s two-stage judge, run unchanged from their replication package, with three API models, each on the
cheapest terms its provider offers for this kind of job:

  deepseek-v4-pro     DeepSeek's API, called only in its off-peak hours (half the peak price)
  gpt-6.2-sol         OpenAI's background mode with the 8-hour completion window (40% below Standard)
  claude-sonnet-5-5   Anthropic's Message Batches API (50% off)

As in llm_judge.py, nothing here re-implements the judge: the package's pipeline_for_review_file writes every output
file, with its own prompts, skip rules and parsers. But two of these three ways of paying less give their answers
hours later, while the package asks one prompt at a time and waits for the answer. So the package's pipeline runs as
a "sweep" with the answers received so far:

  1. sweep: run the pipeline for every run x comment set in a scratch folder. Its response function returns the
     stored answer to a prompt, or else records the prompt as pending and returns a placeholder;
  2. send the pending prompts. Stage 1 goes first: a Stage-2 prompt is only kept once the Stage-1 answers it was
     built from are real;
  3. store the answers when they arrive, and sweep again.

A run x comment set with nothing pending is finished. Its files are exactly what the package writes with those
answers, and they are copied to output/ in the package's layout, which is the one notebook 05b uses and the same
code scores. Everything is kept on disk (answers, the jobs sent), so stopping and running again continues.
"""
import collections
import contextlib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import pandas as pd

import kev_judge as kj
import llm_judge as lj

RUNS = (1, 2, 3, 4, 5)        # the paper ran every judge five times
EFFORT = "medium"             # the package asks o3-mini, the paper's Stage-2 judge, for reasoning_effort="medium"
MAX_OUTPUT_TOKENS = 32000     # reasoning + answer; the longest prompt is ~10k tokens
MAX_ATTEMPTS = 3              # after this many failed attempts a prompt gets NO_ANSWER: an unusable label, as in 05b
NO_ANSWER = lj.NO_ANSWER
PLACEHOLDER = "[pending: no answer yet]"   # what a sweep's response function returns for a prompt not yet answered
SMOKE_PROMPT = "Reply with the single word: ready"
PRICES_AS_OF = "2026-12-12"

# DeepSeek's pricing page (December 2026): "Peak hours are 01:00 - 04:00 and 06:00 - 10:00 UTC, Monday through
# Friday, excluding Chinese public holidays. All other hours are off-peak". Holidays are treated as peak here, so on
# those days this waits when it needn't. The page doesn't say whether a request is priced by when it starts or when
# it ends, so none starts less than PEAK_GUARD_MINUTES before a peak window, and none runs longer than that.
PEAK_HOURS_UTC = ((1, 4), (6, 10))
PEAK_GUARD_MINUTES = 30
DEEPSEEK_TIMEOUT = 25 * 60    # seconds, under the guard
DEEPSEEK_WORKERS = 32         # concurrent requests; DeepSeek allows 500 for deepseek-v4-pro
POLL_SAMPLE = 25              # OpenAI: open requests checked first at each check (see openai_poll)
# None means the SDK's default (the providers' public APIs). Changed only by the offline tests.
BASE_URLS = {"deepseek": "https://api.deepseek.com", "openai": None, "anthropic": None}


@dataclass
class ApiModel:
    name: str                  # short name used in the notebook and the state files
    key: str                   # name in the output files, after the package's registry keys (e.g. openai-o3-mini)
    provider: str              # "deepseek", "openai" or "anthropic"
    model_id: str
    terms: str
    secret: str                # environment variable (Colab secret) with the API key
    prices: Dict[str, float]   # USD per 1M tokens on these terms: input, cached_input, output (reasoning included)
    request: Dict              # request parameters besides the model and the prompt


MODELS = {
    "deepseek-v4-pro": ApiModel(
        name="deepseek-v4-pro", key="deepseek-v4-pro", provider="deepseek", model_id="deepseek-v4-pro",
        terms="off-peak hours only (half the peak price)", secret="DEEPSEEK_API_KEY",
        prices={"input": 0.66, "cached_input": 0.022, "output": 1.98},   # off-peak; peak is twice these
        # Thinking on, as the paper's DeepSeek-R1. DeepSeek's levels are low, high and max; it maps "medium" to high.
        request={"max_tokens": MAX_OUTPUT_TOKENS, "reasoning_effort": "high",
                 "extra_body": {"thinking": {"type": "enabled"}}},
    ),
    "gpt-6.2-sol": ApiModel(
        name="gpt-6.2-sol", key="openai-gpt-6.2-sol", provider="openai", model_id="gpt-6.2-sol",
        terms="background mode, 8-hour completion window (40% below Standard)", secret="OPENAI_API_KEY",
        prices={"input": 1.20, "cached_input": 0.06, "output": 6.00},    # Standard is 2.00 / 0.10 / 10.00
        # The discount needs background=True, the 8h window and Standard processing (service_tier "default").
        request={"reasoning": {"effort": EFFORT}, "max_output_tokens": MAX_OUTPUT_TOKENS, "background": True,
                 "background_options": {"completion_window": "8h"}, "service_tier": "default"},
    ),
    "claude-sonnet-5.5": ApiModel(
        name="claude-sonnet-5.5", key="claude-sonnet-5-5", provider="anthropic", model_id="claude-sonnet-5-5",
        terms="Message Batches API (50% off)", secret="ANTHROPIC_API_KEY",
        prices={"input": 1.00, "cached_input": 0.05, "output": 5.00},    # Batch rates; Standard is 2.00 / 10.00
        # Adaptive thinking (the default, so not set). The Batches API rejects the `fallbacks` parameter.
        request={"max_tokens": MAX_OUTPUT_TOKENS, "output_config": {"effort": EFFORT}},
    ),
}


class Workspace:
    """Everything this notebook produces, in one folder (on Drive in Colab)."""

    def __init__(self, root):
        self.root = Path(root).expanduser()
        self.output = self.root / "output"     # the package's own layout: output/<comment set>/<run files>
        self.state = self.root / "state"       # answers received and jobs sent, per model
        self.logs = self.root / "logs"
        self.results = self.root / "results"
        for d in (self.output, self.state, self.logs, self.results):
            d.mkdir(parents=True, exist_ok=True)

    def __repr__(self):
        return f"Workspace({str(self.root)!r})"


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def request_id(stage: int, run: int, prompt: str) -> str:
    """Stage, run and prompt hash; fits Anthropic's custom_id rules (64 characters of [A-Za-z0-9_-])."""
    return f"s{stage}-r{run}-" + hashlib.sha1(prompt.encode("utf-8")).hexdigest()[:24]


@dataclass
class Pending:
    id: str
    stage: int
    run: int
    stem: str
    prompt: str


class AnswerStore:
    """Every attempt as one JSON line: the answer or the error, tokens and cost. Append-only."""

    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        self.answers: Dict[str, str] = {}
        self.failures = collections.Counter()
        self.records: List[dict] = []
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                try:
                    self._index(json.loads(line))
                except ValueError:   # a line cut short when the runtime stopped mid-write
                    continue

    def _index(self, record: dict) -> None:
        self.records.append(record)
        if record.get("ok"):
            self.answers[record["id"]] = record["answer"]
        else:
            self.failures[record["id"]] += 1

    def add(self, record: dict) -> None:
        record = dict(record, time=_now())
        with self.lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            self._index(record)

    def answer(self, rid: str) -> Optional[str]:
        if rid in self.answers:
            return self.answers[rid]
        if self.failures[rid] >= MAX_ATTEMPTS:
            return NO_ANSWER
        return None


class JobBook:
    """What was sent and not yet collected: OpenAI response ids per prompt, Anthropic batch ids."""

    def __init__(self, path):
        self.path = Path(path)
        self.lock = threading.Lock()
        data = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.requests: Dict[str, dict] = data.get("requests", {})   # prompt id -> job
        self.batches: Dict[str, dict] = data.get("batches", {})     # batch id -> its prompt ids

    def save(self) -> None:
        with self.lock:
            tmp = self.path.with_name(self.path.name + ".tmp")
            tmp.write_text(json.dumps({"requests": self.requests, "batches": self.batches}, indent=1))
            tmp.replace(self.path)

    def in_flight(self) -> Set[str]:
        ids = {rid for rid, job in self.requests.items() if not job["done"]}
        for batch in self.batches.values():
            if not batch["done"]:
                ids.update(batch["ids"])
        return ids


def _stores(ws: Workspace, spec: ApiModel) -> Tuple[AnswerStore, JobBook]:
    return AnswerStore(ws.state / f"answers-{spec.name}.jsonl"), JobBook(ws.state / f"jobs-{spec.name}.json")


def _cost(spec: ApiModel, input_tokens, cached_tokens, output_tokens, factor: float = 1.0) -> float:
    p, cached = spec.prices, cached_tokens or 0
    uncached = max((input_tokens or 0) - cached, 0)
    return round(factor * (uncached * p["input"] + cached * p["cached_input"] + (output_tokens or 0) * p["output"])
                 / 1e6, 6)


def _attempt(store: AnswerStore, p) -> int:
    return store.failures[p.id] + 1


# --------------------------------------------------------------------------------------------------------------------
# The package's pipeline, run with the answers received so far

@contextlib.contextmanager
def _cwd(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


def load_pipeline(package_root):
    """The package's pipeline_for_sample, imported as llm_judge does (its call_llm is never called here: the
    response functions are replaced)."""
    pipeline, _ = lj.load_package_pipeline(package_root, "http://127.0.0.1:9")
    return pipeline


def _publish(src: Path, dst: Path, run: int) -> None:
    """Copy one run's files for one comment set (Suggestion_*, Addressed_*, their (f) and (record) files)."""
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.glob(f"*_p=3.12({run})*"):
        shutil.copy2(f, dst / f.name)


def sweep(pipeline, spec: ApiModel, ws: Workspace, package_root, store: AnswerStore,
          runs: Sequence[int] = RUNS) -> Tuple[Dict[str, Pending], List[Tuple[int, str]]]:
    """Run the package's pipeline for every run x comment set with the stored answers. Returns the prompts still
    needing an answer, and the (run, comment set) pairs that are finished (their files are now in ws.output)."""
    inputs = Path(package_root).resolve() / "llm_analysis" / "input"
    stems = list(kj.GOLD_SETS.values())
    pending: Dict[str, Pending] = {}
    where = {"run": None, "stem": None, "missing": 0}

    def responder(stage):
        def respond(prompt):
            rid = request_id(stage, where["run"], prompt)
            answer = store.answer(rid)
            if answer is not None:
                return answer
            where["missing"] += 1
            pending.setdefault(rid, Pending(rid, stage, where["run"], where["stem"], prompt))
            return PLACEHOLDER
        return respond

    log_path = ws.logs / f"pipeline-{spec.name}.log"
    log_path.write_text("")   # the package's messages from the latest sweep only
    package_log = lj._PackageLog(log_path)
    for module, stage in ((pipeline.suggestion_ectractor, 1), (pipeline.address_analyzer, 2)):
        module.llm_model = spec.key   # names the output files
        module.response_function = responder(stage)
        module.print = package_log
    finished = []
    with tempfile.TemporaryDirectory(prefix=f"sweep-{spec.name}-") as tmp, _cwd(tmp):
        for run in runs:
            for stem in stems:
                where.update(run=run, stem=stem, missing=0)
                pipeline.pipeline_for_review_file(str(inputs / f"{stem}.csv"), run)
                if not where["missing"]:
                    _publish(Path(tmp) / "output" / stem, ws.output / stem, run)
                    finished.append((run, stem))
    # A Stage-2 prompt built from a placeholder Stage-1 answer isn't the real prompt: keep Stage-2 prompts only for the
    # run x comment sets whose Stage 1 is answered.
    waiting = {(p.run, p.stem) for p in pending.values() if p.stage == 1}
    pending = {rid: p for rid, p in pending.items() if p.stage == 1 or (p.run, p.stem) not in waiting}
    return pending, finished


# --------------------------------------------------------------------------------------------------------------------
# Clients and a test request

SDK_MINIMUMS = {"openai": "3.68", "anthropic": "2.20"}   # tested with these; older ones lack background_options


def _version_tuple(v: str) -> Tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


def ensure_sdks(log=print) -> Dict[str, str]:
    """Install or upgrade the OpenAI and Anthropic SDKs in this kernel if they are missing or older than tested."""
    from importlib import metadata

    def version(pkg):
        try:
            return metadata.version(pkg)
        except metadata.PackageNotFoundError:
            return None

    need = [pkg for pkg, low in SDK_MINIMUMS.items()
            if version(pkg) is None or _version_tuple(version(pkg)) < _version_tuple(low)]
    if need:
        log("installing " + ", ".join(f"{p}>={SDK_MINIMUMS[p]}" for p in need))
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--upgrade",
                        *[f"{p}>={SDK_MINIMUMS[p]}" for p in need]], check=True)
        stale = [p for p in need if p in sys.modules]
        if stale:
            raise RuntimeError(f"an older {', '.join(stale)} was already imported in this session: "
                               "Runtime -> Restart session, then Run all")
    return {pkg: version(pkg) for pkg in SDK_MINIMUMS}


def _client(spec: ApiModel):
    if not os.environ.get(spec.secret):
        raise RuntimeError(f"{spec.name} needs the API key in {spec.secret} (a Colab secret with that name)")
    base_url = BASE_URLS[spec.provider]
    if spec.provider == "anthropic":
        import anthropic
        return anthropic.Anthropic(base_url=base_url, max_retries=4)
    from openai import OpenAI
    if spec.provider == "deepseek":
        return OpenAI(base_url=base_url, api_key=os.environ[spec.secret], timeout=DEEPSEEK_TIMEOUT, max_retries=2)
    return OpenAI(base_url=base_url, max_retries=4, timeout=120)


def _anthropic_text(message) -> str:
    return "".join(block.text for block in message.content if block.type == "text")


def smoke_test(spec: ApiModel, log=print) -> str:
    """One short request with the same settings (synchronous, at the normal price: a fraction of a cent), so a
    rejected parameter shows up before hundreds of prompts are sent."""
    client = _client(spec)
    if spec.provider == "deepseek":
        r = client.chat.completions.create(model=spec.model_id, messages=[{"role": "user", "content": SMOKE_PROMPT}],
                                           **dict(spec.request, max_tokens=2048))
        text = r.choices[0].message.content or ""
    elif spec.provider == "openai":
        params = {k: v for k, v in spec.request.items() if k not in ("background", "background_options")}
        r = client.responses.create(model=spec.model_id, input=SMOKE_PROMPT, **dict(params, max_output_tokens=2048))
        text = r.output_text or ""
    else:
        r = client.messages.create(model=spec.model_id, messages=[{"role": "user", "content": SMOKE_PROMPT}],
                                   **dict(spec.request, max_tokens=2048))
        text = _anthropic_text(r)
    if not text.strip():
        raise RuntimeError(f"{spec.name} gave no answer to a trivial prompt: {r}")
    log(f"{spec.name}: test request answered {text.strip()[:40]!r}")
    return text


def _too_many_failures(spec: ApiModel, ok: int, failed: List[str]) -> None:
    """Stop when a whole round failed (a wrong parameter, an empty balance): retrying would only use up attempts."""
    if len(failed) >= 10 and ok == 0:
        common = collections.Counter(failed).most_common(1)[0][0]
        raise RuntimeError(f"{spec.name}: all {len(failed)} answers collected this round failed, e.g. {common}. "
                           f"Fix the cause, then run again (failed prompts are sent again, up to {MAX_ATTEMPTS} "
                           f"attempts each).")


# --------------------------------------------------------------------------------------------------------------------
# DeepSeek: off-peak hours only

def _peak_windows(day) -> List[Tuple[datetime, datetime]]:
    if day.weekday() >= 5:
        return []
    start = datetime(day.year, day.month, day.day, tzinfo=timezone.utc)
    return [(start + timedelta(hours=a), start + timedelta(hours=b)) for a, b in PEAK_HOURS_UTC]


def is_peak(t: datetime) -> bool:
    return any(a <= t < b for a, b in _peak_windows(t.date()))


def next_peak_start(t: datetime) -> datetime:
    for days in range(8):
        for a, _ in _peak_windows((t + timedelta(days=days)).date()):
            if a > t:
                return a
    raise AssertionError("no peak window within a week")


def offpeak_ok(t: datetime, guard_minutes: float = PEAK_GUARD_MINUTES) -> bool:
    """Off-peak now, and the next peak window more than guard_minutes away."""
    return not is_peak(t) and next_peak_start(t) - t >= timedelta(minutes=guard_minutes)


def next_offpeak_ok(t: datetime, guard_minutes: float = PEAK_GUARD_MINUTES) -> datetime:
    """The first moment from t on when a DeepSeek request may start."""
    while not offpeak_ok(t, guard_minutes):
        current = [b for a, b in _peak_windows(t.date()) if a <= t < b]
        if current:
            t = current[0]
        else:   # just before a peak window: wait until it ends
            a = next_peak_start(t)
            t = [b for s, b in _peak_windows(a.date()) if s == a][0]
    return t


def deepseek_answer(spec: ApiModel, store: AnswerStore, todo: Sequence[Pending], log=print,
                    workers: int = DEEPSEEK_WORKERS, guard_minutes: float = PEAK_GUARD_MINUTES,
                    progress_every: float = 60) -> int:
    """Ask DeepSeek, `workers` prompts at a time, while it is off-peak. Returns how many were answered."""
    client = _client(spec)
    queue = collections.deque(todo)
    lock, stop = threading.Lock(), threading.Event()
    tally = {"ok": 0, "failed": []}

    def worker():
        while not stop.is_set() and offpeak_ok(utcnow(), guard_minutes):
            with lock:
                if not queue:
                    return
                p = queue.popleft()
            started, t0 = utcnow(), time.time()
            record = {"id": p.id, "stage": p.stage, "run": p.run, "attempt": _attempt(store, p),
                      "price_basis": "peak" if is_peak(started) else "off-peak"}
            try:
                r = client.chat.completions.create(model=spec.model_id,
                                                   messages=[{"role": "user", "content": p.prompt}], **spec.request)
                choice, usage = r.choices[0], r.usage
                text = choice.message.content or ""
                prompt_tokens = getattr(usage, "prompt_tokens", None)
                output_tokens = getattr(usage, "completion_tokens", None)
                hit = getattr(usage, "prompt_cache_hit_tokens", None)
                if hit is None:
                    hit = getattr(getattr(usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
                details = getattr(usage, "completion_tokens_details", None)
                ok = bool(text.strip())
                record.update(
                    ok=ok, answer=text if ok else "", finish=choice.finish_reason,
                    error=None if ok else f"no answer (finish_reason={choice.finish_reason})",
                    input_tokens=prompt_tokens, cached_tokens=hit, output_tokens=output_tokens,
                    reasoning_tokens=getattr(details, "reasoning_tokens", None),
                    reasoning_chars=len(lj._reasoning_text(choice.message)), latency_s=round(time.time() - t0, 1),
                    cost_usd=_cost(spec, prompt_tokens, hit, output_tokens,
                                   2.0 if record["price_basis"] == "peak" else 1.0))
            except Exception as e:   # recorded as a failed attempt; the prompt is sent again later
                record.update(ok=False, answer="", error=f"{type(e).__name__}: {e}"[:500],
                              latency_s=round(time.time() - t0, 1))
            store.add(record)
            with lock:
                if record["ok"]:
                    tally["ok"] += 1
                else:
                    tally["failed"].append(record["error"])
                    if len(tally["failed"]) >= 10 and not tally["ok"]:
                        stop.set()

    threads = [threading.Thread(target=worker, daemon=True) for _ in range(min(workers, len(queue)))]
    start = time.time()
    try:
        for t in threads:
            t.start()
        while any(t.is_alive() for t in threads):
            for t in threads:
                t.join(timeout=progress_every / max(len(threads), 1))
            if any(t.is_alive() for t in threads):
                log(f"  {spec.name}: {(time.time() - start) / 60:5.1f} min | answered {tally['ok']}, "
                    f"failed {len(tally['failed'])}, waiting {len(queue)}")
    except KeyboardInterrupt:
        stop.set()
        log("interrupted: finishing the requests in flight, then stopping (answers are kept)")
        for t in threads:
            t.join()
        raise
    _too_many_failures(spec, tally["ok"], tally["failed"])
    if queue and not offpeak_ok(utcnow(), guard_minutes):
        log(f"  {spec.name}: stopped for DeepSeek's peak hours with {len(queue)} prompts to go")
    return tally["ok"]


# --------------------------------------------------------------------------------------------------------------------
# OpenAI: background mode, 8-hour completion window

def openai_poll(spec: ApiModel, store: AnswerStore, book: JobBook, log=print, workers: int = 4,
                sample: int = POLL_SAMPLE) -> collections.Counter:
    """Collect the background responses that have finished. The oldest `sample` open requests are checked first,
    and the rest only if some of those have finished, so hours of waiting cost few status requests."""
    import openai
    client = _client(spec)
    open_ids = sorted((rid for rid, job in book.requests.items() if not job["done"]),
                      key=lambda rid: book.requests[rid]["submitted"])
    tally = {"ok": 0, "failed": []}
    lock = threading.Lock()

    def check(rid):
        job = book.requests[rid]
        record = {"id": rid, "stage": job["stage"], "run": job["run"], "attempt": job["attempt"], "job": job["job"]}
        try:
            resp = client.responses.retrieve(job["job"])
        except openai.NotFoundError as e:   # no longer stored: send the prompt again
            record.update(ok=False, answer="", error=f"response not found: {e}"[:500])
            resp = None
        except Exception as e:   # a network hiccup: try at the next check
            return f"not checked ({type(e).__name__})"
        if resp is not None:
            if resp.status in ("queued", "in_progress"):
                return resp.status
            usage = resp.usage
            text = (resp.output_text or "") if resp.status == "completed" else ""
            ok = bool(text.strip())
            reason = getattr(resp.incomplete_details, "reason", None) if resp.incomplete_details else None
            error = None if ok else (getattr(resp.error, "message", None) if resp.error else None) or \
                f"no answer (status={resp.status}, reason={reason})"
            cached = getattr(getattr(usage, "input_tokens_details", None), "cached_tokens", 0) or 0
            record.update(
                ok=ok, answer=text if ok else "", finish=resp.status if reason is None else f"{resp.status}: {reason}",
                error=error, service_tier=resp.service_tier,
                price_basis="8h background" if resp.service_tier in (None, "default") else f"tier {resp.service_tier}",
                input_tokens=getattr(usage, "input_tokens", None), cached_tokens=cached,
                output_tokens=getattr(usage, "output_tokens", None),
                reasoning_tokens=getattr(getattr(usage, "output_tokens_details", None), "reasoning_tokens", None),
                cost_usd=_cost(spec, getattr(usage, "input_tokens", 0), cached, getattr(usage, "output_tokens", 0)))
        store.add(record)
        with lock:
            job["done"] = True
            if record["ok"]:
                tally["ok"] += 1
            else:
                tally["failed"].append(record["error"])
        return "completed" if record["ok"] else "failed"

    with ThreadPoolExecutor(workers) as ex:
        statuses = collections.Counter(ex.map(check, open_ids[:sample]))
        if any(s not in ("queued", "in_progress") for s in statuses):
            statuses.update(ex.map(check, open_ids[sample:]))
    book.save()
    _too_many_failures(spec, tally["ok"], tally["failed"])
    return statuses


def openai_submit(spec: ApiModel, store: AnswerStore, book: JobBook, todo: Sequence[Pending], log=print,
                  workers: int = 8) -> int:
    """Send prompts as background requests. The first goes alone, so a rejected parameter stops the rest."""
    import openai
    client = _client(spec)
    sent, full = [0], threading.Event()

    def send(p: Pending):
        if full.is_set():
            return
        try:
            resp = client.responses.create(model=spec.model_id, input=p.prompt, metadata={"judge_id": p.id},
                                           **spec.request)
        except openai.RateLimitError:   # the background queue limit: the rest go at a later check
            full.set()
            return
        with book.lock:
            book.requests[p.id] = {"job": resp.id, "stage": p.stage, "run": p.run, "submitted": _now(),
                                   "attempt": _attempt(store, p), "done": False}
            sent[0] += 1
            save = sent[0] % 50 == 0
        if save:
            book.save()

    try:
        send(todo[0])
        with ThreadPoolExecutor(workers) as ex:
            list(ex.map(send, todo[1:]))
    finally:
        book.save()
    if full.is_set():
        log(f"  {spec.name}: OpenAI's background queue is full; {len(todo) - sent[0]} prompts go at a later check")
    return sent[0]


# --------------------------------------------------------------------------------------------------------------------
# Anthropic: Message Batches

def anthropic_poll(spec: ApiModel, store: AnswerStore, book: JobBook, log=print) -> collections.Counter:
    """Collect the results of the batches that have ended."""
    client = _client(spec)
    statuses = collections.Counter()
    tally = {"ok": 0, "failed": []}
    for batch_id, batch in book.batches.items():
        if batch["done"]:
            continue
        info = client.messages.batches.retrieve(batch_id)
        if info.processing_status != "ended":
            statuses[info.processing_status] += 1
            continue
        seen = set()
        for result in client.messages.batches.results(batch_id):
            rid = result.custom_id
            seen.add(rid)
            stage, run = batch["meta"][rid]
            record = {"id": rid, "stage": stage, "run": run, "attempt": batch["attempts"][rid], "job": batch_id}
            kind = result.result.type
            if kind == "succeeded":
                msg = result.result.message
                text, usage = _anthropic_text(msg), msg.usage
                ok = bool(text.strip()) and msg.stop_reason != "refusal"
                cached = getattr(usage, "cache_read_input_tokens", 0) or 0
                total_in = (usage.input_tokens or 0) + cached + (getattr(usage, "cache_creation_input_tokens", 0) or 0)
                record.update(ok=ok, answer=text if ok else "", finish=msg.stop_reason, price_basis="batch",
                              error=None if ok else f"no answer (stop_reason={msg.stop_reason})",
                              input_tokens=total_in, cached_tokens=cached, output_tokens=usage.output_tokens,
                              cost_usd=_cost(spec, total_in, cached, usage.output_tokens))
            else:
                detail = ""
                if kind == "errored":
                    err = getattr(result.result.error, "error", None)
                    detail = f": {getattr(err, 'type', '')} {getattr(err, 'message', '')}".rstrip()
                record.update(ok=False, answer="", finish=kind, error=f"{kind}{detail}"[:500])
            store.add(record)
            if record["ok"]:
                tally["ok"] += 1
            else:
                tally["failed"].append(record["error"])
        for rid in set(batch["ids"]) - seen:
            stage, run = batch["meta"][rid]
            store.add({"id": rid, "stage": stage, "run": run, "attempt": batch["attempts"][rid], "job": batch_id,
                       "ok": False, "answer": "", "error": "no result in the batch"})
            tally["failed"].append("no result in the batch")
        batch["done"] = True
        book.save()
        statuses["ended"] += 1
    _too_many_failures(spec, tally["ok"], tally["failed"])
    return statuses


def anthropic_submit(spec: ApiModel, store: AnswerStore, book: JobBook, todo: Sequence[Pending], log=print) -> int:
    """Send all pending prompts as one batch."""
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request
    client = _client(spec)
    requests = [Request(custom_id=p.id, params=MessageCreateParamsNonStreaming(
        model=spec.model_id, messages=[{"role": "user", "content": p.prompt}], **spec.request)) for p in todo]
    batch = client.messages.batches.create(requests=requests)
    book.batches[batch.id] = {"submitted": _now(), "ids": [p.id for p in todo],
                              "meta": {p.id: [p.stage, p.run] for p in todo},
                              "attempts": {p.id: _attempt(store, p) for p in todo}, "done": False}
    book.save()
    log(f"  {spec.name}: batch {batch.id} sent with {len(todo)} prompts")
    return len(todo)


# --------------------------------------------------------------------------------------------------------------------
# One step for one model, and the loop over all of them

def _local(t: datetime, tz: Optional[str]) -> str:
    if tz:
        from zoneinfo import ZoneInfo
        return f"{t:%a %H:%M} UTC ({t.astimezone(ZoneInfo(tz)):%a %H:%M} {tz})"
    return f"{t:%a %H:%M} UTC"


def advance(name: str, pipeline, ws: Workspace, package_root, runs: Sequence[int] = RUNS, tested: Optional[set] = None,
            tz: Optional[str] = None, log=print) -> dict:
    """Collect what has arrived, sweep, and send what is pending (DeepSeek: answered now, if off-peak).
    Returns this model's state; 'wake' is when there may be something to do next."""
    spec = MODELS[name]
    tested = tested if tested is not None else set()
    store, book = _stores(ws, spec)
    if spec.provider == "openai" and book.in_flight():
        openai_poll(spec, store, book, log)
    elif spec.provider == "anthropic" and book.in_flight():
        anthropic_poll(spec, store, book, log)
    pending, finished = sweep(pipeline, spec, ws, package_root, store, runs)
    wake = None
    if spec.provider == "deepseek":
        while pending:
            now = utcnow()
            if not offpeak_ok(now):
                wake = next_offpeak_ok(now)
                log(f"  {name}: DeepSeek is in or near peak hours; next start {_local(wake, tz)}")
                break
            if name not in tested:
                smoke_test(spec, log)
                tested.add(name)
            answered = deepseek_answer(spec, store, list(pending.values()), log)
            before = len(pending)
            pending, finished = sweep(pipeline, spec, ws, package_root, store, runs)
            if not answered and len(pending) >= before:
                break
    else:
        in_flight = book.in_flight()
        todo = [p for p in pending.values() if p.id not in in_flight]
        if todo:
            if name not in tested:
                smoke_test(spec, log)
                tested.add(name)
            if spec.provider == "openai":
                n = openai_submit(spec, store, book, todo, log)
                log(f"  {name}: {n} prompts sent as background requests (8-hour window)")
            else:
                anthropic_submit(spec, store, book, todo, log)
    in_flight = book.in_flight()
    stages = collections.Counter(p.stage for p in pending.values())
    return {"model": name, "done": not pending, "finished": len(finished), "of": len(runs) * len(kj.GOLD_SETS),
            "stage1 pending": stages[1], "stage2 pending": stages[2],
            "in flight": len(in_flight & set(pending)), "wake": wake}


def run_until_done(names: Sequence[str], pipeline, ws: Workspace, package_root, runs: Sequence[int] = RUNS,
                   max_hours: float = 12, poll_minutes: float = 10, tz: Optional[str] = None, log=print) -> pd.DataFrame:
    """Advance every model until all are finished or max_hours have passed. Stopping early is safe: the requests
    already sent keep going at the providers, and running this again collects them."""
    order = sorted(names, key=lambda n: MODELS[n].provider == "deepseek")   # send the batch jobs before DeepSeek
    deadline, tested, states, errors = time.time() + max_hours * 3600, set(), {}, {}
    while True:
        for name in order:
            if name in errors or states.get(name, {}).get("done"):
                continue
            try:
                states[name] = advance(name, pipeline, ws, package_root, runs, tested, tz, log)
            except Exception as e:
                errors[name] = f"{type(e).__name__}: {e}"
                log(f"!! {name} stopped: {errors[name]}")
        log(f"[{_now()}] " + " | ".join(
            f"{n}: {s['finished']}/{s['of']} finished, pending {s['stage1 pending']}+{s['stage2 pending']} "
            f"({s['in flight']} sent)" for n, s in states.items()))
        active = [n for n in order if n not in errors and not states.get(n, {}).get("done")]
        if not active:
            break
        wake = time.time() + poll_minutes * 60
        if all(states[n]["wake"] is not None for n in active):   # only DeepSeek, waiting for off-peak hours
            wake = max(wake, min(states[n]["wake"].timestamp() for n in active))
        if wake > deadline:
            log(f"stopping after {max_hours} h: run this cell again later to continue")
            break
        while time.time() < wake:
            time.sleep(min(30, max(wake - time.time(), 0)))
    table = pd.DataFrame([dict(s, error=errors.get(n)) for n, s in states.items()] +
                         [{"model": n, "error": e} for n, e in errors.items() if n not in states])
    return table.drop(columns="wake", errors="ignore").set_index("model") if len(table) else table


# --------------------------------------------------------------------------------------------------------------------
# Status, spend and scores

def output_status(ws: Workspace, names: Sequence[str], runs: Sequence[int] = RUNS) -> pd.DataFrame:
    """Per model, run and comment set: how many comments have a final label, and how many of those are usable."""
    rows = []
    for name in names:
        key = MODELS[name].key
        for run in runs:
            for source, stem in kj.GOLD_SETS.items():
                f = kj.package_output_file(ws.output, stem, key, key, run)
                labels = pd.read_csv(f, dtype=str)["Resolution_Formated"].str.strip() if f.exists() else pd.Series([], dtype=str)
                rows.append({"model": name, "run": run, "source": source, "labelled": len(labels),
                             "usable": int(labels.isin(kj.VALID_LABELS).sum())})
    return pd.DataFrame(rows)


def spend(ws: Workspace, names: Sequence[str]) -> pd.DataFrame:
    """Per model and stage, from the stored attempts: answers, failures, tokens and cost on each model's terms."""
    rows = []
    for name in names:
        records = AnswerStore(ws.state / f"answers-{name}.jsonl").records
        if not records:
            continue
        d = pd.DataFrame(records)
        for col in ("input_tokens", "cached_tokens", "output_tokens", "reasoning_tokens", "cost_usd"):
            d[col] = pd.to_numeric(d[col], errors="coerce") if col in d else float("nan")
        for stage, g in d.groupby("stage"):
            rows.append({"model": name, "stage": int(stage), "answers": int(g["ok"].sum()),
                         "failed attempts": int((~g["ok"].astype(bool)).sum()),
                         "input tokens": int(g["input_tokens"].sum()), "cached input tokens": int(g["cached_tokens"].sum()),
                         "output tokens": int(g["output_tokens"].sum()),
                         "reasoning tokens": int(g["reasoning_tokens"].sum()),
                         "output tokens per answer, median": g.loc[g["ok"].astype(bool), "output_tokens"].median(),
                         "cost USD": round(float(g["cost_usd"].sum()), 2)})
    table = pd.DataFrame(rows)
    if not len(table):
        return table
    table = table.set_index(["model", "stage"])
    total = table.groupby(level="model").sum(numeric_only=True)
    total["output tokens per answer, median"] = float("nan")
    total.index = pd.MultiIndex.from_tuples([(m, "all") for m in total.index], names=["model", "stage"])
    return pd.concat([table, total]).sort_index()


def gave_up(ws: Workspace, names: Sequence[str]) -> pd.DataFrame:
    """Prompts that failed MAX_ATTEMPTS times and got NO_ANSWER (an unusable label), with their last error."""
    rows = []
    for name in names:
        store = AnswerStore(ws.state / f"answers-{name}.jsonl")
        last = {r["id"]: r for r in store.records if not r.get("ok")}
        for rid, n in store.failures.items():
            if n >= MAX_ATTEMPTS and rid not in store.answers:
                rows.append({"model": name, "id": rid, "attempts": n, "last error": last[rid].get("error")})
    return pd.DataFrame(rows)


def majority_labels(out_dir, key: str, runs: Sequence[int] = RUNS) -> pd.DataFrame:
    """Each comment's most frequent usable label across the runs (ties go to the earliest run's label)."""
    preds = [p for p in (kj.read_package_run(out_dir, key, key, r) for r in runs) if p is not None]
    labels = collections.defaultdict(list)
    for pred in preds:
        for cid, label in zip(pred["comment_id"].map(kj.clean_comment_url), pred["final_label"]):
            if label in kj.VALID_LABELS:
                labels[cid].append(label)
    rows = []
    for cid, found in labels.items():
        label, count = collections.Counter(found).most_common(1)[0]
        rows.append({"comment_id": cid, "final_label": label, "agreement": count / len(preds), "runs": len(preds)})
    return pd.DataFrame(rows, columns=["comment_id", "final_label", "agreement", "runs"])


def comparison(package_root, gold: pd.DataFrame, judges: Dict[str, Tuple[Path, str]], runs: Sequence[int] = RUNS,
               kev_dir=None) -> pd.DataFrame:
    """One table like the paper's Table VII, in percent. `judges` maps a label to (output folder, key) for models
    run with the package's pipeline (this notebook's, and 05b's if given); each gets the mean of its runs, as the
    paper reports, and the majority label of the runs. Then the paper's two judges, and Kev if its results are there."""
    tables = {}
    for label, (out_dir, key) in judges.items():
        try:
            mean, n = kj.paper_judge_scores(package_root, gold, key, key, runs, out_dir=out_dir)
        except FileNotFoundError:
            continue
        tables[f"{label}, mean of {n} runs"] = mean
        tables[f"{label}, majority of {n} runs"] = kj.score_by_source(majority_labels(out_dir, key, runs), gold)[0]
    for label, (s1, s2) in kj.PAPER_JUDGES.items():
        tables[label] = kj.paper_judge_scores(package_root, gold, s1, s2)[0]
    for label, pred in lj.kev_predictions(kev_dir).items():
        tables[label] = kj.score_by_source(pred, gold)[0]
    out = pd.concat(tables, names=["judge", "source"]).rename(index=kj.SOURCE_NAMES, level="source")
    return (out * 100).round(1)


def run_scores(out_dir, key: str, label: str, gold: pd.DataFrame, runs: Sequence[int] = RUNS) -> pd.DataFrame:
    """Every run scored on its own (average of the three comment sets), to show how much the runs differ."""
    rows = []
    for run in runs:
        pred = kj.read_package_run(out_dir, key, key, run)
        if pred is None:
            continue
        table, info = kj.score_by_source(pred, gold)
        row = {f"{view}: {metric}": table.loc["average", (view, metric)] * 100 for view, metric in kj.COLUMNS}
        rows.append(dict(row, model=label, run=run, unusable=info["unusable"] + info["missing"]))
    out = pd.DataFrame(rows)
    return out.set_index(["model", "run"]).round(1) if len(out) else out


def settings(names: Sequence[str]) -> dict:
    """The models and request settings, for the results folder."""
    return {"prices_as_of": PRICES_AS_OF, "max_attempts": MAX_ATTEMPTS, "peak_hours_utc": PEAK_HOURS_UTC,
            "peak_guard_minutes": PEAK_GUARD_MINUTES,
            "models": {n: {"model_id": MODELS[n].model_id, "key": MODELS[n].key, "terms": MODELS[n].terms,
                           "prices_per_1m": MODELS[n].prices, "request": MODELS[n].request} for n in names}}
