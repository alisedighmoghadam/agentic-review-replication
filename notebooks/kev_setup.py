"""Install and run a local Kev server for the RQ2 judge (see kev_judge.py and 05_kev_validation.ipynb).

Kev (https://github.com/jaredpalmer/kev, Apache-2.0) is a family of open "decision models": they read a text and
answer multiple-choice questions about it with calibrated probabilities, in one forward pass and without writing text.
Kev needs Python 3.12 or 3.13 (this project's venv is 3.9), so it gets its own environment, made with uv.

This file uses only the standard library, so any Python >= 3.7 can run it, e.g. a cluster login node's python3.

    python3 kev_setup.py all   --work-dir ~/kev_work --model jaredpalmer/kev-4b@v1.0   # needs internet
    python3 kev_setup.py gpu   --work-dir ~/kev_work                                    # on a GPU node
    python3 kev_setup.py serve --work-dir ~/kev_work --model jaredpalmer/kev-4b@v1.0   # server in the foreground

Everything goes under --work-dir (about 15 GB for Kev-4B, 25 GB for Kev-9B, so not a small $HOME quota):
    kev-env/   Kev's Python environment            hf/        Hugging Face cache (the model weights)
    sun2025/   Sun et al.'s replication package    outputs/   results            logs/   server logs
"""
import argparse
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional

# Kev's own Modal deployment script (skills/kev-deploy/scripts/kev_serve.py) installs this commit plus the two pins
# below, so this is the combination its authors serve in production.
KEV_REPO = "https://github.com/jaredpalmer/kev.git"
KEV_REF = "0a7b8d15dbac63baa096feb5893e414df81f48fc"
KEV_PYTHON = "3.13"
FUSED_KERNEL_PINS = ["flash-linear-attention==0.5.2", "triton>=3.7.1"]   # optional: ~1/3 less GPU time per request

DEFAULT_MODEL = "jaredpalmer/kev-4b@v1.0"   # Kev 1.0 tag: always the same weights
DEFAULT_PORT = 8009

# GPU memory each model needs (GiB), from Kev's README and model cards: Kev-4B 14.3 GB resident, Kev-9B about 17 GB
# ("fits one 24 GB-class GPU"), Kev-27B about 66 GB (80 GB card).
MIN_GPU_GIB = {"kev-0.8b": 4, "kev-4b": 16, "kev-9b": 20, "kev-27b": 75}

# Sun et al.'s online appendix (Zenodo record 19562450, published 2026-04-14).
PACKAGE_URL = "https://zenodo.org/api/records/19562450/files/AIReviewActionAnalysis.zip/content"
PACKAGE_MD5 = "93cabf0873330f4d75d570d5bf5f31b0"
PACKAGE_DIRNAME = "AIReviewActionAnalysis(Zenodo)"


class WorkDir:
    """The folder layout under --work-dir."""

    def __init__(self, root):
        self.root = Path(root).expanduser().resolve()
        self.env = self.root / "kev-env"
        self.hf = self.root / "hf"
        self.package = self.root / "sun2025"
        self.outputs = self.root / "outputs"
        self.logs = self.root / "logs"

    @property
    def python(self) -> str:
        return str(self.env / "bin" / "python")

    def __repr__(self):
        return f"WorkDir({str(self.root)!r})"


def as_work(work) -> WorkDir:
    return work if isinstance(work, WorkDir) else WorkDir(work)


def model_size(model: str) -> Optional[str]:
    m = re.search(r"kev-(0\.8b|4b|9b|27b)", model.lower())
    return f"kev-{m.group(1)}" if m else None


# --------------------------------------------------------------------------------------------------------------------
# Running commands (output is captured and printed line by line, so it shows up in a notebook cell too)

def _run(cmd: List[str], log=print, env: Optional[Dict[str, str]] = None, echo: bool = True) -> List[str]:
    log("$ " + " ".join(str(c) for c in cmd))
    proc = subprocess.Popen([str(c) for c in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                            universal_newlines=True)
    lines = []
    for line in proc.stdout:
        line = line.rstrip()
        lines.append(line)
        if echo:
            log("  " + line)
    if proc.wait():
        raise subprocess.CalledProcessError(proc.returncode, cmd, output="\n".join(lines[-40:]))
    return lines


def uv_command(log=print) -> List[str]:
    """How to call uv: the one on PATH, or `python -m uv` (installed with pip if missing)."""
    if shutil.which("uv"):
        return ["uv"]
    via_python = [sys.executable, "-m", "uv"]

    def works() -> bool:
        return subprocess.run(via_python + ["--version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0

    if works():
        return via_python
    log("uv not found; installing it with pip")
    for extra in ([], ["--user"]):
        subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "uv"] + extra)
        if works():
            return via_python
    raise RuntimeError("could not install uv with pip; install it from https://docs.astral.sh/uv/ and retry")


def _probe(work: WorkDir, code: str) -> subprocess.CompletedProcess:
    return subprocess.run([work.python, "-c", code], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                          universal_newlines=True)


def kev_installed(work) -> bool:
    work = as_work(work)
    return Path(work.python).exists() and _probe(work, "import kev.serve").returncode == 0


# --------------------------------------------------------------------------------------------------------------------
# Setup steps

def install(work, kev_ref: str = KEV_REF, fused_kernels: bool = True, force: bool = False, log=print) -> None:
    """Create kev-env/ (Python 3.13) and install Kev at `kev_ref`, plus the optional fused-kernel packages."""
    work = as_work(work)
    if force and work.env.exists():
        shutil.rmtree(work.env)
    if kev_installed(work):
        log(f"Kev is already installed in {work.env}")
        return
    uv = uv_command(log)
    env = dict(os.environ, UV_NO_PROGRESS="1")
    work.root.mkdir(parents=True, exist_ok=True)
    if not Path(work.python).exists():
        _run(uv + ["venv", "--python", KEV_PYTHON, str(work.env)], log, env)
    _run(uv + ["pip", "install", "--python", work.python, f"kev[serve] @ git+{KEV_REPO}@{kev_ref}"], log, env)
    if fused_kernels:
        try:
            _run(uv + ["pip", "install", "--python", work.python] + FUSED_KERNEL_PINS, log, env)
        except subprocess.CalledProcessError as e:
            log(f"[warn] fused kernels not installed (exit {e.returncode}); Kev still works, only slower")
    probe = _probe(work, "import kev.serve")
    if probe.returncode:
        raise RuntimeError(f"Kev installed but does not import:\n{probe.stderr[-3000:]}")
    log(f"Kev installed in {work.env}")


_GPU_PROBE = r"""
import json, torch
r = {"torch": torch.__version__, "cuda_build": torch.version.cuda, "cuda": torch.cuda.is_available()}
if r["cuda"]:
    p = torch.cuda.get_device_properties(0)
    r.update(name=p.name, capability=list(torch.cuda.get_device_capability(0)),
             memory_gib=round(p.total_memory / 2**30, 1), count=torch.cuda.device_count(),
             bf16=torch.cuda.is_bf16_supported())
try:
    import fla
    r["fla"] = getattr(fla, "__version__", "installed")
except Exception:
    r["fla"] = None
print(json.dumps(r))
"""


def gpu_report(work, log=print) -> dict:
    """What PyTorch inside kev-env sees: GPU name, compute capability, memory, bf16 support."""
    work = as_work(work)
    out = _probe(work, _GPU_PROBE)
    if out.returncode:
        raise RuntimeError(f"GPU probe failed:\n{out.stderr[-3000:]}")
    report = json.loads(out.stdout.strip().splitlines()[-1])
    if report.get("cuda"):
        log(f"GPU: {report['name']} | compute capability {report['capability'][0]}.{report['capability'][1]} | "
            f"{report['memory_gib']} GiB | bf16 {report['bf16']} | torch {report['torch']} (CUDA {report['cuda_build']}) | "
            f"fused kernels: {report['fla'] or 'no'}")
    else:
        log(f"No CUDA GPU visible to torch {report['torch']} (CUDA build {report['cuda_build']})")
    return report


def check_gpu(report: dict, model: str = DEFAULT_MODEL, log=print) -> List[str]:
    """Raise if there is no GPU; return (and print) warnings if the GPU looks too small or too old for `model`."""
    if not report.get("cuda"):
        raise RuntimeError(
            "torch in kev-env sees no CUDA GPU. Colab: Runtime > Change runtime type > L4 or A100. Cluster: run this on a "
            "GPU node; if `nvidia-smi` works there, the NVIDIA driver may be older than this torch build "
            f"(CUDA {report.get('cuda_build')}) supports.")
    warnings = []
    major, minor = report["capability"]
    if (major, minor) < (8, 0):
        warnings.append(f"{report['name']} (compute capability {major}.{minor}) is older than Ampere: no bf16 and no "
                        "fused kernels, so Kev may fail or be slow. Use an Ampere or newer GPU (A5000, L4, A100, ...).")
    need = MIN_GPU_GIB.get(model_size(model) or "")
    if need and report["memory_gib"] < need:
        warnings.append(f"{model} needs about {need} GiB of GPU memory; {report['name']} has {report['memory_gib']} GiB.")
    for w in warnings:
        log("[warn] " + w)
    if not warnings:
        log(f"{report['name']} is suitable for {model}")
    return warnings


_PREFETCH = r"""
import json, os, sys
from huggingface_hub import snapshot_download
repo, _, rev = sys.argv[1].partition("@")
path = snapshot_download(repo, revision=rev or None)
print(f"{repo}@{rev or 'main'} -> {path}")
bases = set()
for folder, _, files in os.walk(path):
    if "adapter_config.json" in files:
        cfg = json.load(open(os.path.join(folder, "adapter_config.json")))
        if cfg.get("base_model_name_or_path"):
            bases.add((cfg["base_model_name_or_path"], cfg.get("revision")))
for base, base_rev in sorted(bases, key=str):
    if os.path.isabs(base) or base.count("/") != 1:
        print(f"skipping base {base!r}: not a Hugging Face repo id")
        continue
    print(f"{base}@{base_rev or 'main'} -> {snapshot_download(base, revision=base_rev)}")
"""


def prefetch(work, model: str = DEFAULT_MODEL, log=print) -> None:
    """Download the Kev weights (and the base model an adapter needs) into work/hf, for compute nodes without internet.

    Best effort: Kev's server downloads anything still missing when it starts. If compute nodes are offline and the
    server still tries to download, start it once on a machine with internet using the same --work-dir."""
    work = as_work(work)
    work.hf.mkdir(parents=True, exist_ok=True)
    _run([work.python, "-c", _PREFETCH, model], log, dict(os.environ, HF_HOME=str(work.hf)))


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def fetch_package(work, log=print) -> Path:
    """Download and unpack Sun et al.'s replication package (44 MB) into work/sun2025; return its root folder."""
    work = as_work(work)
    root = work.package / PACKAGE_DIRNAME
    if (root / "llm_analysis" / "labeled").is_dir():
        return root
    work.package.mkdir(parents=True, exist_ok=True)
    zip_path = work.package / "AIReviewActionAnalysis.zip"
    if not zip_path.exists() or _md5(zip_path) != PACKAGE_MD5:
        log(f"downloading {PACKAGE_URL}")
        part = zip_path.with_suffix(".part")
        request = urllib.request.Request(PACKAGE_URL, headers={"User-Agent": "research-replication-client"})
        with urllib.request.urlopen(request, timeout=300) as response, open(part, "wb") as out:
            shutil.copyfileobj(response, out, 1 << 20)
        if _md5(part) != PACKAGE_MD5:
            raise RuntimeError(f"{part} does not match the published MD5 {PACKAGE_MD5}; delete it and retry")
        part.replace(zip_path)
    base = work.package.resolve()
    with zipfile.ZipFile(zip_path) as z:
        members = [m for m in z.namelist() if not m.startswith("__MACOSX/") and not m.endswith(".DS_Store")]
        for m in members:
            if not str((base / m).resolve()).startswith(str(base)):
                raise RuntimeError(f"unsafe path in zip: {m}")
        z.extractall(base, members)
    log(f"replication package ready: {root}")
    return root


# --------------------------------------------------------------------------------------------------------------------
# Server

def _get_json(url: str, api_key: Optional[str] = None, timeout: float = 10) -> dict:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def tail(path, lines: int = 40) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return "\n".join(f.read().splitlines()[-lines:])
    except OSError:
        return "(no log)"


def start_server(work, model: str = DEFAULT_MODEL, port: int = DEFAULT_PORT, device: str = "cuda",
                 api_key: Optional[str] = None, offline: bool = False, extra_env: Optional[Dict[str, str]] = None,
                 log=print) -> subprocess.Popen:
    """Start `python -m kev.serve` in the background; its output goes to work/logs/kev-server-<port>.log.

    device="cuda" makes Kev fail instead of quietly falling back to the CPU. offline=True sets HF_HUB_OFFLINE=1."""
    work = as_work(work)
    url = f"http://127.0.0.1:{port}"
    try:
        _get_json(url + "/v1/models", api_key, timeout=3)
        raise RuntimeError(f"something already answers on port {port}: stop it first (or use that server instead)")
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"something already answers on port {port} (HTTP {e.code}): stop it first") from e
    except (urllib.error.URLError, OSError, ValueError):
        pass
    work.logs.mkdir(parents=True, exist_ok=True)
    work.hf.mkdir(parents=True, exist_ok=True)
    log_path = work.logs / f"kev-server-{port}.log"
    env = dict(os.environ, HF_HOME=str(work.hf), PYTHONUNBUFFERED="1")
    if offline:
        env["HF_HUB_OFFLINE"] = "1"
    if api_key:
        env["KEV_API_KEY"] = api_key
    env.update(extra_env or {})
    log_file = open(log_path, "a", encoding="utf-8")
    log_file.write(f"\n===== {time.strftime('%Y-%m-%d %H:%M:%S')} starting {model} on port {port} =====\n")
    log_file.flush()
    proc = subprocess.Popen([work.python, "-m", "kev.serve", "--run", model, "--port", str(port), "--device", device],
                            stdout=log_file, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    proc.log_path = log_path
    proc.log_file = log_file
    log(f"Kev server starting (pid {proc.pid}); log: {log_path}")
    return proc


def wait_ready(base_url: str, proc: Optional[subprocess.Popen] = None, timeout: float = 1800, poll: float = 5,
               api_key: Optional[str] = None, log=print) -> dict:
    """Wait until GET /v1/models answers and return it. The first start downloads the weights, so allow minutes."""
    started = time.time()
    last_note = started
    while True:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"Kev server exited with code {proc.returncode}. Last log lines:\n"
                               f"{tail(getattr(proc, 'log_path', ''))}")
        try:
            return _get_json(base_url.rstrip("/") + "/v1/models", api_key)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise RuntimeError(f"Kev server refused the API key (HTTP {e.code})") from e
        except (urllib.error.URLError, OSError, ValueError):
            pass
        waited = time.time() - started
        if waited > timeout:
            raise TimeoutError(f"Kev server not ready after {waited:.0f} s. Last log lines:\n"
                               f"{tail(getattr(proc, 'log_path', ''))}")
        if time.time() - last_note >= 60:
            log(f"waiting for Kev ({waited:.0f} s; the first start downloads the weights and compiles kernels)")
            last_note = time.time()
        time.sleep(poll)


def stop_server(proc: Optional[subprocess.Popen], log=print) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        except ProcessLookupError:
            pass
        log(f"Kev server (pid {proc.pid}) stopped")
    log_file = getattr(proc, "log_file", None)
    if log_file is not None:
        log_file.close()


# --------------------------------------------------------------------------------------------------------------------
# Command line

def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["all", "install", "package", "prefetch", "gpu", "serve"],
                    help="all = install + package + prefetch (needs internet)")
    ap.add_argument("--work-dir", default=os.environ.get("KEV_WORK", "~/kev_work"))
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--port", type=int, default=DEFAULT_PORT)
    ap.add_argument("--kev-ref", default=KEV_REF)
    ap.add_argument("--force", action="store_true", help="reinstall kev-env from scratch")
    ap.add_argument("--offline", action="store_true", help="serve: don't contact the Hugging Face Hub")
    a = ap.parse_args(argv)
    work = WorkDir(a.work_dir)
    if a.step in ("all", "install"):
        install(work, kev_ref=a.kev_ref, force=a.force)
    if a.step in ("all", "package"):
        fetch_package(work)
    if a.step in ("all", "prefetch"):
        prefetch(work, a.model)
    if a.step == "gpu":
        check_gpu(gpu_report(work), a.model)
    if a.step == "serve":
        proc = start_server(work, a.model, a.port, offline=a.offline)
        try:
            info = wait_ready(f"http://127.0.0.1:{a.port}", proc)
            print(json.dumps(info, indent=2))
            print(f"Kev is serving on http://127.0.0.1:{a.port} (Ctrl-C to stop)")
            proc.wait()
        except KeyboardInterrupt:
            pass
        finally:
            stop_server(proc)


if __name__ == "__main__":
    main()
