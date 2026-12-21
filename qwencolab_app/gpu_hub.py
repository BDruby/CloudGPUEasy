"""Unified persistent GPU Hub daemon & hot-switch controller for Kaggle Dual-T4 and Google Colab.

Architecture:
- Decouples GPU allocation/queuing from application execution!
- Allocates ONE GPU session (Kaggle free dual T4 x2 or Colab L4/G4/A100/T4) running a tiny
  persistent control daemon (`/__hub/status`, `/__hub/logs`, `/__hub/start`, `/__hub/stop_app`,
  `/__hub/shutdown`) on remote port `18090`.
- Booting the Hub takes ~15-20s after GPU assignment (only fetches cloudflared on Kaggle).
- Inside the live Hub, users hot-switch between:
    1) LLM API (Qwen3.6 MoE / Qwen3.8 Dense via llama-server -> local Codex proxy :8080)
    2) ComfyUI 4K Image (MiniMax-H3-Image GGUF -> browser)
    3) ComfyUI Uncensored Video + Audio (Sulphur 3 GGUF + 8-step Turbo -> browser)
    4) VoxCPM2 TTS & Voice Cloning (https://github.com/BDruby/VoxCPM -> browser)
  with ZERO GPU requeuing, instant VRAM cleanup, cached environment/weight reuse, and
  automatic LRU large-weight eviction if `/tmp` disk space runs low.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import secrets
import shlex
import socket
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from qwencolab_app._util import ensure_private_dir, write_private_json as _write_private_json
from qwencolab_app.local_proxy import LocalCodexProxy
from qwencolab_app.models import DEFAULT_API_KEY, DEFAULT_LOCAL_PORT, DEFAULT_MODEL_ALIAS, DEFAULT_REMOTE_PORT

# Provider-specific constants inlined (values mirrored from comfyui_backend /
# voxcpm_backend) so this module stays importable in a Modal-only cloud
# container without keyring / colab-cli / kaggle installed. Provider SDKs are
# imported lazily inside the boot functions that need them.
COMFY_DEFAULT_LOCAL_PORT = 8188
COMFY_REMOTE_PORT = 18188
VOXCPM_DEFAULT_LOCAL_PORT = 8808
VOXCPM_REMOTE_PORT = 18808
VOXCPM_REPO_URL = "https://github.com/BDruby/VoxCPM.git"
CLOUDFLARED_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"


def get_kaggle_account_dir(username: str) -> Path:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", username.strip().lower())
    d = Path.home() / ".config" / "qwencolab" / "kaggle_accounts" / slug
    ensure_private_dir(d)
    return d


HUB_COLAB_SESSION = "qwencolab-hub"
HUB_KAGGLE_SLUG = "qwencolab-gpu-hub"
HUB_KAGGLE_TITLE = "QwenColab GPU Hub"
HUB_REMOTE_CTRL_PORT = 18090
HUB_REMOTE_LLM_PORT = DEFAULT_REMOTE_PORT      # 18080
HUB_REMOTE_COMFY_PORT = COMFY_REMOTE_PORT      # 18188
HUB_REMOTE_VOXCPM_PORT = VOXCPM_REMOTE_PORT    # 18808


@dataclass
class KaggleHubSession:
    username: str
    kernel_ref: str
    ctrl_url: str
    control_token: str
    started_at: float


def get_kaggle_hub_session_path(username: str) -> Path:
    return get_kaggle_account_dir(username) / "active_hub_session.json"


def get_kaggle_pending_queue_path(username: str) -> Path:
    return get_kaggle_account_dir(username) / "pending_hub_queue.json"


def save_pending_kaggle_queue(username: str, kernel_ref: str, control_token: str, pushed_at: float) -> None:
    _write_private_json(
        get_kaggle_pending_queue_path(username),
        {
            "username": username,
            "kernel_ref": kernel_ref,
            "control_token": control_token,
            "pushed_at": pushed_at,
        },
    )


def load_pending_kaggle_queue(username: str) -> Optional[dict]:
    p = get_kaggle_pending_queue_path(username)
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


def clear_pending_kaggle_queue(username: str) -> None:
    p = get_kaggle_pending_queue_path(username)
    if p.exists():
        try:
            p.unlink()
        except OSError:
            pass


def save_active_kaggle_hub_session(sess: KaggleHubSession) -> None:
    _write_private_json(get_kaggle_hub_session_path(sess.username), asdict(sess))


def load_active_kaggle_hub_session(username: str) -> Optional[KaggleHubSession]:
    p = get_kaggle_hub_session_path(username)
    if not p.is_file():
        return None
    try:
        return KaggleHubSession(**json.loads(p.read_text(encoding="utf-8")))
    except Exception:
        return None


def clear_active_kaggle_hub_session(username: str) -> None:
    p = get_kaggle_hub_session_path(username)
    if p.exists():
        try:
            p.unlink()
        except OSError:
            pass


def _pick_ephemeral_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def render_hub_remote_script(
    *,
    mode: str,
    control_token: str,
    hf_token: str = "",
    max_hours: float = 11.5,
    unclaimed_timeout_sec: int = 0,
    cache_dir: str = "",
    public_urls: Optional[Dict[str, str]] = None,
) -> str:
    """Generate the self-contained remote GPU Hub daemon for Modal, Kaggle, or Colab."""
    cfg_json = json.dumps(
        {
            "mode": mode,
            "control_token": control_token,
            "hf_token": hf_token,
            "cloudflared_url": CLOUDFLARED_URL,
            "ctrl_port": HUB_REMOTE_CTRL_PORT,
            "llm_port": HUB_REMOTE_LLM_PORT,
            "comfy_port": HUB_REMOTE_COMFY_PORT,
            "voxcpm_port": HUB_REMOTE_VOXCPM_PORT,
            "voxcpm_repo": VOXCPM_REPO_URL,
            "max_hours": max_hours,
            "unclaimed_timeout_sec": int(unclaimed_timeout_sec),
            "cache_dir": cache_dir,
            "public_urls": public_urls or {},
        },
        ensure_ascii=False,
    )

    return f'''# Auto-generated by QwenColab — Persistent GPU Hub Daemon (Zero-Requeue Hot Switcher)
import concurrent.futures
import glob
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CFG = json.loads({cfg_json!r})

BASE_DIR = Path("/tmp/qwencolab_hub")
CACHE_ROOT = Path(CFG["cache_dir"]) if CFG.get("cache_dir") else None
BIND_HOST = "0.0.0.0" if CFG.get("mode") == "modal" else "127.0.0.1"
HUB_LOG = BASE_DIR / "hub.log"
APP_LOG = BASE_DIR / "app.log"
PID_FILE = BASE_DIR / "hub.pid"
META_FILE = BASE_DIR / "hub_meta.json"
CF_BIN = BASE_DIR / "cloudflared"

LLM_MODELS_DIR = (CACHE_ROOT / "models" / "llm") if CACHE_ROOT else (BASE_DIR / "models" / "llm")
COMFY_DIR = BASE_DIR / "ComfyUI"
COMFY_MODELS_DIR = (CACHE_ROOT / "models" / "comfyui") if CACHE_ROOT else (COMFY_DIR / "models")
HF_CACHE_DIR = (CACHE_ROOT / "hf_cache") if CACHE_ROOT else (Path.home() / ".cache" / "huggingface")
VOXCPM_DIR = BASE_DIR / "VoxCPM"

BASE_DIR.mkdir(parents=True, exist_ok=True)
LLM_MODELS_DIR.mkdir(parents=True, exist_ok=True)
if CACHE_ROOT:
    COMFY_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (HF_CACHE_DIR / "hub").mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
    os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE_DIR / "hub"))


def _public_url_for_port(port: int) -> str:
    if CFG.get("mode") == "modal":
        return str((CFG.get("public_urls") or {{}}).get(str(port)) or f"http://127.0.0.1:{{port}}")
    return f"http://127.0.0.1:{{port}}"

SHUTDOWN_EVT = threading.Event()
CLAIMED_EVT = threading.Event()
STATE_LOCK = threading.Lock()
OP_LOCK = threading.Lock()

START_TS = time.time()
STATE = {{
    "active_app": "idle",
    "active_label": "",
    "active_kind": "",
    "state": "idle",        # idle | starting | ready | error
    "state_message": "GPU Hub ready — waiting for app selection",
    "app_port": 0,
    "app_url": "",
    "model_alias": "",
    "api_key": "",
    "ctx_size": 0,
    "op_id": 0,
}}

PROCS = {{
    "app": None,
    "app_cf": None,
    "app_log_f": None,
}}

LOG_RING = []
LOG_LOCK = threading.Lock()


def log(msg: str) -> None:
    line = f"[{{time.strftime('%H:%M:%S')}}] {{msg}}"
    print(line, flush=True)
    with LOG_LOCK:
        LOG_RING.append(line)
        if len(LOG_RING) > 400:
            del LOG_RING[:-400]
    try:
        with open(HUB_LOG, "a", encoding="utf-8") as f:
            f.write(line + "\\n")
    except Exception:
        pass


def set_state(**kwargs) -> None:
    with STATE_LOCK:
        STATE.update(kwargs)


def run_cmd(cmd, cwd=None, env=None):
    return subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)


def find_nvidia_smi():
    for c in (shutil.which("nvidia-smi"), "/usr/bin/nvidia-smi", "/usr/local/nvidia/bin/nvidia-smi"):
        if c and os.path.isfile(c):
            return c
    return None


def query_gpus():
    nvsmi = find_nvidia_smi()
    if not nvsmi:
        return []
    res = run_cmd([nvsmi, "--query-gpu=index,name,memory.used,memory.total", "--format=csv,noheader,nounits"])
    out = []
    for ln in res.stdout.strip().splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) >= 4:
            out.append({{
                "index": parts[0],
                "name": parts[1],
                "used_mb": int(float(parts[2])),
                "total_mb": int(float(parts[3])),
            }})
    return out


def disk_info():
    du = shutil.disk_usage(str(BASE_DIR))
    return round(du.free / (1024**3), 2), round(du.total / (1024**3), 2)


def list_cached_weights():
    """Return cached large weight files (>200MB) across LLM, ComfyUI, and HF cache."""
    roots = [
        ("llm", LLM_MODELS_DIR),
        ("comfyui", COMFY_MODELS_DIR),
        ("hf_cache", HF_CACHE_DIR / "hub"),
    ]
    found = []
    for tag, root in roots:
        if not root.exists():
            continue
        for p in root.rglob("*"):
            if p.is_file() and not p.is_symlink():
                try:
                    st = p.stat()
                except OSError:
                    continue
                if st.st_size >= 200 * 1024 * 1024:
                    found.append({{
                        "app": tag,
                        "path": str(p),
                        "name": p.name,
                        "size_gb": round(st.st_size / (1024**3), 2),
                        "mtime": st.st_mtime,
                    }})
    found.sort(key=lambda x: x["mtime"])
    return found


def ensure_disk_space(needed_gb: float, protect_paths=None) -> None:
    """Evict oldest large weight files from OTHER models if disk free is low or Kaggle cache cap is reached."""
    protect = {{str(Path(p)) for p in (protect_paths or [])}}
    free_gb, _ = disk_info()
    target_gb = needed_gb + 3.0
    # Kaggle /tmp reports host disk (~2.5TB) even though container quota is ~57-73GB;
    # keep our own cached weights + new download under 48 GB on Kaggle so we never hit container quota.
    cached_list = list_cached_weights()
    cached_gb = sum(x["size_gb"] for x in cached_list)
    kaggle_cap_exceeded = (CFG.get("mode") == "kaggle") and (cached_gb + needed_gb > 48.0)
    if free_gb >= target_gb and not kaggle_cap_exceeded:
        return
    log(f"Disk space check (free={{free_gb:.1f}} GB, cached={{cached_gb:.1f}} GB, need ~{{needed_gb:.1f}} GB); cleaning oldest unused weights...")
    for item in cached_list:
        p = Path(item["path"])
        if str(p) in protect or p.name in protect:
            continue
        try:
            p.unlink()
            cached_gb = max(0.0, cached_gb - item["size_gb"])
            log(f"Evicted cached weight: {{item['name']}} ({{item['size_gb']:.2f}} GB freed)")
        except OSError:
            continue
        free_gb, _ = disk_info()
        kaggle_cap_exceeded = (CFG.get("mode") == "kaggle") and (cached_gb + needed_gb > 48.0)
        if free_gb >= target_gb and not kaggle_cap_exceeded:
            break
    free_gb, _ = disk_info()
    log(f"Disk space after cleanup: {{free_gb:.1f}} GB free, cached={{cached_gb:.1f}} GB")


def http_headers(hf_token: str = ""):
    h = {{"User-Agent": "QwenColab/1.0"}}
    tok = hf_token or CFG.get("hf_token") or ""
    if tok:
        h["Authorization"] = f"Bearer {{tok}}"
    return h


def _extract_tar(archive: Path, dest_dir: Path) -> None:
    with tarfile.open(archive, "r:gz") as tf:
        try:
            tf.extractall(dest_dir, filter="data")
        except TypeError:
            tf.extractall(dest_dir)


def download_parallel_file(url: str, dest: Path, label: str, workers: int = 12, headers=None, report_progress: bool = True):
    dest.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    hdrs = headers or {{"User-Agent": "QwenColab/1.0"}}
    req_meta = urllib.request.Request(url, headers={{**hdrs, "Range": "bytes=0-0"}})
    with urllib.request.urlopen(req_meta, timeout=30) as resp:
        final_url = resp.geturl()
        cr = resp.headers.get("Content-Range", "")
        if "/" in cr:
            total = int(cr.rsplit("/", 1)[1])
            supports_range = True
        else:
            total = int(resp.headers.get("Content-Length") or 0)
            supports_range = resp.headers.get("Accept-Ranges", "").lower() == "bytes"

    if dest.exists() and total > 0 and dest.stat().st_size == total:
        # Touch mtime so LRU recognizes it as recently used!
        try:
            os.utime(dest, None)
        except OSError:
            pass
        log(f"Cache HIT: reusing {{label}} ({{total/1e9:.2f}} GB)")
        return dest

    part = dest.with_suffix(dest.suffix + ".part")
    if not supports_range or total <= 16 * 1024 * 1024 or workers <= 1:
        req = urllib.request.Request(url, headers=hdrs)
        with urllib.request.urlopen(req, timeout=180) as r, open(part, "wb") as f:
            done = 0
            while True:
                buf = r.read(2 * 1024 * 1024)
                if not buf:
                    break
                f.write(buf)
                done += len(buf)
        os.replace(part, dest)
        dt = max(time.time() - t0, 0.01)
        log(f"{{label}} downloaded ({{done/1e6:.1f}} MB, {{done/1e6/dt:.1f}} MB/s, {{dt:.1f}}s)")
        return dest

    fd = os.open(str(part), os.O_RDWR | os.O_CREAT | os.O_TRUNC, 0o644)
    os.ftruncate(fd, total)
    chunk_span = 32 * 1024 * 1024 if total > 500 * 1024 * 1024 else max(8 * 1024 * 1024, (total + workers - 1) // workers)
    tasks = []
    off = 0
    while off < total:
        end = min(off + chunk_span - 1, total - 1)
        tasks.append((off, end))
        off = end + 1

    progress = {{"bytes": 0}}
    lock = threading.Lock()
    stop_rep = threading.Event()
    url_box = {{"url": final_url}}

    def reporter():
        while not stop_rep.wait(3.5):
            with lock:
                done = progress["bytes"]
            dt = max(time.time() - t0, 0.01)
            speed = done / 1e6 / dt
            pct = (done / total) * 100.0
            eta = (total - done) / max(done / dt, 1.0)
            msg = f"{{label}}: {{pct:5.1f}}% | {{done/1e9:5.2f}}/{{total/1e9:.2f}} GB | {{speed:6.1f}} MB/s | ETA {{eta:4.0f}}s"
            log(msg)
            set_state(state_message=msg)

    def fetch_range(start: int, end: int):
        for attempt in range(5):
            pos = start
            try:
                req = urllib.request.Request(
                    url_box["url"],
                    headers={{**hdrs, "Range": f"bytes={{pos}}-{{end}}"}},
                )
                with urllib.request.urlopen(req, timeout=45) as r:
                    while pos <= end:
                        buf = r.read(1024 * 1024)
                        if not buf:
                            break
                        os.pwrite(fd, buf, pos)
                        n = len(buf)
                        pos += n
                        with lock:
                            progress["bytes"] += n
                if pos > end:
                    return
            except Exception as e:
                if attempt == 4:
                    raise RuntimeError(f"{{label}} chunk {{start}}-{{end}} failed: {{e}}")
                try:
                    rm = urllib.request.Request(url, headers={{**hdrs, "Range": "bytes=0-0"}})
                    with urllib.request.urlopen(rm, timeout=20) as rr:
                        url_box["url"] = rr.geturl()
                except Exception:
                    pass
                time.sleep(1.0 * (attempt + 1))

    if report_progress and total > 100 * 1024 * 1024:
        threading.Thread(target=reporter, daemon=True).start()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [pool.submit(fetch_range, s, e) for s, e in tasks]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
    finally:
        stop_rep.set()
        os.close(fd)

    os.replace(part, dest)
    dt = max(time.time() - t0, 0.01)
    log(f"{{label}} downloaded ({{total/1e9:.2f}} GB, avg {{total/1e6/dt:.0f}} MB/s, {{dt:.1f}}s)")
    return dest


def start_cloudflared(target_port: int, label: str):
    # Sanity-check ELF magic in case a range chunk download returned an error page
    try:
        magic = CF_BIN.read_bytes()[:4]
    except Exception:
        magic = b""
    if magic != b"\\x7fELF":
        log(f"cloudflared binary invalid ({{magic!r}}), re-downloading single-stream...")
        CF_BIN.unlink(missing_ok=True)
        download_parallel_file(CFG["cloudflared_url"], CF_BIN, "cloudflared", workers=1, report_progress=False)
        os.chmod(CF_BIN, 0o755)

    url_re = re.compile(r"https://[a-zA-Z0-9-]+\\.trycloudflare\\.com")
    # Try HTTP/2 over TCP 443 first (much more reliable on Kaggle/GCP NAT than UDP QUIC),
    # then auto protocol, then HTTP/2 retry with backoff.
    attempts = [
        ["--protocol", "http2"],
        [],
        ["--protocol", "http2"],
    ]
    last_tail = []
    for idx, extra_flags in enumerate(attempts, 1):
        cmd = [str(CF_BIN), "tunnel", "--url", f"http://127.0.0.1:{{target_port}}", "--no-autoupdate"] + extra_flags
        p = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        found = None
        reg = False
        recent = []
        assert p.stdout is not None
        ts = time.time()
        while time.time() - ts < 45:
            ln = p.stdout.readline()
            if not ln:
                if p.poll() is not None:
                    break
                time.sleep(0.2)
                continue
            s_ln = ln.strip()
            if s_ln:
                recent.append(s_ln)
                if len(recent) > 20:
                    del recent[:-20]
            if not found:
                m = url_re.search(ln)
                if m:
                    found = m.group(0)
            if "Registered tunnel connection" in ln:
                reg = True
                if found:
                    break
        if found and p.poll() is None:
            # Keep draining stdout in background so cloudflared never blocks on a full pipe over 12h
            def _drain(stream):
                try:
                    for _ in stream:
                        pass
                except Exception:
                    pass
            threading.Thread(target=_drain, args=(p.stdout,), daemon=True).start()
            time.sleep(2.0 if reg else 4.0)
            return p, found

        last_tail = recent[-8:]
        rc = p.poll()
        log(f"cloudflared attempt {{idx}}/{{len(attempts)}} for {{label}} failed (rc={{rc}}): " + " | ".join(last_tail[-3:]))
        try:
            p.terminate()
            p.wait(timeout=3)
        except Exception:
            try:
                p.kill()
            except Exception:
                pass
        if idx < len(attempts):
            time.sleep(4.0 * idx)

    detail = " | ".join(last_tail[-5:]) or "no output"
    msg = f"Failed to start cloudflared for {{label}}: {{detail}}"
    print("QWENCOLAB_ERROR=" + msg, flush=True)
    raise RuntimeError(msg)


def stop_active_app() -> None:
    """Terminate current app & app tunnel immediately so GPU VRAM returns to 0."""
    my_pgid = os.getpgrp()
    for key in ("app_cf", "app"):
        proc = PROCS.get(key)
        PROCS[key] = None
        if proc is not None and proc.poll() is None:
            try:
                pgid = os.getpgid(proc.pid)
            except Exception:
                pgid = my_pgid
            try:
                if pgid != my_pgid:
                    os.killpg(pgid, signal.SIGTERM)
                else:
                    proc.terminate()
            except Exception:
                try:
                    proc.terminate()
                except Exception:
                    pass
            try:
                proc.wait(timeout=6)
            except Exception:
                try:
                    if pgid != my_pgid:
                        os.killpg(pgid, signal.SIGKILL)
                    else:
                        proc.kill()
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
    lf = PROCS.get("app_log_f")
    PROCS["app_log_f"] = None
    if lf:
        try:
            lf.close()
        except Exception:
            pass
    # Safety sweep for orphaned GPU child processes
    for pat in ("llama-server", "ComfyUI/main.py", "qwencolab_hub/VoxCPM/app.py"):
        run_cmd(["pkill", "-f", pat])
    time.sleep(1.0)
    set_state(
        active_app="idle",
        active_label="",
        active_kind="",
        state="idle",
        state_message="App stopped — GPU VRAM freed (Hub still alive)",
        app_port=0,
        app_url="",
        model_alias="",
        api_key="",
        ctx_size=0,
    )
    log("Active app stopped; GPU VRAM freed.")


def build_ld_library_path(server_dir: Path) -> str:
    paths = [str(server_dir)]
    candidates = [
        "/usr/local/cuda/lib64",
        "/usr/local/nvidia/lib64",
        "/usr/lib/x86_64-linux-gnu",
    ]
    candidates.extend(sorted(glob.glob("/usr/local/cuda-12*/lib64"), reverse=True))
    candidates.extend(sorted(glob.glob("/usr/local/lib/python*/dist-packages/nvidia/*/lib")))
    for c in candidates:
        if os.path.isdir(c) and c not in paths:
            paths.append(c)
    existing = os.environ.get("LD_LIBRARY_PATH", "")
    if existing:
        paths.append(existing)
    return ":".join(paths)


def _launch_llm(app_cfg: dict) -> None:
    port = int(CFG["llm_port"])
    tag = app_cfg["llama_tag"]
    bin_dir = (CACHE_ROOT or BASE_DIR) / f"llama-{{tag}}"
    model_dest = LLM_MODELS_DIR / app_cfg["model_filename"]
    extra_downloads = app_cfg.get("extra_downloads") or []
    extra_dests = [LLM_MODELS_DIR / ef_name for _, ef_name in extra_downloads]
    draft_url = app_cfg.get("draft_url") or ""
    draft_filename = app_cfg.get("draft_filename") or ""
    draft_dest = (LLM_MODELS_DIR / draft_filename) if (draft_url and draft_filename) else None
    lora_url = app_cfg.get("lora_url") or ""
    lora_filename = app_cfg.get("lora_filename") or ""
    lora_dest = (LLM_MODELS_DIR / lora_filename) if (lora_url and lora_filename) else None
    protect_all = [model_dest] + extra_dests
    if draft_dest:
        protect_all.append(draft_dest)
    if lora_dest:
        protect_all.append(lora_dest)
    needed_gb = float(app_cfg.get("size_gb", 21.0))
    if not all(p.exists() for p in protect_all):
        ensure_disk_space(needed_gb, protect_paths=protect_all)

    def _prep_llama():
        server_bin = next((p for p in bin_dir.rglob("llama-server") if p.is_file()), None) if bin_dir.exists() else None
        if not server_bin:
            bin_dir.mkdir(parents=True, exist_ok=True)
            archive = BASE_DIR / f"llama-{{tag}}.tar.gz"
            log(f"Downloading prebuilt llama.cpp CUDA ({{tag}})...")
            download_parallel_file(app_cfg["llama_bin_url"], archive, "llama-server CUDA", workers=8, report_progress=False)
            _extract_tar(archive, bin_dir)
            archive.unlink(missing_ok=True)
            server_bin = next((p for p in bin_dir.rglob("llama-server") if p.is_file()), None)
            if not server_bin:
                raise RuntimeError("llama-server binary not found after extraction")
            os.chmod(server_bin, 0o755)
        else:
            log(f"Cache HIT: reusing llama-server ({{tag}})")
        server_dir = server_bin.parent
        env = os.environ.copy()
        env["LD_LIBRARY_PATH"] = build_ld_library_path(server_dir)
        probe = run_cmd([str(server_bin), "--list-devices"], env=env)
        if probe.returncode != 0 or "CUDA" not in (probe.stdout + probe.stderr):
            log("Fetching CUDA runtime (cudart)...")
            cudart_archive = BASE_DIR / f"cudart-{{tag}}.tar.gz"
            download_parallel_file(app_cfg["llama_cudart_url"], cudart_archive, "CUDA cudart", workers=8, report_progress=False)
            _extract_tar(cudart_archive, server_dir)
            cudart_archive.unlink(missing_ok=True)
            for so_file in server_dir.rglob("*.so*"):
                if so_file.parent != server_dir and so_file.is_file():
                    target = server_dir / so_file.name
                    if not target.exists():
                        shutil.copy2(so_file, target)
        return server_bin, env

    def _download_all_shards():
        hdrs = http_headers(app_cfg.get("hf_token", ""))
        main_p = download_parallel_file(
            app_cfg["model_url"],
            model_dest,
            app_cfg["model_filename"],
            16,
            hdrs,
            True,
        )
        for ef_url, ef_name in extra_downloads:
            download_parallel_file(
                ef_url,
                LLM_MODELS_DIR / ef_name,
                ef_name,
                16,
                hdrs,
                True,
            )
        if draft_dest:
            download_parallel_file(draft_url, draft_dest, f"Draft ({{draft_filename}})", 12, hdrs, True)
        if lora_dest:
            download_parallel_file(lora_url, lora_dest, f"LoRA ({{lora_filename}})", 4, hdrs, False)
        return main_p

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f_bin = pool.submit(_prep_llama)
        f_mod = pool.submit(_download_all_shards)
        server_bin, env = f_bin.result()
        model_path = f_mod.result()

    gpus = query_gpus()
    total_vram_mb = sum(g.get("total_mb", 0) for g in gpus)
    is_qwen4 = bool(app_cfg.get("is_qwen4")) or ("qwen4" in app_cfg["model_filename"].lower()) or ("qwen4" in app_cfg["model_url"].lower())
    is_muse = bool(app_cfg.get("is_muse_glimmer")) or ("muse-glimmer" in app_cfg["model_filename"].lower()) or ("muse-glimmer" in app_cfg["model_url"].lower())
    help_text = run_cmd([str(server_bin), "--help"], env=env).stdout
    cmd = [
        str(server_bin),
        "-m", str(model_path),
        "--alias", app_cfg["model_alias"],
        "--host", BIND_HOST,
        "--port", str(port),
        "-ngl", "99",
        "-c", str(app_cfg["ctx_size"]),
        "-np", "1",
        "-b", "2048",
        "-ub", "512",
        "--jinja",
        "--temp", "1.0" if is_muse else ("0.7" if is_qwen4 else "0.6"),
        "--top-p", "0.95",
        "--top-k", "64" if is_muse else "20",
        "--min-p", "0.0",
    ]
    if app_cfg.get("api_key"):
        cmd += ["--api-key", app_cfg["api_key"]]
    if "--flash-attn" in help_text or "-fa" in help_text:
        cmd += ["-fa", "on"]
    if "--split-mode" in help_text and len(gpus) >= 2:
        cmd += ["--split-mode", "layer"]
    # Keep default mmap for Qwen4 (20.5B PLE n-gram table) and Muse-Glimmer (saves host RAM on 24G boxes).
    if is_qwen4:
        if total_vram_mb < 60000 and ("-ot" in help_text or "--override-tensor" in help_text):
            cmd += ["-ot", "per_layer_token_embd=CPU"]
    elif (not is_muse) and "--no-mmap" in help_text:
        cmd += ["--no-mmap"]
    if "--cache-type-k" in help_text and app_cfg.get("kv_cache_type"):
        cmd += ["--cache-type-k", app_cfg["kv_cache_type"], "--cache-type-v", app_cfg["kv_cache_type"]]
    if "--fit" in help_text:
        cmd += ["--fit", "on"]
    if "--reasoning-budget" in help_text:
        cmd += ["--reasoning-budget", "1536"]
        if "--reasoning-budget-message" in help_text:
            cmd += ["--reasoning-budget-message", "Thinking budget reached. Provide the concise answer or tool call now."]
    if lora_dest and lora_dest.exists() and "--lora" in help_text:
        cmd += ["--lora", str(lora_dest)]
    use_dflash = bool(draft_dest and draft_dest.exists() and ("--spec-type" in help_text) and ("-md" in help_text or "--model-draft" in help_text))
    use_mtp = bool(app_cfg.get("has_mtp")) or ("mtp" in app_cfg["model_filename"].lower()) or ("mtp" in app_cfg["model_url"].lower())
    if use_dflash:
        cmd += ["-md", str(draft_dest)]
        if "-ngld" in help_text or "--n-gpu-layers-draft" in help_text:
            cmd += ["-ngld", "99"]
        cmd += ["--spec-type", "draft-dflash"]
        draft_n = str(int(app_cfg.get("draft_n_max") or 8))
        if "--spec-draft-n-max" in help_text:
            cmd += ["--spec-draft-n-max", draft_n]
        elif "--draft-max" in help_text:
            cmd += ["--draft-max", draft_n]
    elif use_mtp and "--spec-type" in help_text:
        cmd += ["--spec-type", "draft-mtp"]
        if "--spec-draft-n-max" in help_text:
            cmd += ["--spec-draft-n-max", "3"]
        elif "--draft-max" in help_text:
            cmd += ["--draft-max", "3"]

    log("Loading LLM weights into GPU VRAM...")
    set_state(state_message="Loading LLM weights into GPU VRAM...")
    lf = open(APP_LOG, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    PROCS["app"] = proc
    PROCS["app_log_f"] = lf

    t0 = time.time()
    last_beat = t0
    while time.time() - t0 < 300:
        if proc.poll() is not None:
            tail = APP_LOG.read_text(errors="replace")[-2000:]
            raise RuntimeError(f"llama-server exited (code={{proc.returncode}}):\\n{{tail}}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{{port}}/health", timeout=3) as r:
                if r.status == 200:
                    log(f"llama-server VRAM loaded in {{time.time()-t0:.1f}}s!")
                    break
        except Exception:
            pass
        if time.time() - last_beat >= 15:
            last_beat = time.time()
            msg = f"Loading model into GPU VRAM... ({{time.time()-t0:.0f}}s)"
            log(msg)
            set_state(state_message=msg)
        time.sleep(1.5)
    else:
        raise RuntimeError("Timed out waiting for llama-server /health")

    app_url = _public_url_for_port(port)
    if CFG["mode"] == "kaggle":
        log("Opening Cloudflare tunnel for LLM API...")
        cf_p, app_url = start_cloudflared(port, "LLM")
        PROCS["app_cf"] = cf_p

    set_state(
        active_app="llm",
        active_label=app_cfg.get("model_name", app_cfg["model_filename"]),
        active_kind="llm",
        state="ready",
        state_message="LLM API ready",
        app_port=port,
        app_url=app_url,
        model_alias=app_cfg["model_alias"],
        api_key=app_cfg.get("api_key", ""),
        ctx_size=int(app_cfg["ctx_size"]),
    )


def _launch_comfyui(app_cfg: dict) -> None:
    port = int(CFG["comfy_port"])
    models_root = COMFY_MODELS_DIR
    models_root.mkdir(parents=True, exist_ok=True)
    protect = [
        models_root / "diffusion_models" / app_cfg["dit_file"],
        models_root / "text_encoders" / app_cfg["te_file"],
        models_root / "vae" / app_cfg["vae_file"],
    ]
    if app_cfg.get("audio_vae_file"):
        protect.append(models_root / "vae" / app_cfg["audio_vae_file"])
    if app_cfg.get("lora_file"):
        protect.append(models_root / "loras" / app_cfg["lora_file"])

    missing_gb = 0.0
    for sz_key, path in [
        ("dit_size_gb", protect[0]),
        ("te_size_gb", protect[1]),
        ("vae_size_gb", protect[2]),
    ]:
        if not path.exists():
            missing_gb += float(app_cfg.get(sz_key, 0.0))
    if app_cfg.get("audio_vae_file") and not (models_root / "vae" / app_cfg["audio_vae_file"]).exists():
        missing_gb += float(app_cfg.get("audio_vae_size_gb", 0.6))
    if app_cfg.get("lora_file") and not (models_root / "loras" / app_cfg["lora_file"]).exists():
        missing_gb += float(app_cfg.get("lora_size_gb", 1.9))
    if missing_gb > 0:
        ensure_disk_space(missing_gb, protect_paths=protect)

    def _setup_comfy_env():
        marker = COMFY_DIR / ".qwencolab_env_ok"
        if marker.exists() and (COMFY_DIR / "main.py").exists():
            log("Cache HIT: reusing ComfyUI + custom nodes environment!")
            return
        t0 = time.time()
        if not (COMFY_DIR / "main.py").exists():
            log("Cloning ComfyUI (shallow clone)...")
            # Clone into a separate temp dir then merge into COMFY_DIR so parallel model downloads
            # creating COMFY_DIR/models/* never collide with `git clone`!
            tmp_clone = BASE_DIR / "ComfyUI_git_tmp"
            shutil.rmtree(tmp_clone, ignore_errors=True)
            res = run_cmd(["git", "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI.git", str(tmp_clone)])
            if res.returncode != 0:
                raise RuntimeError(f"git clone ComfyUI failed: {{res.stderr}}")
            COMFY_DIR.mkdir(parents=True, exist_ok=True)
            for item in tmp_clone.iterdir():
                dest = COMFY_DIR / item.name
                if item.name == "models" and dest.exists():
                    # Preserve already-downloading/cached model files while copying default subdirs/READMEs
                    for sub in item.rglob("*"):
                        rel = sub.relative_to(item)
                        target = dest / rel
                        if sub.is_dir():
                            target.mkdir(parents=True, exist_ok=True)
                        elif not target.exists():
                            target.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(sub, target)
                else:
                    if dest.exists():
                        shutil.rmtree(dest, ignore_errors=True) if dest.is_dir() else dest.unlink(missing_ok=True)
                    shutil.move(str(item), str(dest))
            shutil.rmtree(tmp_clone, ignore_errors=True)
        nodes_dir = COMFY_DIR / "custom_nodes"
        nodes_dir.mkdir(parents=True, exist_ok=True)
        for name, repo in [
            ("ComfyUI-GGUF", "https://github.com/city96/ComfyUI-GGUF.git"),
            ("ComfyUI-MultiGPU", "https://github.com/pollockjj/ComfyUI-MultiGPU.git"),
        ]:
            dest = nodes_dir / name
            if not dest.exists():
                log(f"Installing custom node {{name}}...")
                run_cmd(["git", "clone", "--depth", "1", repo, str(dest)])
        log("Installing ComfyUI + GGUF dependencies...")
        pkgs = [
            "gguf", "comfyui-frontend-package", "comfyui-workflow-templates",
            "comfyui-embedded-docs", "torchsde", "einops", "kornia", "spandrel",
            "av", "alembic", "SQLAlchemy", "pydantic-settings", "aiohttp", "yarl",
            "safetensors", "sentencepiece", "protobuf",
        ]
        req_file = COMFY_DIR / "requirements.txt"
        if req_file.exists():
            seen = {{p.lower() for p in pkgs}}
            for ln in req_file.read_text().splitlines():
                s = ln.strip()
                if not s or s.startswith("#"):
                    continue
                low = s.lower()
                if low.startswith(("torch", "torchvision", "torchaudio")):
                    continue
                base_name = re.split(r"[<>=!~\\s\\[]", low, maxsplit=1)[0]
                if base_name not in seen:
                    pkgs.append(s)
                    seen.add(base_name)
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-input"] + pkgs)
        marker.write_text("ok", encoding="utf-8")
        log(f"ComfyUI environment ready ({{time.time()-t0:.1f}}s)")

    def _download_comfy_models():
        hdrs = http_headers(app_cfg.get("hf_token", ""))
        if app_cfg.get("audio_vae_url") and app_cfg.get("audio_vae_file"):
            download_parallel_file(app_cfg["audio_vae_url"], models_root / "vae" / app_cfg["audio_vae_file"], f"AudioVAE ({{app_cfg['audio_vae_file']}})", workers=8, headers=hdrs, report_progress=False)
        if app_cfg.get("lora_url") and app_cfg.get("lora_file"):
            download_parallel_file(app_cfg["lora_url"], models_root / "loras" / app_cfg["lora_file"], f"TurboLoRA ({{app_cfg['lora_file']}})", workers=12, headers=hdrs, report_progress=True)
        download_parallel_file(app_cfg["vae_url"], models_root / "vae" / app_cfg["vae_file"], f"VAE ({{app_cfg['vae_file']}})", workers=12, headers=hdrs, report_progress=(app_cfg.get("kind") == "video"))
        download_parallel_file(app_cfg["dit_url"], models_root / "diffusion_models" / app_cfg["dit_file"], f"DiT ({{app_cfg['dit_file']}})", workers=16, headers=hdrs, report_progress=True)
        download_parallel_file(app_cfg["te_url"], models_root / "text_encoders" / app_cfg["te_file"], f"TextEncoder ({{app_cfg['te_file']}})", workers=16, headers=hdrs, report_progress=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f_env = pool.submit(_setup_comfy_env)
        f_mod = pool.submit(_download_comfy_models)
        f_env.result()
        f_mod.result()

    # Install / patch workflows
    wf_dir = COMFY_DIR / "user" / "default" / "workflows"
    wf_dir.mkdir(parents=True, exist_ok=True)
    if app_cfg.get("kind") == "video":
        for tpl_name, out_name in [
            ("video_minimax_h3_t2v.json", "Sulphur3-T2V-Turbo8Step-Ready.json"),
            ("video_minimax_h3_i2v.json", "Sulphur3-I2V-Turbo8Step-Ready.json"),
        ]:
            try:
                url = f"https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/templates/{{tpl_name}}"
                with urllib.request.urlopen(urllib.request.Request(url, headers={{"User-Agent": "QwenColab/1.0"}}), timeout=20) as r:
                    wf = json.loads(r.read().decode("utf-8"))

                def _patch_v(nodes):
                    for n in nodes:
                        t = n.get("type", "")
                        wv = n.get("widgets_values")
                        if t == "UNETLoader" and isinstance(wv, list) and wv:
                            n["type"] = "UnetLoaderGGUF"
                            n["widgets_values"] = [app_cfg["dit_file"]]
                        elif t == "CLIPLoader" and isinstance(wv, list) and wv and "qwen3vl_32b" in str(wv[0]).lower():
                            n["type"] = "CLIPLoaderGGUF"
                            n["widgets_values"] = [app_cfg["te_file"], "minimax"]
                        elif t == "VAELoader" and isinstance(wv, list) and wv:
                            if "audio" in str(wv[0]).lower() and app_cfg.get("audio_vae_file"):
                                n["widgets_values"] = [app_cfg["audio_vae_file"]]
                            else:
                                n["widgets_values"] = [app_cfg["vae_file"]]
                        elif t == "LoraLoaderModelOnly" and isinstance(wv, list) and wv and app_cfg.get("lora_file"):
                            n["widgets_values"] = [app_cfg["lora_file"], 1]
                        elif t == "MiniMaxH3ImageToVideo" and isinstance(wv, list) and len(wv) >= 4 and CFG["mode"] == "kaggle":
                            wv[1], wv[2], wv[3] = 832, 480, 73

                _patch_v(wf.get("nodes", []))
                for sg in wf.get("definitions", {{}}).get("subgraphs", []):
                    _patch_v(sg.get("nodes", []))
                (wf_dir / out_name).write_text(json.dumps(wf, indent=2, ensure_ascii=False), encoding="utf-8")
            except Exception as exc:
                log(f"Warning patching {{tpl_name}}: {{exc}}")
    else:
        if app_cfg.get("ready_workflow"):
            (wf_dir / "MiniMax-H3-Image-T2I-Ready.json").write_text(
                json.dumps(app_cfg["ready_workflow"], indent=2, ensure_ascii=False), encoding="utf-8"
            )
        for fname in ("image_minimax_h3_image_t2i.json", "image_minimax_h3_image_edit.json"):
            try:
                url = f"https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/templates/{{fname}}"
                with urllib.request.urlopen(urllib.request.Request(url, headers={{"User-Agent": "QwenColab/1.0"}}), timeout=15) as r:
                    wf = json.loads(r.read().decode("utf-8"))

                def _patch_i(nodes):
                    for n in nodes:
                        t = n.get("type", "")
                        wv = n.get("widgets_values")
                        if t == "UNETLoader" and isinstance(wv, list) and wv:
                            n["type"] = "UnetLoaderGGUF"
                            n["widgets_values"] = [app_cfg["dit_file"]]
                        elif t == "CLIPLoader" and isinstance(wv, list) and wv and "qwen3vl_32b" in str(wv[0]).lower():
                            n["type"] = "CLIPLoaderGGUF"
                            n["widgets_values"] = [app_cfg["te_file"], "minimax"]
                        elif t == "VAELoader" and isinstance(wv, list) and wv:
                            n["widgets_values"] = [app_cfg["vae_file"]]

                _patch_i(wf.get("nodes", []))
                for sg in wf.get("definitions", {{}}).get("subgraphs", []):
                    _patch_i(sg.get("nodes", []))
                (wf_dir / fname.replace(".json", "_GGUF.json")).write_text(json.dumps(wf, indent=2, ensure_ascii=False), encoding="utf-8")
            except Exception:
                pass

    if CACHE_ROOT:
        comfy_models_link = COMFY_DIR / "models"
        if comfy_models_link.is_symlink():
            if os.readlink(comfy_models_link) != str(COMFY_MODELS_DIR):
                comfy_models_link.unlink()
                comfy_models_link.symlink_to(COMFY_MODELS_DIR)
        elif comfy_models_link.exists() and comfy_models_link.is_dir():
            for sub in comfy_models_link.rglob("*"):
                rel = sub.relative_to(comfy_models_link)
                target = COMFY_MODELS_DIR / rel
                if sub.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                elif not target.exists():
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(sub), str(target))
            shutil.rmtree(comfy_models_link, ignore_errors=True)
            comfy_models_link.symlink_to(COMFY_MODELS_DIR)
        elif not comfy_models_link.exists():
            comfy_models_link.symlink_to(COMFY_MODELS_DIR)

    gpus = query_gpus()
    cmd = [
        sys.executable, str(COMFY_DIR / "main.py"),
        "--listen", BIND_HOST,
        "--port", str(port),
        "--preview-method", "auto",
        "--dont-print-server",
    ]
    if len(gpus) == 1 and "T4" in gpus[0].get("name", ""):
        cmd.append("--lowvram")

    log("Starting ComfyUI server...")
    set_state(state_message="Starting ComfyUI server...")
    lf = open(APP_LOG, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(COMFY_DIR), stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    PROCS["app"] = proc
    PROCS["app_log_f"] = lf

    t0 = time.time()
    while time.time() - t0 < 180:
        if proc.poll() is not None:
            tail = APP_LOG.read_text(errors="replace")[-2000:]
            raise RuntimeError(f"ComfyUI exited (code={{proc.returncode}}):\\n{{tail}}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{{port}}/system_stats", timeout=3) as r:
                if r.status == 200:
                    log(f"ComfyUI ready in {{time.time()-t0:.1f}}s!")
                    break
        except Exception:
            pass
        time.sleep(1.5)
    else:
        raise RuntimeError("Timed out waiting for ComfyUI /system_stats")

    app_url = _public_url_for_port(port)
    if CFG["mode"] == "kaggle":
        log("Opening Cloudflare tunnel for ComfyUI (WebSockets enabled)...")
        cf_p, app_url = start_cloudflared(port, "ComfyUI")
        PROCS["app_cf"] = cf_p

    set_state(
        active_app="comfyui",
        active_label=app_cfg.get("preset_name", "ComfyUI"),
        active_kind=app_cfg.get("kind", "image"),
        state="ready",
        state_message="ComfyUI WebUI ready",
        app_port=port,
        app_url=app_url,
    )


def _launch_voxcpm(app_cfg: dict) -> None:
    port = int(CFG["voxcpm_port"])
    model_id = app_cfg.get("model_id", "openbmb/VoxCPM2")
    repo_url = app_cfg.get("repo_url", CFG["voxcpm_repo"])
    ensure_disk_space(float(app_cfg.get("size_gb", 5.0)) + 2.0)

    marker = VOXCPM_DIR / ".qwencolab_env_ok"
    if marker.exists() and (VOXCPM_DIR / "app.py").exists():
        log("Cache HIT: reusing BDruby/VoxCPM environment!")
    else:
        t0 = time.time()
        if not (VOXCPM_DIR / "app.py").exists():
            log(f"Cloning {{repo_url}} ...")
            res = run_cmd(["git", "clone", "--depth", "1", repo_url, str(VOXCPM_DIR)])
            if res.returncode != 0:
                raise RuntimeError(f"git clone VoxCPM failed: {{res.stderr}}")
        log("Installing VoxCPM2 dependencies (keeping system CUDA PyTorch)...")
        set_state(state_message="Installing VoxCPM2 dependencies...")
        deps = [
            "gradio>=6,<7", "transformers>=4.36.2", "einops", "inflect", "addict",
            "wetext", "modelscope>=1.22.0", "datasets>=3,<4", "huggingface-hub",
            "pydantic", "tqdm", "simplejson", "sortedcontainers", "soundfile",
            "librosa", "matplotlib", "funasr", "spaces", "argbind", "safetensors",
        ]
        r1 = run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-input"] + deps)
        if r1.returncode != 0:
            for pkg in deps:
                run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-input", pkg])
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-input", "torchcodec"])
        run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-input", "--no-deps", "-e", str(VOXCPM_DIR)])
        marker.write_text("ok", encoding="utf-8")
        log(f"VoxCPM2 environment ready ({{time.time()-t0:.1f}}s)")

    log(f"Pre-fetching {{model_id}} weights (cache reused if present)...")
    set_state(state_message=f"Downloading/checking {{model_id}} weights...")
    try:
        from huggingface_hub import snapshot_download
        snapshot_download(repo_id=model_id, token=(app_cfg.get("hf_token") or CFG.get("hf_token") or None))
    except Exception as exc:
        log(f"Pre-fetch notice: {{exc}}")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONPATH"] = str(VOXCPM_DIR / "src") + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    tok = app_cfg.get("hf_token") or CFG.get("hf_token")
    if tok:
        env["HF_TOKEN"] = tok

    if CACHE_ROOT:
        env["HF_HOME"] = str(HF_CACHE_DIR)
        env["HF_HUB_CACHE"] = str(HF_CACHE_DIR / "hub")
    cmd = [
        sys.executable, str(VOXCPM_DIR / "app.py"),
        "--model-id", model_id,
        "--host", BIND_HOST,
        "--port", str(port),
        "--device", "cuda:0",
    ]
    log("Starting VoxCPM2 Gradio WebUI...")
    set_state(state_message="Starting VoxCPM2 Gradio WebUI...")
    lf = open(APP_LOG, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, cwd=str(VOXCPM_DIR), env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
    PROCS["app"] = proc
    PROCS["app_log_f"] = lf

    t0 = time.time()
    while time.time() - t0 < 240:
        if proc.poll() is not None:
            tail = APP_LOG.read_text(errors="replace")[-2000:]
            raise RuntimeError(f"VoxCPM2 exited (code={{proc.returncode}}):\\n{{tail}}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{{port}}/", timeout=3) as r:
                if r.status == 200:
                    log(f"VoxCPM2 WebUI ready in {{time.time()-t0:.1f}}s!")
                    break
        except Exception:
            pass
        time.sleep(1.5)
    else:
        raise RuntimeError("Timed out waiting for VoxCPM2 Gradio /")

    app_url = _public_url_for_port(port)
    if CFG["mode"] == "kaggle":
        log("Opening Cloudflare tunnel for VoxCPM2 WebUI...")
        cf_p, app_url = start_cloudflared(port, "VoxCPM2")
        PROCS["app_cf"] = cf_p

    set_state(
        active_app="voxcpm",
        active_label=app_cfg.get("preset_name", model_id),
        active_kind="voxcpm",
        state="ready",
        state_message="VoxCPM2 WebUI ready",
        app_port=port,
        app_url=app_url,
    )


def _start_app_worker(app_name: str, app_cfg: dict, op_id: int) -> None:
    with OP_LOCK:
        try:
            stop_active_app()
            set_state(
                active_app=app_name,
                active_label=app_cfg.get("model_name") or app_cfg.get("preset_name") or app_name,
                active_kind=app_cfg.get("kind", app_name),
                state="starting",
                state_message=f"Switching to {{app_name}}...",
                op_id=op_id,
            )
            log(f"=== Hot-switching GPU Hub -> {{app_name}} ===")
            if app_name == "llm":
                _launch_llm(app_cfg)
            elif app_name == "comfyui":
                _launch_comfyui(app_cfg)
            elif app_name == "voxcpm":
                _launch_voxcpm(app_cfg)
            else:
                raise RuntimeError(f"Unknown app: {{app_name}}")
        except Exception as exc:
            err_msg = f"{{exc}}"
            log(f"ERROR launching {{app_name}}: {{err_msg}}")
            set_state(state="error", state_message=err_msg[:1500])


def start_control_server():
    token = CFG["control_token"]

    class HubHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, format, *args): return

        def _send_json(self, code: int, obj: dict):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)
            self.wfile.flush()

        def _auth(self) -> bool:
            if self.headers.get("X-Control-Token") != token:
                self._send_json(403, {{"error": "forbidden"}})
                return False
            return True

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/health":
                self._send_json(200, {{"status": "ok"}})
                return
            if not self._auth():
                return
            if parsed.path == "/__hub/status":
                CLAIMED_EVT.set()
                free_gb, total_gb = disk_info()
                with STATE_LOCK:
                    snap = dict(STATE)
                # Detect unexpected app crash
                p = PROCS.get("app")
                if snap["state"] == "ready" and p is not None and p.poll() is not None:
                    snap["state"] = "error"
                    snap["state_message"] = f"App process exited (code={{p.returncode}})"
                    set_state(state="error", state_message=snap["state_message"])
                snap["uptime_sec"] = int(time.time() - START_TS)
                snap["gpus"] = query_gpus()
                snap["disk_free_gb"] = free_gb
                snap["disk_total_gb"] = total_gb
                snap["cached_weights"] = [
                    {{"app": w["app"], "name": w["name"], "size_gb": w["size_gb"]}}
                    for w in list_cached_weights()
                ]
                self._send_json(200, snap)
                return
            if parsed.path == "/__hub/logs":
                qs = urllib.parse.parse_qs(parsed.query)
                src = qs.get("source", ["hub"])[0]
                n = int(qs.get("lines", ["60"])[0])
                if src == "app":
                    txt = "\\n".join(APP_LOG.read_text(errors="replace").splitlines()[-n:]) if APP_LOG.exists() else ""
                else:
                    with LOG_LOCK:
                        txt = "\\n".join(LOG_RING[-n:])
                data = txt.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)
                self.wfile.flush()
                return
            self._send_json(404, {{"error": "not_found"}})

        def do_POST(self):
            if not self._auth():
                return
            parsed = urllib.parse.urlparse(self.path)
            clen = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(clen) if clen > 0 else b"{{}}"
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception:
                body = {{}}

            if parsed.path == "/__hub/start":
                CLAIMED_EVT.set()
                app_name = body.get("app", "")
                app_cfg = body.get("config", {{}})
                with STATE_LOCK:
                    STATE["op_id"] = int(STATE.get("op_id", 0)) + 1
                    op_id = STATE["op_id"]
                threading.Thread(target=_start_app_worker, args=(app_name, app_cfg, op_id), daemon=True).start()
                self._send_json(202, {{"status": "starting", "op_id": op_id}})
                return

            if parsed.path == "/__hub/stop_app":
                threading.Thread(target=stop_active_app, daemon=True).start()
                self._send_json(200, {{"status": "stopping_app"}})
                return

            if parsed.path == "/__hub/shutdown":
                self._send_json(200, {{"status": "shutting_down"}})
                SHUTDOWN_EVT.set()
                return

            self._send_json(404, {{"error": "not_found"}})

    class ReuseServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = ReuseServer((BIND_HOST, int(CFG["ctrl_port"])), HubHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def main():
    t0 = time.time()
    nvsmi = find_nvidia_smi()
    has_nv = any(Path("/dev").glob("nvidia[0-9]*"))
    if not nvsmi and not has_nv:
        msg = "No NVIDIA GPU detected. Check Kaggle Phone Verification or Colab GPU runtime."
        print("QWENCOLAB_ERROR=" + msg, flush=True)
        raise RuntimeError(msg)

    gpus = query_gpus()
    gpu_desc = " | ".join(f"GPU{{g['index']}}: {{g['name']}} ({{g['total_mb']}} MiB)" for g in gpus)
    free_gb, total_gb = disk_info()
    log(f"GPU Hub booting! Hardware: {{gpu_desc}} | Disk: {{free_gb:.1f}}/{{total_gb:.1f}} GB free")

    # Stop any previous hub daemon on Colab reuse
    if PID_FILE.exists():
        try:
            old_pid = int(PID_FILE.read_text().strip())
            if old_pid != os.getpid():
                os.kill(old_pid, signal.SIGTERM)
                time.sleep(0.8)
        except Exception:
            pass
    PID_FILE.write_text(str(os.getpid()), encoding="utf-8")
    META_FILE.write_text(json.dumps({{"pid": os.getpid(), "control_token": CFG["control_token"], "started_at": START_TS}}), encoding="utf-8")

    srv = start_control_server()

    if CFG["mode"] in ("colab", "modal"):
        # Detached daemon loop for Colab & Modal (launcher returns immediately!)
        print("QWENCOLAB_HUB_READY", flush=True)
        max_sec = float(CFG.get("max_hours", 11.5)) * 3600.0
        while not SHUTDOWN_EVT.wait(5.0):
            if CFG["mode"] == "modal" and (time.time() - START_TS >= max_sec):
                log("Reached Modal session max_hours safety ceiling, shutting down cleanly.")
                break
        stop_active_app()
        srv.shutdown()
        return

    # Kaggle mode: fetch cloudflared & expose control plane in ~10-15s!
    log("Downloading cloudflared...")
    download_parallel_file(CFG["cloudflared_url"], CF_BIN, "cloudflared", workers=4, report_progress=False)
    os.chmod(CF_BIN, 0o755)

    log("Opening persistent Cloudflare tunnel for GPU Hub Control Plane...")
    cf_ctrl, ctrl_url = start_cloudflared(int(CFG["ctrl_port"]), "HubControl")
    print(f"QWENCOLAB_HUB_CTRL_URL={{ctrl_url}}", flush=True)
    log(f"GPU Hub ONLINE in {{time.time()-t0:.1f}}s! Ready for instant hot-switching (no requeue needed).")

    max_sec = float(CFG.get("max_hours", 11.5)) * 3600.0
    unclaimed_sec = int(CFG.get("unclaimed_timeout_sec") or 0)
    ready_ts = time.time()
    try:
        while not SHUTDOWN_EVT.wait(5.0):
            if unclaimed_sec > 0 and (not CLAIMED_EVT.is_set()) and (time.time() - ready_ts >= unclaimed_sec):
                log(f"Hub remained unclaimed for {{unclaimed_sec}}s (another account likely won the queue); auto-releasing Kaggle GPU.")
                break
            if time.time() - START_TS >= max_sec:
                log("Reached Kaggle 11.5h safety ceiling, shutting down cleanly.")
                break
    finally:
        log("Shutting down GPU Hub and releasing Kaggle GPU...")
        stop_active_app()
        try:
            cf_ctrl.terminate()
            cf_ctrl.wait(timeout=4)
        except Exception:
            try:
                cf_ctrl.kill()
            except Exception:
                pass
        try:
            srv.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
'''


class HubClient:
    """Thin HTTP client talking to a live GPU Hub daemon (Kaggle HTTPS or Colab localhost SSH)."""

    def __init__(self, ctrl_base_url: str, control_token: str) -> None:
        self.ctrl_base_url = ctrl_base_url.rstrip("/")
        self.control_token = control_token

    def _headers(self) -> Dict[str, str]:
        return {
            "X-Control-Token": self.control_token,
            "User-Agent": "QwenColab/1.0",
            "Content-Type": "application/json",
        }

    def check_health(self, timeout: float = 5.0) -> bool:
        try:
            req = urllib.request.Request(self.ctrl_base_url + "/health", headers={"User-Agent": "QwenColab/1.0"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.status == 200
        except Exception:
            return False

    def get_status(self, timeout: float = 8.0) -> Dict[str, Any]:
        req = urllib.request.Request(self.ctrl_base_url + "/__hub/status", headers=self._headers())
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def get_logs(self, source: str = "hub", lines: int = 50, timeout: float = 10.0) -> str:
        qs = urllib.parse.urlencode({"source": source, "lines": int(lines)})
        req = urllib.request.Request(self.ctrl_base_url + f"/__hub/logs?{qs}", headers=self._headers())
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode("utf-8", errors="replace")

    def start_app(self, app_name: str, config: Dict[str, Any], timeout: float = 15.0) -> Dict[str, Any]:
        data = json.dumps({"app": app_name, "config": config}, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(self.ctrl_base_url + "/__hub/start", data=data, headers=self._headers(), method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def stop_app(self, timeout: float = 12.0) -> Dict[str, Any]:
        req = urllib.request.Request(self.ctrl_base_url + "/__hub/stop_app", data=b"{}", headers=self._headers(), method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode("utf-8"))

    def shutdown_hub(self, timeout: float = 12.0) -> Tuple[bool, str]:
        try:
            req = urllib.request.Request(self.ctrl_base_url + "/__hub/shutdown", data=b"{}", headers=self._headers(), method="POST")
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return True, r.read().decode("utf-8", errors="replace")
        except Exception as exc:
            return False, str(exc)

    def wait_app_ready(
        self,
        op_id: int,
        on_line: Optional[Callable[[str], None]] = None,
        timeout_sec: float = 900.0,
    ) -> Dict[str, Any]:
        """Stream live Hub logs while polling until the target app reaches `ready` or `error`."""
        seen_lines: List[str] = []
        deadline = time.time() + timeout_sec
        while time.time() < deadline:
            try:
                logs_txt = self.get_logs(source="hub", lines=80, timeout=8.0)
                cur_lines = [ln for ln in logs_txt.splitlines() if ln.strip()]
                if cur_lines:
                    # Find newly appended lines cleanly
                    start_idx = 0
                    if seen_lines:
                        last_seen = seen_lines[-1]
                        for i in range(len(cur_lines) - 1, -1, -1):
                            if cur_lines[i] == last_seen:
                                start_idx = i + 1
                                break
                    new_lines = cur_lines[start_idx:]
                    for ln in new_lines:
                        if on_line:
                            on_line(ln)
                    seen_lines = cur_lines[-80:]
            except Exception:
                pass

            try:
                st = self.get_status(timeout=8.0)
                if int(st.get("op_id", 0)) >= op_id:
                    state = st.get("state", "")
                    if state == "ready":
                        return st
                    if state == "error":
                        raise RuntimeError(st.get("state_message") or "远端应用启动失败")
            except RuntimeError:
                raise
            except Exception:
                pass

            time.sleep(2.5)
        raise RuntimeError("等待 GPU Hub 切换应用超时。")


def _push_or_resume_kaggle_hub(
    username: str,
    *,
    hf_token: str = "",
    unclaimed_timeout_sec: int = 180,
    force_new: bool = False,
    on_line: Optional[Callable[[str], None]] = None,
) -> Tuple[Any, str, str, float, bool]:
    """Return (api, kernel_ref, control_token, pushed_at, resumed_existing)."""
    from qwencolab_app.kaggle_backend import build_authenticated_kaggle_api

    api = build_authenticated_kaggle_api(username)
    kernel_ref = f"{username}/{HUB_KAGGLE_SLUG}"

    # Preserve existing FIFO queue position if this account already has a QUEUED/RUNNING Hub!
    if not force_new:
        pending = load_pending_kaggle_queue(username)
        if pending and pending.get("control_token"):
            pend_ref = str(pending.get("kernel_ref") or kernel_ref)
            try:
                st = api.kernels_status(pend_ref)
                st_str = str(getattr(st, "status", st)).upper()
                if "QUEUED" in st_str or "RUNNING" in st_str:
                    pushed_at = float(pending.get("pushed_at") or time.time())
                    if on_line:
                        elapsed = int(max(0.0, time.time() - pushed_at))
                        on_line(
                            f"[{username}] 检测到已有 {st_str} 状态底座（已排 {elapsed // 60}m{elapsed % 60:02d}s），"
                            f"直接接着排原顺位（不重推以免掉队尾）！"
                        )
                    return api, pend_ref, str(pending["control_token"]), pushed_at, True
            except Exception:
                pass

    control_token = secrets.token_hex(24)
    script_src = render_hub_remote_script(
        mode="kaggle",
        control_token=control_token,
        hf_token=hf_token,
        unclaimed_timeout_sec=unclaimed_timeout_sec,
    )

    with tempfile.TemporaryDirectory(prefix="qwencolab_hub_") as tmpdir:
        tmp_path = Path(tmpdir)
        (tmp_path / "run_gpu_hub.py").write_text(script_src, encoding="utf-8")
        meta = {
            "id": kernel_ref,
            "title": HUB_KAGGLE_TITLE,
            "code_file": "run_gpu_hub.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": True,
            "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        (tmp_path / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        resp = api.kernels_push(str(tmp_path), acc="NvidiaTeslaT4")
        if getattr(resp, "error", None):
            err_txt = str(resp.error)
            if "Maximum batch GPU session count" in err_txt:
                raise RuntimeError(
                    f"[{username}] Kaggle 并发 GPU 任务数已满 (上限 2 个): {err_txt}\n"
                    f"请在 kaggle.com 左下角 Active Events 停掉旧任务后再试。"
                )
            raise RuntimeError(f"[{username}] Kaggle 推送 GPU Hub 内核失败: {err_txt}")
        raw_ref = str(getattr(resp, "ref", "") or "").strip()
        if raw_ref.startswith("/code/"):
            raw_ref = raw_ref[len("/code/"):]
        raw_ref = raw_ref.strip("/")
        if raw_ref and "/" in raw_ref:
            kernel_ref = raw_ref
        pushed_at = time.time()
        save_pending_kaggle_queue(username, kernel_ref, control_token, pushed_at)
        if on_line:
            ver = getattr(resp, "version_number", "")
            on_line(f"[{username}] 已提交 Kaggle GPU Hub 底座 (v{ver}): https://www.kaggle.com/code/{kernel_ref}")

    return api, kernel_ref, control_token, pushed_at, False


def _poll_hub_logs_once(
    api: Any,
    kernel_ref: str,
    seen_set: set,
    timeout_sec: float = 8.0,
    on_line: Optional[Callable[[str], None]] = None,
    prefix: str = "",
) -> Tuple[Optional[str], Optional[str]]:
    """Non-blocking bounded read of Kaggle SSE logs; returns (ctrl_url, remote_error)."""
    ctrl_re = re.compile(r"QWENCOLAB_HUB_CTRL_URL=(https://[a-zA-Z0-9-]+\.trycloudflare\.com)")
    result: Dict[str, Optional[str]] = {"ctrl_url": None, "error": None}
    done_evt = threading.Event()

    def _worker() -> None:
        try:
            for ev in api.kernels_logs_stream(kernel_ref):
                if done_evt.is_set():
                    break
                data = ev.get("data", "") if isinstance(ev, dict) else str(ev)
                if not data:
                    continue
                for line in data.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        line = line.encode("latin-1").decode("utf-8")
                    except Exception:
                        pass
                    if "QWENCOLAB_ERROR=" in line:
                        result["error"] = line.split("QWENCOLAB_ERROR=", 1)[1].strip()
                    m = ctrl_re.search(line)
                    if m:
                        result["ctrl_url"] = m.group(1)
                        done_evt.set()
                        return
                    if line not in seen_set:
                        seen_set.add(line)
                        if on_line and (line.startswith("[") or "Error" in line or "Traceback" in line):
                            on_line(f"{prefix}{line}")
        except Exception:
            pass
        finally:
            done_evt.set()

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    done_evt.wait(timeout=timeout_sec)
    done_evt.set()
    return result["ctrl_url"], result["error"]


def _spawn_losing_hub_reaper(losers: List[Tuple[str, Any, str, str]]) -> None:
    """Silently shut down any losing queued Kaggle Hubs the instant they boot (in addition to 3-min remote auto-release)."""
    if not losers:
        return

    def _reap_one(username: str, api: Any, kernel_ref: str, control_token: str) -> None:
        deadline = time.time() + 1800  # watch up to 30 min while local process is alive
        seen: set = set()
        while time.time() < deadline:
            try:
                st = api.kernels_status(kernel_ref)
                st_str = str(getattr(st, "status", st)).upper()
                if any(k in st_str for k in ("COMPLETE", "ERROR", "CANCEL")):
                    return
                if "RUNNING" in st_str:
                    ctrl_url, _ = _poll_hub_logs_once(api, kernel_ref, seen, timeout_sec=8.0)
                    if ctrl_url:
                        time.sleep(5.0)
                        c = HubClient(ctrl_url, control_token)
                        for _ in range(12):
                            ok, _ = c.shutdown_hub(timeout=6.0)
                            if ok:
                                return
                            time.sleep(3.0)
                        return
            except Exception:
                pass
            time.sleep(15.0)

    for item in losers:
        threading.Thread(target=_reap_one, args=item, daemon=True).start()


def _classify_fatal_kaggle_error(detail: str) -> Optional[str]:
    """Return a concise human-readable reason if a Kaggle failure is permanent (should NOT auto-retry)."""
    low = (detail or "").lower()
    if any(k in low for k in ("no nvidia gpu detected", "phone verification", "纯 cpu 容器", "纯cpu容器")):
        return "被 Kaggle 静默降级为纯 CPU（该账号大概率未完成手机号验证，请到 https://www.kaggle.com/settings 绑定手机）"
    if "maximum batch gpu session count" in low:
        return "并发 GPU 任务数已满（请到 kaggle.com 左下角 Active Events 停掉旧任务）"
    if "quota" in low and any(k in low for k in ("exceed", "exhaust", "limit", "insufficient")):
        return "本周免费 GPU 额度不足"
    return None


def queue_kaggle_hub_multi(
    usernames: List[str],
    *,
    hf_token: str = "",
    max_wait_sec: float = 14400.0,
    auto_retry_on_error: bool = True,
    force_new: bool = False,
    unclaimed_timeout_sec: Optional[int] = None,
    on_line: Optional[Callable[[str], None]] = None,
) -> KaggleHubSession:
    """Smart persistent Kaggle GPU Hub queue supporting 1 or N accounts with FIFO resume,
    polite backoff auto-retry, winner claiming, and automatic cleanup of losing accounts.
    """
    if not usernames:
        raise RuntimeError("没有可用的 Kaggle 账号参与排队。")

    unclaimed_sec = (
        int(unclaimed_timeout_sec)
        if unclaimed_timeout_sec is not None
        else (180 if len(usernames) > 1 else 3600)
    )
    entries: List[Dict[str, Any]] = []
    for u in usernames:
        try:
            api, kref, tok, pushed_at, resumed = _push_or_resume_kaggle_hub(
                u,
                hf_token=hf_token,
                unclaimed_timeout_sec=unclaimed_sec,
                force_new=force_new,
                on_line=on_line,
            )
            entries.append(
                {
                    "username": u,
                    "api": api,
                    "kernel_ref": kref,
                    "control_token": tok,
                    "pushed_at": pushed_at,
                    "status": "QUEUED",
                    "seen_logs": set(),
                    "remote_error": None,
                    "err_count": 0,
                    "retry_after": 0.0,
                    "retries": 0,
                    "disabled": False,
                    "disable_reason": "",
                    "stale_hinted": False,
                }
            )
        except Exception as exc:
            if on_line:
                on_line(f"[{u}] 提交排队失败（已跳过）: {exc}")

    if not entries:
        raise RuntimeError("所有候选 Kaggle 账号均未能成功进入排队，请检查账号认证或 Active Events。")

    t_start = time.time()
    deadline = t_start + max_wait_sec
    last_summary = 0.0
    multi = len(entries) > 1

    while time.time() < deadline:
        now = time.time()
        status_parts: List[str] = []

        for e in entries:
            u = e["username"]
            if e["disabled"]:
                status_parts.append(f"{u}: 已移出(无GPU权限)")
                continue

            if e["retry_after"] > now:
                wait_left = int(e["retry_after"] - now)
                status_parts.append(f"{u}: 退避重排({wait_left}s)")
                continue

            if e["retry_after"] > 0 and e["retry_after"] <= now:
                e["retry_after"] = 0.0
                try:
                    api, kref, tok, pushed_at, _ = _push_or_resume_kaggle_hub(
                        u,
                        hf_token=hf_token,
                        unclaimed_timeout_sec=unclaimed_sec,
                        force_new=True,
                        on_line=on_line,
                    )
                    e.update(
                        api=api,
                        kernel_ref=kref,
                        control_token=tok,
                        pushed_at=pushed_at,
                        status="QUEUED",
                        seen_logs=set(),
                        remote_error=None,
                        err_count=0,
                        stale_hinted=False,
                    )
                except Exception as exc:
                    fatal = _classify_fatal_kaggle_error(str(exc))
                    if fatal:
                        e["disabled"] = True
                        e["disable_reason"] = fatal
                        clear_pending_kaggle_queue(u)
                        if on_line:
                            on_line(f"✗ [{u}] {fatal} — 已自动移出本次排队，不再重排。")
                        status_parts.append(f"{u}: 已移出")
                        continue
                    e["retries"] += 1
                    backoff = min(120, 30 * (2 ** min(e["retries"] - 1, 2)))
                    e["retry_after"] = time.time() + backoff
                    if on_line:
                        on_line(f"[{u}] 重推失败，{backoff}s 后重试: {exc}")
                    continue

            try:
                st = e["api"].kernels_status(e["kernel_ref"])
                e["err_count"] = 0
                st_str = str(getattr(st, "status", st)).upper()
                fail_msg = getattr(st, "failure_message", "") or ""
            except Exception as exc:
                e["err_count"] += 1
                if e["err_count"] >= 6 and not auto_retry_on_error:
                    raise RuntimeError(f"无法访问 Kaggle 内核 {e['kernel_ref']}: {exc}")
                status_parts.append(f"{u}: 查询重试")
                continue

            el = int(max(0.0, now - e["pushed_at"]))
            el_str = f"{el // 60}m{el % 60:02d}s"

            if "QUEUED" in st_str:
                e["status"] = "QUEUED"
                if el >= 180 * 60 and not e["stale_hinted"]:
                    e["stale_hinted"] = True
                    if on_line:
                        on_line(
                            f"⚠ [{u}] 已连续排队 {el // 60} 分钟（超过 3 小时）。若怀疑 Kaggle 调度卡死，可按 Ctrl+C 返回排队菜单选 [f] 强制重提新队列。"
                        )
                status_parts.append(f"{u}: QUEUED({el_str})")
                continue

            if any(k in st_str for k in ("ERROR", "CANCEL", "COMPLETE")):
                e["status"] = st_str
                # Grab final error line if any
                _, r_err = _poll_hub_logs_once(e["api"], e["kernel_ref"], e["seen_logs"], timeout_sec=3.0)
                detail = r_err or e["remote_error"] or fail_msg or st_str
                clear_pending_kaggle_queue(u)
                fatal = _classify_fatal_kaggle_error(detail)
                if fatal:
                    e["disabled"] = True
                    e["disable_reason"] = fatal
                    if on_line:
                        on_line(f"✗ [{u}] {fatal} — 已自动移出本次排队，不再无效重排。")
                    status_parts.append(f"{u}: 已移出(无GPU权限)")
                    continue
                if not auto_retry_on_error and not multi:
                    raise RuntimeError(f"Kaggle GPU Hub 运行失败 ({st_str}): {detail}")
                e["retries"] += 1
                backoff = min(120, 30 * (2 ** min(e["retries"] - 1, 2)))
                e["retry_after"] = time.time() + backoff
                if on_line:
                    on_line(f"[{u}] 队列状态变为 {st_str} ({detail[:100]})，{backoff}s 后自动重新排队...")
                status_parts.append(f"{u}: 即将重排({backoff}s)")
                continue

            # Kernel is RUNNING! Verify real GPU & poll logs for QWENCOLAB_HUB_CTRL_URL
            if e["status"] != "RUNNING":
                e["status"] = "RUNNING"
                if on_line:
                    on_line(f"[{u}] 容器已进入 RUNNING，正在校验双卡 T4 GPU 并启动 Hub 底座（约 10–20s）...")
            status_parts.append(f"{u}: RUNNING({el_str})")

            ctrl_url, r_err = _poll_hub_logs_once(
                e["api"],
                e["kernel_ref"],
                e["seen_logs"],
                timeout_sec=10.0,
                on_line=on_line,
                prefix=(f"[{u}] " if multi else ""),
            )
            if r_err:
                e["remote_error"] = r_err
                fatal = _classify_fatal_kaggle_error(r_err)
                if fatal:
                    e["disabled"] = True
                    e["disable_reason"] = fatal
                    clear_pending_kaggle_queue(u)
                    if on_line:
                        on_line(f"✗ [{u}] {fatal} — 已自动移出本次排队，不再无效重排。")
                    status_parts[-1] = f"{u}: 已移出(无GPU权限)"
                    continue
            if ctrl_url:
                if on_line:
                    on_line(f"★ [{u}] 已确认拿到双卡 T4 GPU！收到 Hub 控制地址 {ctrl_url}，等待 Cloudflare DNS/TLS 生效（约 5–15s）...")
                time.sleep(5.0)
                client = HubClient(ctrl_url, e["control_token"])
                t_w = time.time()
                healthy = False
                while time.time() - t_w < 85:
                    if client.check_health(timeout=5.0):
                        healthy = True
                        break
                    time.sleep(3.0)
                if not healthy:
                    if on_line:
                        on_line(f"[{u}] 控制隧道健康检查超时，继续监听其他候选或重试...")
                    continue

                # Claim the winning Hub reliably (disables remote unclaimed_timeout_sec)!
                claimed = False
                for _ in range(6):
                    try:
                        client.get_status(timeout=8.0)
                        claimed = True
                        break
                    except Exception:
                        time.sleep(2.0)
                if not claimed:
                    if on_line:
                        on_line(f"[{u}] 控制面认领重试未响应，继续监听其他候选或重试...")
                    continue

                sess = KaggleHubSession(
                    username=u,
                    kernel_ref=e["kernel_ref"],
                    ctrl_url=ctrl_url,
                    control_token=e["control_token"],
                    started_at=time.time(),
                )
                save_active_kaggle_hub_session(sess)
                clear_pending_kaggle_queue(u)

                # Clean up all active losing accounts (clear pending + background reaper + 3-min remote auto-release)
                losers = []
                for other in entries:
                    if other["username"] == u or other["disabled"]:
                        continue
                    clear_pending_kaggle_queue(other["username"])
                    losers.append((other["username"], other["api"], other["kernel_ref"], other["control_token"]))
                if losers:
                    if on_line:
                        names = ", ".join(x[0] for x in losers)
                        on_line(
                            f"已锁定胜出账号 [{u}]！其余账号 ({names}) 已启用后台自动关机守护 + 远端 3 分钟未认领自动释放，不会浪费额度。"
                        )
                    _spawn_losing_hub_reaper(losers)

                return sess

        if all(e["disabled"] for e in entries):
            reasons = "\n".join(f"  - {e['username']}: {e['disable_reason']}" for e in entries)
            raise RuntimeError(f"所有参与排队的 Kaggle 账号均因权限/硬件检查未通过被移出：\n{reasons}")

        if on_line and status_parts and (now - last_summary >= 20.0):
            last_summary = now
            tot_el = int(now - t_start)
            on_line(
                f"[排队守护 {tot_el // 60:02d}m{tot_el % 60:02d}s] "
                + " | ".join(status_parts)
                + "  (抢到后自动语音+弹窗提醒，Ctrl+C 可随时退出)"
            )

        time.sleep(8.0)

    raise RuntimeError(f"排队等待已达上限 ({int(max_wait_sec // 60)} 分钟)，请稍后再试。")


def boot_kaggle_hub(
    username: str,
    hf_token: str = "",
    on_line: Optional[Callable[[str], None]] = None,
    max_wait_sec: float = 14400.0,
    auto_retry_on_error: bool = True,
    force_new: bool = False,
) -> KaggleHubSession:
    """Push (or resume) and boot a persistent Kaggle dual-T4 GPU Hub."""
    return queue_kaggle_hub_multi(
        [username],
        hf_token=hf_token,
        max_wait_sec=max_wait_sec,
        auto_retry_on_error=auto_retry_on_error,
        force_new=force_new,
        on_line=on_line,
    )


def boot_colab_hub(
    email: str,
    gpu_key: str,
    hf_token: str = "",
    on_line: Optional[Callable[[str], None]] = None,
) -> str:
    """Allocate/reuse Colab GPU Hub session, launch detached daemon, and return control_token."""
    from qwencolab_app.colab_runner import ensure_colab_session, run_colab_cmd

    ensure_colab_session(
        email,
        HUB_COLAB_SESSION,
        gpu_key,
        alloc_timeout_sec=120,
        on_line=on_line,
    )
    control_token = secrets.token_hex(24)
    daemon_src = render_hub_remote_script(mode="colab", control_token=control_token, hf_token=hf_token)

    # Wrapper script writes daemon_src to /tmp/qwencolab_hub/hub_daemon.py and launches it detached!
    launcher = (
        "import os, subprocess, sys, time, urllib.request\n"
        "from pathlib import Path\n"
        "d = Path('/tmp/qwencolab_hub'); d.mkdir(parents=True, exist_ok=True)\n"
        "p = d / 'hub_daemon.py'\n"
        f"p.write_text({daemon_src!r}, encoding='utf-8')\n"
        "subprocess.run(['pkill', '-f', '/tmp/qwencolab_hub/hub_daemon.py'], capture_output=True)\n"
        "time.sleep(0.5)\n"
        "lf = open(d / 'daemon_boot.log', 'w', encoding='utf-8')\n"
        "proc = subprocess.Popen([sys.executable, str(p)], stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)\n"
        "t0 = time.time()\n"
        "while time.time() - t0 < 30:\n"
        "    if proc.poll() is not None:\n"
        "        print((d / 'daemon_boot.log').read_text(errors='replace')[-1500:])\n"
        "        raise SystemExit(1)\n"
        "    try:\n"
        f"        with urllib.request.urlopen('http://127.0.0.1:{HUB_REMOTE_CTRL_PORT}/health', timeout=2) as r:\n"
        "            if r.status == 200:\n"
        "                print('QWENCOLAB_COLAB_HUB_OK', flush=True)\n"
        "                raise SystemExit(0)\n"
        "    except Exception:\n"
        "        pass\n"
        "    time.sleep(0.5)\n"
        "raise SystemExit(2)\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(launcher)
        tmp_path = f.name
    try:
        res = run_colab_cmd(
            email,
            ["exec", "-s", HUB_COLAB_SESSION, "--timeout", "45", "-f", tmp_path],
            stream=True,
            on_line=on_line,
            timeout=60,
        )
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
    if res.returncode != 0 or "QWENCOLAB_COLAB_HUB_OK" not in res.stdout:
        raise RuntimeError(f"Colab GPU Hub 守护进程启动失败 (exit={res.returncode}):\n{res.stdout[-1000:]}\n{res.stderr[-500:]}")
    return control_token


def probe_colab_hub_meta(email: str) -> Optional[dict]:
    """Check if Colab Hub daemon is already running and return its saved meta (including control_token)."""
    from qwencolab_app.colab_runner import run_colab_cmd

    code = (
        "import json, urllib.request\n"
        "from pathlib import Path\n"
        "try:\n"
        f"    r = urllib.request.urlopen('http://127.0.0.1:{HUB_REMOTE_CTRL_PORT}/health', timeout=3)\n"
        "    if r.status == 200:\n"
        "        m = Path('/tmp/qwencolab_hub/hub_meta.json')\n"
        "        if m.exists():\n"
        "            print('HUB_META:' + m.read_text(encoding='utf-8').strip())\n"
        "except Exception:\n"
        "    pass\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        tmp = f.name
    try:
        res = run_colab_cmd(
            email,
            ["exec", "-s", HUB_COLAB_SESSION, "--timeout", "12", "-f", tmp],
            timeout=20,
            extra_env={"COLAB_CLI_REQUEST_TIMEOUT": "12"},
        )
        for ln in res.stdout.splitlines():
            if ln.startswith("HUB_META:"):
                return json.loads(ln[len("HUB_META:"):])
    except Exception:
        return None
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass
    return None


class ColabHubMultiTunnel:
    """Single SSH connection forwarding Control + LLM + ComfyUI + VoxCPM2 ports simultaneously."""

    def __init__(
        self,
        *,
        email: str,
        local_llm_port: int = DEFAULT_LOCAL_PORT,
        local_comfy_port: int = COMFY_DEFAULT_LOCAL_PORT,
        local_voxcpm_port: int = VOXCPM_DEFAULT_LOCAL_PORT,
        on_event: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.email = email
        self.local_ctrl_port = _pick_ephemeral_port()
        self.llm_upstream_port = _pick_ephemeral_port()
        self.local_llm_port = local_llm_port
        self.local_comfy_port = local_comfy_port
        self.local_voxcpm_port = local_voxcpm_port
        self.on_event = on_event

        self._stop_evt = threading.Event()
        self._proc: Optional[subprocess.Popen[str]] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self.connected = False
        self.last_error = ""

        # Local Codex proxy sits in front of llm_upstream_port (only active when user runs LLM)
        self.codex_proxy: Optional[LocalCodexProxy] = None

    def _build_ssh_cmd(self) -> List[str]:
        from qwencolab_app.colab_runner import colab_base_cmd, ensure_ed25519_ssh_key

        key_path = ensure_ed25519_ssh_key()
        proxy_argv = colab_base_cmd(self.email) + [
            "ssh",
            "--proxy-mode",
            "-s", HUB_COLAB_SESSION,
            "-i", str(key_path),
        ]
        proxy_cmd = shlex.join(proxy_argv)
        return [
            "ssh",
            "-N",
            "-T",
            "-o", f"ProxyCommand={proxy_cmd}",
            "-o", "StrictHostKeyChecking=no",
            "-o", f"UserKnownHostsFile={os.devnull}",
            "-o", "ControlMaster=no",
            "-o", "ControlPath=none",
            "-o", "LogLevel=ERROR",
            "-o", "ExitOnForwardFailure=yes",
            "-o", "ServerAliveInterval=20",
            "-o", "ServerAliveCountMax=3",
            "-i", str(key_path),
            "-L", f"127.0.0.1:{self.local_ctrl_port}:127.0.0.1:{HUB_REMOTE_CTRL_PORT}",
            "-L", f"127.0.0.1:{self.llm_upstream_port}:127.0.0.1:{HUB_REMOTE_LLM_PORT}",
            "-L", f"127.0.0.1:{self.local_comfy_port}:127.0.0.1:{HUB_REMOTE_COMFY_PORT}",
            "-L", f"127.0.0.1:{self.local_voxcpm_port}:127.0.0.1:{HUB_REMOTE_VOXCPM_PORT}",
            "root@colab-runtime",
        ]

    def _check_ctrl_health(self, timeout: float = 2.5) -> bool:
        conn = None
        try:
            conn = http.client.HTTPConnection("127.0.0.1", self.local_ctrl_port, timeout=timeout)
            conn.request("GET", "/health")
            r = conn.getresponse()
            r.read()
            return r.status == 200
        except Exception:
            return False
        finally:
            if conn:
                try:
                    conn.close()
                except Exception:
                    pass

    def _loop(self) -> None:
        from qwencolab_app.accounts import build_colab_env

        env = build_colab_env(self.email)
        while not self._stop_evt.is_set():
            cmd = self._build_ssh_cmd()
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            with self._lock:
                self._proc = proc
            err = proc.stderr.read() if proc.stderr else ""
            proc.wait()
            self.connected = False
            if self._stop_evt.is_set():
                break
            self.last_error = err.strip()[-300:]
            if self.on_event:
                suffix = f" ({self.last_error.splitlines()[-1][:120]})" if self.last_error else ""
                self.on_event(f"Colab Hub SSH 隧道断开，正在自动重连...{suffix}")
            self._stop_evt.wait(2.0)

    def start(self, wait_ready_seconds: float = 30.0) -> bool:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        deadline = time.time() + wait_ready_seconds
        while time.time() < deadline:
            if self._check_ctrl_health(timeout=2.0):
                self.connected = True
                return True
            time.sleep(0.5)
        return False

    def enable_codex_proxy(self) -> None:
        if self.codex_proxy is None:
            self.codex_proxy = LocalCodexProxy(
                listen_port=self.local_llm_port,
                upstream_port=self.llm_upstream_port,
                speed_mode="fast",
            )
            self.codex_proxy.start()

    def disable_codex_proxy(self) -> None:
        if self.codex_proxy is not None:
            try:
                self.codex_proxy.stop()
            except Exception:
                pass
            self.codex_proxy = None

    def stop(self) -> None:
        self._stop_evt.set()
        self.disable_codex_proxy()
        with self._lock:
            proc = self._proc
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except Exception:
                proc.kill()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)


def build_comfyui_start_config(preset: Any, hf_token: str = "") -> Dict[str, Any]:
    cfg: Dict[str, Any] = {
        "preset_name": preset.name,
        "kind": preset.kind,
        "dit_url": preset.dit_url,
        "dit_file": preset.dit_file,
        "dit_size_gb": preset.dit_size_gb,
        "te_url": preset.te_url,
        "te_file": preset.te_file,
        "te_size_gb": preset.te_size_gb,
        "vae_url": preset.vae_url,
        "vae_file": preset.vae_basename,
        "vae_size_gb": preset.vae_size_gb,
        "audio_vae_url": preset.audio_vae_url,
        "audio_vae_file": preset.audio_vae_basename,
        "audio_vae_size_gb": preset.audio_vae_size_gb,
        "lora_url": preset.lora_url,
        "lora_file": preset.lora_basename,
        "lora_size_gb": preset.lora_size_gb,
        "hf_token": hf_token,
    }
    if preset.kind == "image":
        from qwencolab_app.comfy_presets import build_ready_t2i_workflow

        cfg["ready_workflow"] = build_ready_t2i_workflow(preset, 2048, 2048)
    return cfg
