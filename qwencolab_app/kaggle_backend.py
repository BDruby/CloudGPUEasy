"""Multi-account Kaggle GPU (free dual T4 x2 = 32 GB VRAM) deployment backend.

Uses the official `kaggle` SDK (v2.2+):
- Multi-account credential isolation (OAuth browser login, KGAT_ API token, or kaggle.json)
- Live weekly GPU quota reporting via `quota_view()` (30h/week free dual T4 x2!)
- Headless GPU kernel deployment via `kernels_push(..., acc="NvidiaTeslaT4")`
- Real-time log streaming via `kernels_logs_stream()` to capture the Cloudflare tunnel URL
- Authenticated remote `/__qwencolab/shutdown` & `/__qwencolab/logs` endpoints so pressing
  `s` releases the Kaggle GPU immediately without opening a browser!
- Bridges into the exact same local `LocalCodexProxy` on `http://127.0.0.1:8080/v1` so
  Codex requires zero configuration changes between Colab and Kaggle.
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import re
import secrets
import shutil
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import keyring

from qwencolab_app.accounts import APP_CONFIG_DIR, _ensure_private_dir, _write_private_json
from qwencolab_app.local_proxy import LocalCodexProxy
from qwencolab_app.models import GpuProfile


KAGGLE_ACCOUNTS_INDEX = APP_CONFIG_DIR / "kaggle_accounts.json"
KAGGLE_ACCOUNTS_DIR = APP_CONFIG_DIR / "kaggle_accounts"
KAGGLE_KEYRING_SERVICE = "qwencolab-kaggle-accounts"
KAGGLE_KERNEL_SLUG = "qwencolab-qwen38-api"
KAGGLE_KERNEL_TITLE = "QwenColab Qwen38 API"
CLOUDFLARED_URL = "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64"

KAGGLE_GPU_PROFILES: List[GpuProfile] = [
    GpuProfile(
        key="NvidiaTeslaT4",
        label="Kaggle 免费双卡 GPU T4 × 2 (共 32 GB VRAM)",
        vram_gb=30,
        default_ctx=262144,
        recommended_model_key="qwen4-sc117-q4km",
        tier_note="★ 免费账号每周 30 小时 · 推荐 Qwen4-35B-A3B 无审查 (256K 上下文 + MTP 加速)",
    ),
]


@dataclass
class KaggleAccountRecord:
    username: str
    auth_type: str = "oauth"  # "oauth" | "token" | "legacy"
    alias: str = ""
    added_at: float = 0.0
    last_used_at: float = 0.0


@dataclass
class KaggleActiveSession:
    username: str
    kernel_ref: str
    tunnel_url: str
    control_token: str
    model_alias: str
    model_name: str
    ctx_size: int
    api_key: str
    started_at: float


@dataclass
class KaggleLiveStatus:
    username: str
    ok: bool
    gpu_remaining_hours: Optional[float] = None
    gpu_total_hours: Optional[float] = None
    quota_refresh: str = ""
    active_session: Optional[KaggleActiveSession] = None
    tunnel_healthy: bool = False
    error: str = ""


@dataclass(frozen=True)
class KaggleDeployConfig:
    model_url: str
    model_filename: str
    model_alias: str
    api_key: str
    ctx_size: int
    kv_cache_type: str
    llama_tag: str
    llama_bin_url: str
    llama_cudart_url: str
    control_token: str
    hf_token: str = ""
    max_hours: float = 11.5
    has_mtp: bool = False
    is_qwen4: bool = False
    extra_downloads: Tuple[Tuple[str, str], ...] = ()
    is_muse_glimmer: bool = False
    draft_url: str = ""
    draft_filename: str = ""
    draft_n_max: int = 8
    lora_url: str = ""
    lora_filename: str = ""


_KAGGLE_IMPORT_LOCK = threading.Lock()
_KAGGLE_MODULES = None


def _import_kaggle_quiet():
    """Import KaggleApi & kagglesdk cleanly once without stdout banner or sys.stdin races."""
    global _KAGGLE_MODULES
    if _KAGGLE_MODULES is not None:
        return _KAGGLE_MODULES
    with _KAGGLE_IMPORT_LOCK:
        if _KAGGLE_MODULES is not None:
            return _KAGGLE_MODULES
        buf = io.StringIO()
        saved_stdin = sys.stdin
        try:
            # kaggle 2.2.5's __init__.py calls api.authenticate() on import and can close sys.stdin!
            sys.stdin = io.StringIO("")
            with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                from kaggle.api.kaggle_api_extended import KaggleApi
                from kagglesdk import KaggleClient, KaggleCredentials, KaggleOAuth
            _KAGGLE_MODULES = (KaggleApi, KaggleClient, KaggleCredentials, KaggleOAuth)
        finally:
            sys.stdin = saved_stdin
            if getattr(sys.stdin, "closed", False):
                sys.stdin = open(0, "r", encoding="utf-8", closefd=False)
        return _KAGGLE_MODULES


def _safe_slug(name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", name.strip().lower())


def get_kaggle_account_dir(username: str) -> Path:
    d = KAGGLE_ACCOUNTS_DIR / _safe_slug(username)
    _ensure_private_dir(d)
    return d


def get_kaggle_session_path(username: str) -> Path:
    return get_kaggle_account_dir(username) / "active_session.json"


def _save_secret_payload(username: str, payload: dict) -> None:
    raw = json.dumps(payload, ensure_ascii=False)
    try:
        keyring.set_password(KAGGLE_KEYRING_SERVICE, username, raw)
    except Exception:
        pass
    _write_private_json(get_kaggle_account_dir(username) / "auth.json", payload)


def _load_secret_payload(username: str) -> Optional[dict]:
    raw: Optional[str] = None
    try:
        raw = keyring.get_password(KAGGLE_KEYRING_SERVICE, username)
    except Exception:
        raw = None
    p = get_kaggle_account_dir(username) / "auth.json"
    if not raw and p.is_file():
        raw = p.read_text(encoding="utf-8")
    if not raw:
        return None
    try:
        return json.loads(raw)
    except Exception:
        return None


def list_kaggle_accounts() -> List[KaggleAccountRecord]:
    if not KAGGLE_ACCOUNTS_INDEX.is_file():
        return []
    try:
        data = json.loads(KAGGLE_ACCOUNTS_INDEX.read_text(encoding="utf-8"))
        records = [KaggleAccountRecord(**item) for item in data.get("accounts", [])]
        records.sort(key=lambda r: (r.last_used_at, r.added_at), reverse=True)
        return records
    except Exception:
        return []


def _save_kaggle_accounts_index(records: List[KaggleAccountRecord]) -> None:
    _write_private_json(
        KAGGLE_ACCOUNTS_INDEX,
        {"accounts": [asdict(r) for r in records]},
    )


def upsert_kaggle_account(username: str, auth_type: str, secret_payload: dict, alias: str = "") -> KaggleAccountRecord:
    username = username.strip()
    _save_secret_payload(username, secret_payload)
    records = list_kaggle_accounts()
    now = time.time()
    existing = next((r for r in records if r.username.lower() == username.lower()), None)
    if existing:
        existing.auth_type = auth_type
        if alias:
            existing.alias = alias
        existing.last_used_at = now
        rec = existing
    else:
        rec = KaggleAccountRecord(
            username=username,
            auth_type=auth_type,
            alias=alias,
            added_at=now,
            last_used_at=now,
        )
        records.append(rec)
    _save_kaggle_accounts_index(records)
    return rec


def touch_kaggle_account_used(username: str) -> None:
    records = list_kaggle_accounts()
    for r in records:
        if r.username.lower() == username.lower():
            r.last_used_at = time.time()
            break
    _save_kaggle_accounts_index(records)


def remove_kaggle_account(username: str) -> None:
    records = [r for r in list_kaggle_accounts() if r.username.lower() != username.lower()]
    _save_kaggle_accounts_index(records)
    try:
        keyring.delete_password(KAGGLE_KEYRING_SERVICE, username)
    except Exception:
        pass
    d = get_kaggle_account_dir(username)
    if d.exists():
        shutil.rmtree(d, ignore_errors=True)


def save_active_kaggle_session(sess: KaggleActiveSession) -> None:
    _write_private_json(get_kaggle_session_path(sess.username), asdict(sess))


def load_active_kaggle_session(username: str) -> Optional[KaggleActiveSession]:
    p = get_kaggle_session_path(username)
    if not p.is_file():
        return None
    try:
        return KaggleActiveSession(**json.loads(p.read_text(encoding="utf-8")))
    except Exception:
        return None


def clear_active_kaggle_session(username: str) -> None:
    p = get_kaggle_session_path(username)
    if p.exists():
        try:
            p.unlink()
        except OSError:
            pass


_KAGGLE_ENV_LOCK = threading.Lock()


def build_authenticated_kaggle_api(username: str):
    """Build an isolated, authenticated `KaggleApi` instance for `username`."""
    KaggleApi, KaggleClient, KaggleCredentials, _ = _import_kaggle_quiet()
    payload = _load_secret_payload(username)
    if not payload:
        raise RuntimeError(f"Kaggle 账号 {username} 凭证缺失，请重新登录。")

    auth_type = payload.get("auth_type")
    acct_dir = get_kaggle_account_dir(username)

    with _KAGGLE_ENV_LOCK:
        old_env = {
            k: os.environ.get(k)
            for k in ("KAGGLE_API_TOKEN", "KAGGLE_USERNAME", "KAGGLE_KEY", "KAGGLE_CONFIG_DIR")
        }
        try:
            for k in old_env:
                os.environ.pop(k, None)

            def _auth_api_no_exit(api_obj) -> None:
                buf = io.StringIO()
                try:
                    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
                        api_obj.authenticate()
                except SystemExit:
                    raise RuntimeError(f"Kaggle 账号 {username} 认证失败或凭证已失效，请重新登录。")

            if auth_type == "oauth":
                from datetime import datetime, timedelta, timezone

                cred_path = acct_dir / "credentials.json"
                _write_private_json(cred_path, payload["credentials"])

                def _refresh_oauth_token(creds_obj) -> str:
                    resp = creds_obj.generate_access_token()
                    if resp is None or not getattr(resp, "token", None):
                        raise RuntimeError(f"Kaggle 账号 {username} OAuth 刷新失败，请重新登录。")
                    creds_obj._access_token = resp.token
                    creds_obj._access_token_expiration = datetime.now(timezone.utc) + timedelta(
                        seconds=resp.expires_in
                    )
                    creds_obj.save(file_path=str(cred_path))
                    payload["credentials"] = json.loads(cred_path.read_text(encoding="utf-8"))
                    _save_secret_payload(username, payload)
                    return creds_obj._access_token

                with KaggleClient() as client:
                    creds = KaggleCredentials.load(client=client, file_path=str(cred_path))
                    if creds is None:
                        raise RuntimeError("OAuth 凭证损坏，请重新登录。")
                    now_utc = datetime.now(timezone.utc)
                    exp = getattr(creds, "_access_token_expiration", None)
                    if exp is not None and exp.tzinfo is None:
                        exp = exp.replace(tzinfo=timezone.utc)
                    # Note: upstream kagglesdk's access_token_has_expired() checks `exp < now - 30m`
                    # (sign bug!), so we proactively refresh 5 minutes BEFORE actual expiration.
                    if (not getattr(creds, "_access_token", None)) or (exp is None) or (exp <= now_utc + timedelta(minutes=5)):
                        access_token = _refresh_oauth_token(creds)
                    else:
                        access_token = creds._access_token

                os.environ["KAGGLE_API_TOKEN"] = access_token
                api = KaggleApi()
                try:
                    _auth_api_no_exit(api)
                except RuntimeError:
                    # Force one refresh in case server invalidated token early (clear stale env token first!)
                    os.environ.pop("KAGGLE_API_TOKEN", None)
                    try:
                        with KaggleClient() as client:
                            creds = KaggleCredentials.load(client=client, file_path=str(cred_path))
                            if creds is None:
                                raise RuntimeError(f"Kaggle 账号 {username} OAuth 凭证损坏，请重新登录。")
                            access_token = _refresh_oauth_token(creds)
                    except Exception as exc:
                        raise RuntimeError(f"Kaggle 账号 {username} OAuth 已失效，请按 a 重新登录 ({exc})")
                    os.environ["KAGGLE_API_TOKEN"] = access_token
                    api = KaggleApi()
                    _auth_api_no_exit(api)
                return api

            elif auth_type == "token":
                os.environ["KAGGLE_API_TOKEN"] = payload["api_token"]
                api = KaggleApi()
                _auth_api_no_exit(api)
                return api

            elif auth_type == "legacy":
                os.environ["KAGGLE_CONFIG_DIR"] = str(acct_dir)
                _write_private_json(
                    acct_dir / "kaggle.json",
                    {"username": payload["username"], "key": payload["key"]},
                )
                api = KaggleApi()
                _auth_api_no_exit(api)
                return api

            else:
                raise RuntimeError(f"未知 Kaggle 认证类型: {auth_type}")
        finally:
            for k, v in old_env.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


def login_kaggle_oauth(alias: str = "") -> KaggleAccountRecord:
    """Authenticate a Kaggle account via official browser OAuth flow."""
    _, KaggleClient, KaggleCredentials, KaggleOAuth = _import_kaggle_quiet()
    default_cred_file = Path(os.path.expanduser(KaggleCredentials.DEFAULT_CREDENTIALS_FILE))
    backup_data = default_cred_file.read_text(encoding="utf-8") if default_cred_file.is_file() else None

    try:
        with KaggleClient() as client:
            oauth = KaggleOAuth(client=client)
            oauth.authenticate(scopes=["resources.admin:*"], no_launch_browser=False)
            creds = KaggleCredentials.load(client=client)
            if not creds:
                raise RuntimeError("OAuth 登录未返回凭证。")
            username = creds.get_username() or creds.introspect()
            cred_json = json.loads(default_cred_file.read_text(encoding="utf-8"))
    finally:
        # Restore whatever previously lived in ~/.kaggle/credentials.json so we don't clobber global state
        if backup_data is not None:
            default_cred_file.write_text(backup_data, encoding="utf-8")
        elif default_cred_file.is_file():
            try:
                default_cred_file.unlink()
            except OSError:
                pass

    return upsert_kaggle_account(
        username=username,
        auth_type="oauth",
        secret_payload={"auth_type": "oauth", "username": username, "credentials": cred_json},
        alias=alias,
    )


def login_kaggle_api_token(api_token: str, alias: str = "") -> KaggleAccountRecord:
    """Authenticate using Kaggle's `KGAT_...` API Token (auto-detects username)."""
    api_token = api_token.strip()
    if not api_token:
        raise ValueError("API Token 不能为空。")
    KaggleApi, _, _, _ = _import_kaggle_quiet()
    with _KAGGLE_ENV_LOCK:
        old_tok = os.environ.get("KAGGLE_API_TOKEN")
        try:
            os.environ["KAGGLE_API_TOKEN"] = api_token
            api = KaggleApi()
            api.authenticate()
            username = api.get_config_value("username")
            if not username:
                username = api._introspect_token(api_token)
        finally:
            if old_tok is None:
                os.environ.pop("KAGGLE_API_TOKEN", None)
            else:
                os.environ["KAGGLE_API_TOKEN"] = old_tok

    if not username:
        raise RuntimeError("Token 验证失败：无法获取 Kaggle 用户名，请确认 Token 正确且未过期。")

    return upsert_kaggle_account(
        username=username,
        auth_type="token",
        secret_payload={"auth_type": "token", "username": username, "api_token": api_token},
        alias=alias,
    )


def login_kaggle_legacy_json(username: str, key: str, alias: str = "") -> KaggleAccountRecord:
    """Authenticate using legacy kaggle.json (`username` + `key`)."""
    username = username.strip()
    key = key.strip()
    if not username or not key:
        raise ValueError("username 和 key 均不能为空。")
    rec = upsert_kaggle_account(
        username=username,
        auth_type="legacy",
        secret_payload={"auth_type": "legacy", "username": username, "key": key},
        alias=alias,
    )
    # Validate by fetching quota
    api = build_authenticated_kaggle_api(username)
    api.quota_view()
    return rec


def check_kaggle_tunnel_health(tunnel_url: str, timeout: float = 5.0) -> bool:
    try:
        req = urllib.request.Request(
            tunnel_url.rstrip("/") + "/health",
            headers={"User-Agent": "QwenColab/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def shutdown_kaggle_remote(sess: KaggleActiveSession) -> Tuple[bool, str]:
    """Send authenticated remote shutdown signal to stop the Kaggle kernel and free GPU quota."""
    try:
        req = urllib.request.Request(
            sess.tunnel_url.rstrip("/") + "/__qwencolab/shutdown",
            data=b"{}",
            headers={
                "X-Control-Token": sess.control_token,
                "Content-Type": "application/json",
                "User-Agent": "QwenColab/1.0",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=12) as r:
            msg = r.read().decode("utf-8", errors="replace")
        clear_active_kaggle_session(sess.username)
        return True, msg or "OK"
    except Exception as exc:
        clear_active_kaggle_session(sess.username)
        return False, str(exc)


def fetch_kaggle_remote_logs(sess: KaggleActiveSession, lines: int = 35) -> str:
    try:
        req = urllib.request.Request(
            sess.tunnel_url.rstrip("/") + f"/__qwencolab/logs?lines={int(lines)}",
            headers={
                "X-Control-Token": sess.control_token,
                "User-Agent": "QwenColab/1.0",
            },
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.read().decode("utf-8", errors="replace").strip()
    except Exception as exc:
        return f"(拉取 Kaggle 远端日志失败: {exc})"


def _discover_running_kaggle_tunnel(api, username: str, timeout_sec: float = 5.0) -> Tuple[str, Optional[str]]:
    """Check if `{username}/{KAGGLE_KERNEL_SLUG}` is RUNNING/QUEUED on Kaggle and extract its live tunnel URL."""
    kernel_ref = f"{username}/{KAGGLE_KERNEL_SLUG}"
    try:
        st = api.kernels_status(kernel_ref)
        st_str = str(getattr(st, "status", st)).upper()
    except Exception:
        return "UNKNOWN", None

    if "RUNNING" not in st_str:
        return st_str, None

    url_re = re.compile(r"QWENCOLAB_TUNNEL_URL=(https://[a-zA-Z0-9-]+\.trycloudflare\.com)")
    found_url: Optional[str] = None
    done_evt = threading.Event()

    def _scan() -> None:
        nonlocal found_url
        try:
            for ev in api.kernels_logs_stream(kernel_ref):
                if done_evt.is_set():
                    break
                data = ev.get("data", "") if isinstance(ev, dict) else str(ev)
                for m in url_re.finditer(data):
                    found_url = m.group(1)
                    done_evt.set()
                    return
        except Exception:
            pass

    t = threading.Thread(target=_scan, daemon=True)
    t.start()
    done_evt.wait(timeout=timeout_sec)
    done_evt.set()
    return st_str, found_url


def fetch_kaggle_live_status(username: str) -> KaggleLiveStatus:
    try:
        api = build_authenticated_kaggle_api(username)
        resp = api.quota_view()
        gpu_rem: Optional[float] = None
        gpu_tot: Optional[float] = None
        if getattr(resp, "gpu_quota", None) is not None:
            used_h = resp.gpu_quota.time_used.total_seconds() / 3600.0
            tot_h = resp.gpu_quota.total_time_allowed.total_seconds() / 3600.0
            gpu_tot = tot_h
            gpu_rem = max(0.0, tot_h - used_h)
        refresh = ""
        if getattr(resp, "quota_refresh_time", None) is not None:
            refresh = str(resp.quota_refresh_time)[:16]

        sess = load_active_kaggle_session(username)
        healthy = False
        if sess and sess.tunnel_url:
            healthy = check_kaggle_tunnel_health(sess.tunnel_url, timeout=4.0)
            if not healthy:
                # Keep control_token only if kernel is still running; otherwise clear stale session
                st_str, discovered_url = _discover_running_kaggle_tunnel(api, username, timeout_sec=4.0)
                if discovered_url and check_kaggle_tunnel_health(discovered_url, timeout=4.0):
                    sess.tunnel_url = discovered_url
                    save_active_kaggle_session(sess)
                    healthy = True
                elif "RUNNING" not in st_str and "QUEUED" not in st_str:
                    clear_active_kaggle_session(username)
                    sess = None
        else:
            st_str, discovered_url = _discover_running_kaggle_tunnel(api, username, timeout_sec=4.0)
            if discovered_url and check_kaggle_tunnel_health(discovered_url, timeout=4.0):
                sess = KaggleActiveSession(
                    username=username,
                    kernel_ref=f"{username}/{KAGGLE_KERNEL_SLUG}",
                    tunnel_url=discovered_url,
                    control_token=(sess.control_token if sess else ""),
                    model_alias=(sess.model_alias if sess else "qwen3.8-27b-uncensored"),
                    model_name=(sess.model_name if sess else "已运行中的 Kaggle Qwen3.8"),
                    ctx_size=(sess.ctx_size if sess else 65536),
                    api_key=(sess.api_key if sess else (os.environ.get("COLAB_QWEN_API_KEY") or "sk-colab-qwen")),
                    started_at=time.time(),
                )
                save_active_kaggle_session(sess)
                healthy = True

        return KaggleLiveStatus(
            username=username,
            ok=True,
            gpu_remaining_hours=gpu_rem,
            gpu_total_hours=gpu_tot,
            quota_refresh=refresh,
            active_session=sess,
            tunnel_healthy=healthy,
        )
    except Exception as exc:
        return KaggleLiveStatus(username=username, ok=False, error=str(exc))


def fetch_all_kaggle_live_status(records: List[KaggleAccountRecord]) -> Dict[str, KaggleLiveStatus]:
    results: Dict[str, KaggleLiveStatus] = {}
    if not records:
        return results
    # Import Kaggle SDK once on the main thread before fanning out worker threads
    _import_kaggle_quiet()
    with ThreadPoolExecutor(max_workers=min(4, len(records))) as pool:
        fmap = {pool.submit(fetch_kaggle_live_status, r.username): r.username for r in records}
        for fut in as_completed(fmap):
            results[fmap[fut]] = fut.result()
    return results


def render_kaggle_kernel_script(cfg: KaggleDeployConfig) -> str:
    """Generate the self-contained Python script pushed to Kaggle GPU T4 x2."""
    cfg_json = json.dumps(
        {
            "model_url": cfg.model_url,
            "model_filename": cfg.model_filename,
            "model_alias": cfg.model_alias,
            "api_key": cfg.api_key,
            "ctx_size": cfg.ctx_size,
            "kv_cache_type": cfg.kv_cache_type,
            "llama_tag": cfg.llama_tag,
            "llama_bin_url": cfg.llama_bin_url,
            "llama_cudart_url": cfg.llama_cudart_url,
            "cloudflared_url": CLOUDFLARED_URL,
            "control_token": cfg.control_token,
            "hf_token": cfg.hf_token,
            "max_hours": cfg.max_hours,
            "has_mtp": cfg.has_mtp,
            "is_qwen4": cfg.is_qwen4,
            "extra_downloads": [list(pair) for pair in cfg.extra_downloads],
            "is_muse_glimmer": cfg.is_muse_glimmer,
            "draft_url": cfg.draft_url,
            "draft_filename": cfg.draft_filename,
            "draft_n_max": cfg.draft_n_max,
            "lora_url": cfg.lora_url,
            "lora_filename": cfg.lora_filename,
        },
        ensure_ascii=False,
    )

    return f'''# Auto-generated by QwenColab — runs inside Kaggle GPU T4 x2 kernel
import concurrent.futures
import glob
import http.client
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
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CFG = json.loads({cfg_json!r})

WORK_DIR = Path("/tmp/qwencolab")
BIN_DIR = WORK_DIR / f"llama-{{CFG['llama_tag']}}"
MODEL_DIR = WORK_DIR / "models"
LOG_PATH = WORK_DIR / "llama-server.log"
CF_BIN = WORK_DIR / "cloudflared"
LLAMA_PORT = 18081
ROUTER_PORT = 18080

WORK_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
SHUTDOWN_EVT = threading.Event()


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{{ts}}] {{msg}}", flush=True)


def run_cmd(cmd, env=None):
    return subprocess.run(cmd, capture_output=True, text=True, env=env)


def _extract_tar(archive: Path, dest_dir: Path) -> None:
    with tarfile.open(archive, "r:gz") as tf:
        try:
            tf.extractall(dest_dir, filter="data")
        except TypeError:
            tf.extractall(dest_dir)


def http_headers():
    h = {{"User-Agent": "QwenColab/1.0"}}
    if CFG.get("hf_token"):
        h["Authorization"] = f"Bearer {{CFG['hf_token']}}"
    return h


def download_parallel_file(url: str, dest: Path, label: str, workers: int = 8, headers=None, report_progress: bool = False):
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
        log(f"复用已缓存 {{label}}: {{dest.name}}")
        return dest

    part = dest.with_suffix(dest.suffix + ".part")
    if not supports_range or total <= 8 * 1024 * 1024 or workers <= 1:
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
        log(f"{{label}} 下载完成 ({{done/1e6:.1f}} MB, {{done/1e6/dt:.1f}} MB/s, {{dt:.1f}}s)")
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
        while not stop_rep.wait(3.0):
            with lock:
                done = progress["bytes"]
            dt = max(time.time() - t0, 0.01)
            speed = done / 1e6 / dt
            pct = (done / total) * 100.0
            eta = (total - done) / max(done / dt, 1.0)
            log(f"{{label}}: {{pct:5.1f}}% | {{done/1e9:5.2f}}/{{total/1e9:.2f}} GB | {{speed:6.1f}} MB/s | ETA {{eta:4.0f}}s")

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
                    raise RuntimeError(f"{{label}} 分片 {{start}}-{{end}} 失败: {{e}}")
                try:
                    rm = urllib.request.Request(url, headers={{**hdrs, "Range": "bytes=0-0"}})
                    with urllib.request.urlopen(rm, timeout=20) as rr:
                        url_box["url"] = rr.geturl()
                except Exception:
                    pass
                time.sleep(1.0 * (attempt + 1))

    if report_progress:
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


def prepare_llama_server():
    BIN_DIR.mkdir(parents=True, exist_ok=True)
    archive = WORK_DIR / f"llama-{{CFG['llama_tag']}}.tar.gz"
    log(f"Downloading prebuilt llama.cpp CUDA ({{CFG['llama_tag']}})...")
    download_parallel_file(CFG["llama_bin_url"], archive, "llama-server CUDA", workers=8)
    _extract_tar(archive, BIN_DIR)
    archive.unlink(missing_ok=True)
    server_bin = next((p for p in BIN_DIR.rglob("llama-server") if p.is_file()), None)
    if not server_bin:
        raise RuntimeError("llama-server binary not found after extraction")
    os.chmod(server_bin, 0o755)

    server_dir = server_bin.parent
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = build_ld_library_path(server_dir)
    probe = run_cmd([str(server_bin), "--list-devices"], env=env)
    if probe.returncode != 0 or "CUDA" not in (probe.stdout + probe.stderr):
        log("Fetching CUDA runtime (cudart)...")
        cudart_archive = WORK_DIR / f"cudart-{{CFG['llama_tag']}}.tar.gz"
        download_parallel_file(CFG["llama_cudart_url"], cudart_archive, "CUDA cudart", workers=8)
        _extract_tar(cudart_archive, server_dir)
        cudart_archive.unlink(missing_ok=True)
        for so_file in server_dir.rglob("*.so*"):
            if so_file.parent != server_dir and so_file.is_file():
                target = server_dir / so_file.name
                if not target.exists():
                    shutil.copy2(so_file, target)
        probe = run_cmd([str(server_bin), "--list-devices"], env=env)
        if probe.returncode != 0:
            raise RuntimeError(f"llama-server probe failed: {{probe.stderr.strip()}}")
    devs = " | ".join(l.strip() for l in (probe.stdout + "\\n" + probe.stderr).splitlines() if "CUDA" in l)
    log(f"llama-server ready: {{devs}}")
    return server_bin, env


def prepare_cloudflared():
    log("Downloading cloudflared tunnel client...")
    download_parallel_file(CFG["cloudflared_url"], CF_BIN, "cloudflared", workers=4)
    os.chmod(CF_BIN, 0o755)
    return CF_BIN


def start_control_router():
    token = CFG["control_token"]

    class RouterHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format, *args):
            return

        def _handle(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/__qwencolab/shutdown" and self.command == "POST":
                if self.headers.get("X-Control-Token") != token:
                    self.send_response(403)
                    self.end_headers()
                    return
                body = b'{{"status":"shutting_down"}}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
                SHUTDOWN_EVT.set()
                return

            if parsed.path == "/__qwencolab/logs" and self.command == "GET":
                if self.headers.get("X-Control-Token") != token:
                    self.send_response(403)
                    self.end_headers()
                    return
                qs = urllib.parse.parse_qs(parsed.query)
                n = int(qs.get("lines", ["35"])[0])
                txt = "\\n".join(LOG_PATH.read_text(errors="replace").splitlines()[-n:]) if LOG_PATH.exists() else ""
                data = txt.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(data)
                self.wfile.flush()
                return

            clen = int(self.headers.get("Content-Length") or 0)
            req_body = self.rfile.read(clen) if clen > 0 else None
            fwd = {{}}
            for k, v in self.headers.items():
                if k.lower() in ("host", "content-length", "connection", "transfer-encoding", "accept-encoding"):
                    continue
                fwd[k] = v
            fwd["Host"] = f"127.0.0.1:{{LLAMA_PORT}}"
            fwd["Connection"] = "close"
            if req_body is not None:
                fwd["Content-Length"] = str(len(req_body))

            conn = http.client.HTTPConnection("127.0.0.1", LLAMA_PORT, timeout=600)
            try:
                conn.request(self.command, self.path, body=req_body, headers=fwd)
                resp = conn.getresponse()
                self.send_response(resp.status, resp.reason)
                is_chunked = False
                ctype = ""
                for hk, hv in resp.getheaders():
                    hkl = hk.lower()
                    if hkl == "content-type":
                        ctype = hv.lower()
                    if hkl in ("connection", "keep-alive", "te", "trailers", "upgrade"):
                        continue
                    if hkl == "transfer-encoding" and "chunked" in hv.lower():
                        is_chunked = True
                        continue
                    self.send_header(hk, hv)
                if is_chunked or "text/event-stream" in ctype:
                    self.send_header("Transfer-Encoding", "chunked")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    while True:
                        chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(f"{{len(chunk):x}}\\r\\n".encode("ascii"))
                        self.wfile.write(chunk)
                        self.wfile.write(b"\\r\\n")
                        self.wfile.flush()
                    self.wfile.write(b"0\\r\\n\\r\\n")
                    self.wfile.flush()
                else:
                    data = resp.read()
                    if "content-length" not in {{k.lower() for k, _ in resp.getheaders()}}:
                        self.send_header("Content-Length", str(len(data)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    if data:
                        self.wfile.write(data)
                        self.wfile.flush()
            except Exception as e:
                err = json.dumps({{"error": {{"message": str(e)}}}}).encode("utf-8")
                self.send_response(502)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(err)
                self.wfile.flush()
            finally:
                conn.close()

        def do_GET(self): self._handle()
        def do_POST(self): self._handle()
        def do_OPTIONS(self): self._handle()
        def do_DELETE(self): self._handle()

    class ReuseServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = ReuseServer(("127.0.0.1", ROUTER_PORT), RouterHandler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def find_nvidia_smi():
    for candidate in (shutil.which("nvidia-smi"), "/usr/bin/nvidia-smi", "/usr/local/nvidia/bin/nvidia-smi"):
        if candidate and os.path.isfile(candidate):
            return candidate
    return None


def main():
    t0 = time.time()
    nvsmi = find_nvidia_smi()
    has_nv_dev = any(Path("/dev").glob("nvidia[0-9]*"))
    if not nvsmi and not has_nv_dev:
        msg = (
            "Kaggle 分配了纯 CPU 容器（无 nvidia-smi 且无 /dev/nvidia* GPU 设备）。"
            "请登录 https://www.kaggle.com/settings 确认该账号已完成【手机号验证 (Phone Verification)】，"
            "否则 Kaggle 会静默降级为 CPU 并禁用联网！"
        )
        print("QWENCOLAB_ERROR=" + msg, flush=True)
        raise RuntimeError(msg)
    if nvsmi:
        gpu_info = run_cmd([nvsmi, "--query-gpu=name,memory.total", "--format=csv,noheader"]).stdout.strip()
        log("Kaggle GPU 硬件:\\n" + gpu_info)
    else:
        log("检测到 /dev/nvidia* 设备，继续启动 CUDA 引擎...")

    # Parallel 3-way download: llama-server + 16-thread GGUF model (+ extra shards) + cloudflared
    model_dest = MODEL_DIR / CFG["model_filename"]
    def _download_model_and_shards():
        hdrs = http_headers()
        main_p = download_parallel_file(
            CFG["model_url"],
            model_dest,
            CFG["model_filename"],
            16,
            hdrs,
            True,
        )
        for ef_url, ef_name in (CFG.get("extra_downloads") or []):
            download_parallel_file(ef_url, MODEL_DIR / ef_name, ef_name, 16, hdrs, True)
        if CFG.get("draft_url") and CFG.get("draft_filename"):
            download_parallel_file(CFG["draft_url"], MODEL_DIR / CFG["draft_filename"], f"Draft ({{CFG['draft_filename']}})", 12, hdrs, True)
        if CFG.get("lora_url") and CFG.get("lora_filename"):
            download_parallel_file(CFG["lora_url"], MODEL_DIR / CFG["lora_filename"], f"LoRA ({{CFG['lora_filename']}})", 4, hdrs, False)
        return main_p

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        f_bin = pool.submit(prepare_llama_server)
        f_mod = pool.submit(_download_model_and_shards)
        f_cf = pool.submit(prepare_cloudflared)
        server_bin, env = f_bin.result()
        model_path = f_mod.result()
        cf_bin = f_cf.result()

    is_qwen4 = bool(CFG.get("is_qwen4")) or ("qwen4" in CFG["model_filename"].lower()) or ("qwen4" in CFG["model_url"].lower())
    is_muse = bool(CFG.get("is_muse_glimmer")) or ("muse-glimmer" in CFG["model_filename"].lower()) or ("muse-glimmer" in CFG["model_url"].lower())
    help_text = run_cmd([str(server_bin), "--help"], env=env).stdout
    cmd = [
        str(server_bin),
        "-m", str(model_path),
        "--alias", CFG["model_alias"],
        "--host", "127.0.0.1",
        "--port", str(LLAMA_PORT),
        "-ngl", "99",
        "-c", str(CFG["ctx_size"]),
        "-np", "1",
        "-b", "2048",
        "-ub", "512",
        "--jinja",
        "--temp", "1.0" if is_muse else ("0.7" if is_qwen4 else "0.6"),
        "--top-p", "0.95",
        "--top-k", "64" if is_muse else "20",
        "--min-p", "0.0",
    ]
    if CFG.get("api_key"):
        cmd += ["--api-key", CFG["api_key"]]
    if "--flash-attn" in help_text or "-fa" in help_text:
        cmd += ["-fa", "on"]
    if "--split-mode" in help_text:
        cmd += ["--split-mode", "layer"]
    # Keep default mmap for Qwen4 (20.5B PLE table) and Muse-Glimmer.
    if is_qwen4:
        if "-ot" in help_text or "--override-tensor" in help_text:
            cmd += ["-ot", "per_layer_token_embd=CPU"]
    elif (not is_muse) and "--no-mmap" in help_text:
        cmd += ["--no-mmap"]
    if "--cache-type-k" in help_text and CFG.get("kv_cache_type"):
        cmd += ["--cache-type-k", CFG["kv_cache_type"], "--cache-type-v", CFG["kv_cache_type"]]
    if "--fit" in help_text:
        cmd += ["--fit", "on"]
    if "--reasoning-budget" in help_text:
        cmd += ["--reasoning-budget", "1536"]
        if "--reasoning-budget-message" in help_text:
            cmd += ["--reasoning-budget-message", "Thinking budget reached. Provide the concise answer or tool call now."]
    lora_path = (MODEL_DIR / CFG["lora_filename"]) if CFG.get("lora_filename") else None
    if lora_path and lora_path.exists() and "--lora" in help_text:
        cmd += ["--lora", str(lora_path)]
    draft_path = (MODEL_DIR / CFG["draft_filename"]) if CFG.get("draft_filename") else None
    use_mtp = bool(CFG.get("has_mtp")) or ("mtp" in CFG["model_filename"].lower()) or ("mtp" in CFG["model_url"].lower())
    if draft_path and draft_path.exists() and ("--spec-type" in help_text) and ("-md" in help_text or "--model-draft" in help_text):
        cmd += ["-md", str(draft_path)]
        if "-ngld" in help_text or "--n-gpu-layers-draft" in help_text:
            cmd += ["-ngld", "99"]
        cmd += ["--spec-type", "draft-dflash"]
        draft_n = str(int(CFG.get("draft_n_max") or 8))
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

    log("Starting llama-server (loading weights into dual-GPU VRAM, ~1-2 min)...")
    log_f = open(LOG_PATH, "w", encoding="utf-8")
    llama_proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)

    # Wait for llama-server /health with periodic progress heartbeat
    t_load = time.time()
    last_beat = t_load
    deadline = t_load + 300
    while time.time() < deadline:
        if llama_proc.poll() is not None:
            tail = LOG_PATH.read_text(errors="replace")[-2000:]
            raise RuntimeError(f"llama-server exited (code={{llama_proc.returncode}}):\\n{{tail}}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{{LLAMA_PORT}}/health", timeout=3) as r:
                if r.status == 200:
                    log(f"llama-server VRAM loaded! (load {{time.time()-t_load:.1f}}s, total {{time.time()-t0:.1f}}s)")
                    break
        except Exception:
            pass
        if time.time() - last_beat >= 15:
            last_beat = time.time()
            log(f"Still loading model into GPU VRAM... ({{time.time()-t_load:.0f}}s elapsed)")
        time.sleep(1.5)
    else:
        raise RuntimeError("Timed out waiting for llama-server /health")

    router = start_control_router()
    log("Starting Cloudflare encrypted tunnel...")
    cf_proc = subprocess.Popen(
        [str(cf_bin), "tunnel", "--url", f"http://127.0.0.1:{{ROUTER_PORT}}", "--no-autoupdate"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    tunnel_url = None
    registered = False
    url_re = re.compile(r"https://[a-zA-Z0-9-]+\\.trycloudflare\\.com")
    assert cf_proc.stdout is not None
    t_cf = time.time()
    while time.time() - t_cf < 60:
        line = cf_proc.stdout.readline()
        if not line:
            if cf_proc.poll() is not None:
                break
            time.sleep(0.2)
            continue
        if not tunnel_url:
            m = url_re.search(line)
            if m:
                tunnel_url = m.group(0)
        if "Registered tunnel connection" in line:
            registered = True
            if tunnel_url:
                break

    if not tunnel_url:
        raise RuntimeError("未能获取 Cloudflare Tunnel URL")
    if not registered:
        time.sleep(4.0)
    else:
        time.sleep(2.0)

    if nvsmi:
        vram = run_cmd([nvsmi, "--query-gpu=index,memory.used,memory.total", "--format=csv,noheader"]).stdout.strip()
        log("VRAM usage: " + " | ".join(vram.splitlines()))
    print(f"QWENCOLAB_TUNNEL_URL={{tunnel_url}}", flush=True)
    log(f"Kaggle API ready! Total cold start {{time.time()-t0:.1f}}s (press 's' locally to release GPU).")

    # Keep alive until remote shutdown or max_hours ceiling
    max_sec = float(CFG.get("max_hours", 11.5)) * 3600.0
    start_serve = time.time()
    try:
        while not SHUTDOWN_EVT.wait(5.0):
            if llama_proc.poll() is not None:
                log("llama-server 进程退出，结束 Kaggle 任务。")
                break
            if time.time() - start_serve >= max_sec:
                log("达到安全运行时长上限，自动释放 Kaggle GPU。")
                break
    finally:
        log("收到关机信号，正在清理进程并释放 Kaggle GPU...")
        for p in (cf_proc, llama_proc):
            try:
                p.terminate()
                p.wait(timeout=5)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
        try:
            router.shutdown()
        except Exception:
            pass
        log("Kaggle GPU 已安全释放。")


if __name__ == "__main__":
    main()
'''


def deploy_and_wait_kaggle_kernel(
    username: str,
    deploy_cfg: KaggleDeployConfig,
    gpu_machine_shape: str = "NvidiaTeslaT4",
    on_line: Optional[Callable[[str], None]] = None,
) -> Tuple[str, str]:
    """Push Kaggle GPU kernel, stream live logs, and return (kernel_ref, tunnel_url)."""
    api = build_authenticated_kaggle_api(username)
    kernel_ref = f"{username}/{KAGGLE_KERNEL_SLUG}"
    script_src = render_kaggle_kernel_script(deploy_cfg)

    with tempfile.TemporaryDirectory(prefix="qwencolab_kaggle_") as tmpdir:
        tmp_path = Path(tmpdir)
        (tmp_path / "run_qwen38.py").write_text(script_src, encoding="utf-8")
        meta = {
            "id": kernel_ref,
            "title": KAGGLE_KERNEL_TITLE,
            "code_file": "run_qwen38.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": True,
            "enable_tpu": False,
            "enable_internet": True,
            "machine_shape": gpu_machine_shape,
            "dataset_sources": [],
            "competition_sources": [],
            "kernel_sources": [],
            "model_sources": [],
        }
        (tmp_path / "kernel-metadata.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        resp = api.kernels_push(str(tmp_path), acc=gpu_machine_shape)
        if getattr(resp, "error", None):
            err_txt = str(resp.error)
            if "Maximum batch GPU session count" in err_txt:
                raise RuntimeError(
                    f"Kaggle 并发 GPU 任务数已满 (上限 2 个): {err_txt}\n"
                    f"请打开 https://www.kaggle.com/code/{kernel_ref} 或网页左下角 Active Events 停掉旧任务后再试。"
                )
            raise RuntimeError(f"Kaggle 推送内核失败: {err_txt}")
        # Persist control_token immediately so even if user hits Ctrl+C during QUEUED, we can still attach/stop later
        save_active_kaggle_session(
            KaggleActiveSession(
                username=username,
                kernel_ref=kernel_ref,
                tunnel_url="",
                control_token=deploy_cfg.control_token,
                model_alias=deploy_cfg.model_alias,
                model_name=deploy_cfg.model_filename,
                ctx_size=deploy_cfg.ctx_size,
                api_key=deploy_cfg.api_key,
                started_at=time.time(),
            )
        )
        if on_line:
            ver = getattr(resp, "version_number", "")
            url = getattr(resp, "url", f"https://www.kaggle.com/code/{kernel_ref}")
            on_line(f"已提交 Kaggle GPU 任务 (v{ver}): {url}")

    # Wait briefly for kernel to transition out of QUEUED into RUNNING
    if on_line:
        on_line("等待 Kaggle 分配双卡 T4 容器并建立实时日志流...")

    tunnel_url: Optional[str] = None
    remote_error: Optional[str] = None
    url_re = re.compile(r"QWENCOLAB_TUNNEL_URL=(https://[a-zA-Z0-9-]+\.trycloudflare\.com)")
    seen_lines = 0
    t_push = time.time()
    last_queue_beat = 0.0
    deadline = t_push + 600  # 10 minutes max for queue + download + GPU load

    while time.time() < deadline and not tunnel_url:
        try:
            st = api.kernels_status(kernel_ref)
            st_str = str(getattr(st, "status", st)).upper()
            fail_msg = getattr(st, "failure_message", "") or ""
            if "ERROR" in st_str or "CANCEL" in st_str:
                detail = remote_error or fail_msg or "请前往 Kaggle 网页查看详细日志"
                raise RuntimeError(f"Kaggle 内核运行失败 ({st_str}): {detail}")
            if "QUEUED" in st_str:
                now = time.time()
                if on_line and (now - last_queue_beat >= 15.0):
                    last_queue_beat = now
                    elapsed = int(now - t_push)
                    hint = (
                        "（提示：若长时间排队，请检查 kaggle.com 右下角 Active Events 是否有旧 GPU 任务未关，或换另一个账号/改用 Colab）"
                        if elapsed >= 60
                        else ""
                    )
                    on_line(f"[QUEUED] Kaggle 正在排队分配双卡 T4... 已等待 {elapsed}s{hint}")
                time.sleep(5.0)
                continue
        except RuntimeError:
            raise
        except Exception:
            pass

        # Attach to official Kaggle SSE log stream!
        try:
            for ev in api.kernels_logs_stream(kernel_ref):
                data = ev.get("data", "") if isinstance(ev, dict) else str(ev)
                if not data:
                    continue
                for line in data.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    seen_lines += 1
                    try:
                        line = line.encode("latin-1").decode("utf-8")
                    except Exception:
                        pass
                    if "QWENCOLAB_ERROR=" in line:
                        remote_error = line.split("QWENCOLAB_ERROR=", 1)[1].strip()
                    m = url_re.search(line)
                    if m:
                        tunnel_url = m.group(1)
                        break
                    if on_line and (
                        line.startswith("[")
                        or "QWENCOLAB_ERROR=" in line
                        or "Traceback" in line
                        or "Error" in line
                    ):
                        on_line(line)
                if tunnel_url:
                    break
        except Exception as exc:
            if on_line and seen_lines == 0 and (time.time() - t_push) > 15:
                on_line(f"日志流重连中 ({str(exc)[:90]})...")
            time.sleep(4.0)

        if not tunnel_url:
            # Check if kernel already terminated
            try:
                st = api.kernels_status(kernel_ref)
                st_str = str(getattr(st, "status", st)).upper()
                if "COMPLETE" in st_str or "ERROR" in st_str or "CANCEL" in st_str:
                    fail_msg = getattr(st, "failure_message", "") or ""
                    detail = remote_error or fail_msg or "请前往 Kaggle 网页查看详细日志"
                    raise RuntimeError(f"Kaggle 内核已结束 ({st_str}): {detail}")
            except RuntimeError:
                raise
            except Exception:
                pass
            time.sleep(3.0)

    if not tunnel_url:
        raise RuntimeError("等待 Kaggle 启动超时（未收到隧道 URL）。")

    # Persist discovered tunnel_url immediately (keeping control_token) before health wait
    save_active_kaggle_session(
        KaggleActiveSession(
            username=username,
            kernel_ref=kernel_ref,
            tunnel_url=tunnel_url,
            control_token=deploy_cfg.control_token,
            model_alias=deploy_cfg.model_alias,
            model_name=deploy_cfg.model_filename,
            ctx_size=deploy_cfg.ctx_size,
            api_key=deploy_cfg.api_key,
            started_at=time.time(),
        )
    )

    # Wait briefly before first DNS lookup so macOS mDNSResponder doesn't negative-cache NXDOMAIN
    if on_line:
        on_line(f"收到隧道地址 {tunnel_url}，等待 Cloudflare DNS/TLS 生效（约 5–15s）...")
    time.sleep(5.0)
    t_wait = time.time()
    while time.time() - t_wait < 90:
        if check_kaggle_tunnel_health(tunnel_url, timeout=5.0):
            return kernel_ref, tunnel_url
        time.sleep(3.0)

    raise RuntimeError(f"隧道 {tunnel_url} 健康检查超时，请稍后重试秒连。")


class KaggleProxyController:
    """Exposes a Kaggle Cloudflare tunnel locally through `LocalCodexProxy` on 127.0.0.1:<port>."""

    def __init__(self, local_port: int, tunnel_url: str, speed_mode: str = "fast") -> None:
        self.local_port = local_port
        self.tunnel_url = tunnel_url
        self._proxy = LocalCodexProxy(listen_port=local_port, upstream_url=tunnel_url, speed_mode=speed_mode)
        self.connected = False
        self.reconnect_count = 0

    @property
    def speed_mode(self) -> str:
        return self._proxy.speed_mode

    def set_speed_mode(self, mode: str) -> None:
        self._proxy.set_speed_mode(mode)

    def start(self) -> bool:
        self._proxy.start()
        self.connected = check_kaggle_tunnel_health(self.tunnel_url, timeout=6.0)
        return self.connected

    def stop(self) -> None:
        self.connected = False
        self._proxy.stop()
