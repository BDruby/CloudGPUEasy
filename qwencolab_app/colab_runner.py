"""Colab runtime orchestration and auto-reconnecting SSH port-forward supervisor."""

from __future__ import annotations

import http.client
import os
import shlex
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable, List, Optional

from qwencolab_app.accounts import (
    APP_CONFIG_DIR,
    build_colab_env,
    get_account_sessions_path,
)
from qwencolab_app.local_proxy import LocalCodexProxy, pick_ephemeral_local_port
from qwencolab_app.models import DEFAULT_REMOTE_PORT
from qwencolab_app.remote_bootstrap import RemoteDeployConfig, render_remote_bootstrap_script


SSH_KEY_PATH = APP_CONFIG_DIR / "ssh_id_ed25519"
DEFAULT_SESSION_NAME = "qwen38"


def ensure_ed25519_ssh_key() -> Path:
    """Ensure a dedicated Ed25519 key exists (Colab SSH rejects ssh-rsa keys)."""
    APP_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
    pub_path = SSH_KEY_PATH.with_suffix(".pub")
    if SSH_KEY_PATH.is_file() and pub_path.is_file():
        return SSH_KEY_PATH
    subprocess.run(
        [
            "ssh-keygen",
            "-t", "ed25519",
            "-N", "",
            "-C", "qwencolab",
            "-f", str(SSH_KEY_PATH),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    os.chmod(SSH_KEY_PATH, 0o600)
    return SSH_KEY_PATH


def colab_base_cmd(email: str) -> List[str]:
    sessions_path = get_account_sessions_path(email)
    return [
        sys.executable,
        "-m", "colab_cli.cli",
        "--auth", "adc",
        "--config", str(sessions_path),
    ]


class ColabAllocError(RuntimeError):
    """Structured error raised when Colab refuses or times out allocating a GPU."""

    def __init__(self, gpu: str, reason: str, raw_output: str = "") -> None:
        super().__init__(f"申请 Colab {gpu} 失败: {reason}")
        self.gpu = gpu
        self.reason = reason
        self.raw_output = raw_output


def run_colab_cmd(
    email: str,
    args: List[str],
    *,
    stream: bool = False,
    on_line: Optional[Callable[[str], None]] = None,
    timeout: Optional[float] = None,
    extra_env: Optional[dict] = None,
) -> subprocess.CompletedProcess:
    cmd = colab_base_cmd(email) + args
    env = build_colab_env(email)
    if extra_env:
        env.update(extra_env)
    if not stream:
        return subprocess.run(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    proc = subprocess.Popen(
        cmd,
        env=env,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    out_lines: List[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        out_lines.append(line)
        if on_line:
            on_line(line.rstrip("\r\n"))
    rc = proc.wait(timeout=timeout)
    return subprocess.CompletedProcess(cmd, rc, "".join(out_lines), "")


def _summarize_alloc_failure(gpu: str, raw_output: str) -> str:
    lower = raw_output.lower()
    if "readtimeout" in lower or "timed out" in lower:
        return (
            f"等待 Google 分配 {gpu} 超时（常见于该型号在当前地区暂无库存、或网页端显示灰色不可用）。"
        )
    if "precondition failed" in lower or "412" in lower or "too many" in lower:
        return f"分配被拒 (412)：当前账号活跃会话过多，或 {gpu} 暂时达到用量/库存上限。"
    if "rejected accelerator" in lower or "entitlement" in lower or "400" in lower:
        return f"账号无权申请 {gpu}（订阅/地区权限限制）。"
    if "401" in lower or "403" in lower:
        return "Google 授权失效或权限不足，请重新登录该账号。"
    lines = [ln.strip() for ln in raw_output.splitlines() if ln.strip() and not ln.strip().startswith(("╭", "│", "╰"))]
    return lines[-1][:200] if lines else "未知错误"


def ensure_colab_session(
    email: str,
    session_name: str,
    gpu: str,
    *,
    force_new: bool = False,
    alloc_timeout_sec: int = 120,
    on_line: Optional[Callable[[str], None]] = None,
) -> bool:
    """Ensure a Colab GPU session exists for this account. Returns True if newly created."""
    if not force_new:
        status = run_colab_cmd(email, ["status", "-s", session_name])
        if status.returncode == 0 and f"[{session_name}]" in status.stdout:
            if on_line:
                on_line(f"检测到已有活跃会话 [{session_name}]，直接复用！")
            return False

    if force_new:
        run_colab_cmd(email, ["stop", "-s", session_name])

    # Fail fast instead of waiting 4 x 120s = 8 minutes when a GPU pool is out of stock/greyed out
    alloc_env = {
        "COLAB_CLI_REQUEST_TIMEOUT": str(alloc_timeout_sec),
        "COLAB_CLI_ASSIGN_RETRIES": "0",
    }

    def _filtered_line(line: str) -> None:
        if not on_line:
            return
        # Suppress verbose Rich tracebacks from colab_cli; we show a clean summary instead
        if line.startswith("[colab]"):
            on_line(line)

    res = run_colab_cmd(
        email,
        ["new", "-s", session_name, "--gpu", gpu],
        stream=True,
        on_line=_filtered_line,
        extra_env=alloc_env,
    )
    if res.returncode != 0:
        reason = _summarize_alloc_failure(gpu, res.stdout)
        raise ColabAllocError(gpu, reason, res.stdout)
    return True


def stop_colab_session(email: str, session_name: str) -> str:
    res = run_colab_cmd(email, ["stop", "-s", session_name])
    return (res.stdout + "\n" + res.stderr).strip()


def check_remote_llama_running(email: str, session_name: str, remote_port: int = DEFAULT_REMOTE_PORT) -> Optional[dict]:
    """Quickly check if llama-server is already healthy on an existing Colab session."""
    probe_code = (
        "import json, urllib.request\n"
        "from pathlib import Path\n"
        f"url = 'http://127.0.0.1:{remote_port}/health'\n"
        "try:\n"
        "    with urllib.request.urlopen(url, timeout=3) as r:\n"
        "        ok = (r.status == 200)\n"
        "except Exception:\n"
        "    ok = False\n"
        "meta = {}\n"
        "mp = Path('/tmp/qwencolab/deploy_meta.json')\n"
        "if mp.exists():\n"
        "    try:\n"
        "        meta = json.loads(mp.read_text())\n"
        "    except Exception:\n"
        "        pass\n"
        "print('QWEN_PROBE:' + json.dumps({'ok': ok, 'meta': meta}))\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(probe_code)
        tmp = f.name
    try:
        res = run_colab_cmd(
            email,
            ["exec", "-s", session_name, "--timeout", "12", "-f", tmp],
            timeout=20,
            extra_env={"COLAB_CLI_REQUEST_TIMEOUT": "12"},
        )
    except subprocess.TimeoutExpired:
        return None
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass

    for line in res.stdout.splitlines():
        if line.startswith("QWEN_PROBE:"):
            import json
            data = json.loads(line.split("QWEN_PROBE:", 1)[1])
            if data.get("ok"):
                return data.get("meta") or {}
    return None


def deploy_model_on_colab(
    email: str,
    session_name: str,
    deploy_cfg: RemoteDeployConfig,
    on_line: Optional[Callable[[str], None]] = None,
) -> None:
    script = render_remote_bootstrap_script(deploy_cfg)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(script)
        tmp_path = f.name

    try:
        res = run_colab_cmd(
            email,
            ["exec", "-s", session_name, "--timeout", "0", "-f", tmp_path],
            stream=True,
            on_line=on_line,
        )
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass

    if res.returncode != 0 or "QWENCOLAB_READY" not in res.stdout:
        raise RuntimeError(f"远端部署未成功完成 (exit={res.returncode})，请检查上方日志。")


def fetch_remote_server_logs(email: str, session_name: str, lines: int = 35) -> str:
    code = (
        "from pathlib import Path\n"
        "p = Path('/tmp/qwencolab/llama-server.log')\n"
        "if not p.exists():\n"
        "    print('(暂无 llama-server 日志)')\n"
        "else:\n"
        f"    print('\\n'.join(p.read_text(errors='replace').splitlines()[-{int(lines)}:]))\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        tmp = f.name
    try:
        res = run_colab_cmd(
            email,
            ["exec", "-s", session_name, "--timeout", "15", "-f", tmp],
            timeout=22,
            extra_env={"COLAB_CLI_REQUEST_TIMEOUT": "15"},
        )
        return (res.stdout or res.stderr).strip()
    except subprocess.TimeoutExpired:
        return "(拉取远端日志超时，请重试)"
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def is_local_port_free(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("127.0.0.1", port))
            return True
        except OSError:
            return False


class SshTunnelSupervisor:
    """Maintains an encrypted SSH tunnel + local Codex compatibility proxy with auto-reconnect."""

    def __init__(
        self,
        email: str,
        session_name: str,
        local_port: int,
        remote_port: int = DEFAULT_REMOTE_PORT,
        speed_mode: str = "fast",
        on_event: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.email = email
        self.session_name = session_name
        self.local_port = local_port
        self.remote_port = remote_port
        self.tunnel_port = pick_ephemeral_local_port()
        self.on_event = on_event
        self.key_path = ensure_ed25519_ssh_key()
        self._proxy = LocalCodexProxy(
            listen_port=self.local_port,
            upstream_port=self.tunnel_port,
            speed_mode=speed_mode,
        )
        self._stop_evt = threading.Event()
        self._proc: Optional[subprocess.Popen] = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self.connected = False
        self.reconnect_count = 0
        self.last_error = ""

    @property
    def speed_mode(self) -> str:
        return self._proxy.speed_mode

    def set_speed_mode(self, mode: str) -> None:
        self._proxy.set_speed_mode(mode)

    def _build_ssh_cmd(self) -> List[str]:
        proxy_argv = colab_base_cmd(self.email) + [
            "ssh",
            "--proxy-mode",
            "-s", self.session_name,
            "-i", str(self.key_path),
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
            "-i", str(self.key_path),
            "-L", f"127.0.0.1:{self.tunnel_port}:127.0.0.1:{self.remote_port}",
            "root@colab-runtime",
        ]

    def _check_health(self, timeout: float = 3.0) -> bool:
        conn: Optional[http.client.HTTPConnection] = None
        try:
            conn = http.client.HTTPConnection("127.0.0.1", self.tunnel_port, timeout=timeout)
            conn.request("GET", "/health")
            resp = conn.getresponse()
            resp.read()
            return resp.status == 200
        except Exception:
            return False
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def _spawn_once(self) -> subprocess.Popen:
        env = build_colab_env(self.email)
        cmd = self._build_ssh_cmd()
        return subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )

    def _loop(self) -> None:
        while not self._stop_evt.is_set():
            proc = self._spawn_once()
            with self._lock:
                self._proc = proc

            # Wait briefly for tunnel to become healthy
            t0 = time.time()
            while not self._stop_evt.is_set() and proc.poll() is None:
                if self._check_health(timeout=2.0):
                    if not self.connected:
                        self.connected = True
                        if self.reconnect_count > 0 and self.on_event:
                            self.on_event("SSH 隧道已自动重连恢复。")
                    break
                if time.time() - t0 > 25:
                    break
                time.sleep(0.6)

            # Monitor while alive
            while not self._stop_evt.is_set() and proc.poll() is None:
                time.sleep(2.0)

            self.connected = False
            stderr_txt = ""
            if proc.stderr:
                try:
                    stderr_txt = proc.stderr.read().strip()
                except Exception:
                    pass
            if self._stop_evt.is_set():
                break

            self.reconnect_count += 1
            self.last_error = stderr_txt or f"ssh exit={proc.returncode}"
            if self.on_event:
                self.on_event(f"隧道断开 ({self.last_error[:120]})，3 秒后自动重连...")
            self._stop_evt.wait(3.0)

    def start(self, wait_ready_seconds: float = 25.0) -> bool:
        self._proxy.start()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        deadline = time.time() + wait_ready_seconds
        while time.time() < deadline:
            if self._check_health(timeout=2.0):
                self.connected = True
                return True
            time.sleep(0.5)
        self._proxy.stop()
        return False

    def stop(self) -> None:
        self._stop_evt.set()
        self._proxy.stop()
        with self._lock:
            proc = self._proc
        if proc and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
