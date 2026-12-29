"""Modal.com serverless GPU Hub backend — #1 priority zero-queue compute platform for QwenColab.

Features:
- Zero queue, cold start in seconds (with per-second billing & $30/mo free Starter credits)
- Persistent `modal.Volume` caching for LLM GGUF weights, llama-server binaries, ComfyUI/Sulphur 3, and VoxCPM2 HF cache
- Native Modal TLS encrypted tunnels (`encrypted_ports`) for Hub Control + LLM + ComfyUI + VoxCPM2 (no cloudflared or SSH tunnel)
- Exact-second termination (`Sandbox.terminate()`) + `idle_timeout` safety net + `max_hours` ceiling to protect credits
"""

from __future__ import annotations

import importlib.util
import json
import os
import secrets
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from qwencolab_app._util import write_private_json as _write_private_json
from qwencolab_app.gpu_hub import (
    HUB_REMOTE_COMFY_PORT,
    HUB_REMOTE_CTRL_PORT,
    HUB_REMOTE_LLM_PORT,
    HUB_REMOTE_VOXCPM_PORT,
    HubClient,
    render_hub_remote_script,
)
from qwencolab_app.models import GpuProfile


MODAL_APP_NAME = "qwencolab-gpu-hub"
MODAL_VOLUME_NAME = "qwencolab-hub-cache"
MODAL_CACHE_MOUNT = "/cache/qwencolab"
MODAL_CONFIG_DIR = Path.home() / ".config" / "qwencolab" / "modal"
MODAL_SESSION_PATH = MODAL_CONFIG_DIR / "active_hub_session.json"
MODAL_TOML_PATH = Path.home() / ".modal.toml"
MODAL_MONTHLY_FREE_USD = 30.0

# Curated Modal GPU lineup (exact Modal SDK GPU strings verified against modal 1.7.1)
MODAL_GPU_PROFILES: List[GpuProfile] = [
    GpuProfile(
        key="A10",
        label="Modal A10 (24 GB VRAM · 日常主力)",
        vram_gb=24,
        default_ctx=131072,
        recommended_model_key="muse-glimmer-15-ac-iq4xs",
        tier_note="★ 最推荐 · 600 GB/s 带宽是 L4 的 2 倍且现货秒开，跑 Muse-Glimmer-1.5 + DFlash-2 极佳",
    ),
    GpuProfile(
        key="L40S",
        label="Modal L40S (48 GB VRAM · 全能甜点)",
        vram_gb=48,
        default_ctx=131072,
        recommended_model_key="muse-glimmer-15-ac-q6k",
        tier_note="★ 48G 甜点 · Muse-Glimmer-1.5 Q6_K + DFlash-2 满血飞速 / Qwen4 Q4_K_M / Sulphur 3 视频",
    ),
    GpuProfile(
        key="L4",
        label="Modal L4 (24 GB VRAM · 省额度备选)",
        vram_gb=24,
        default_ctx=131072,
        recommended_model_key="muse-glimmer-15-ac-iq4xs",
        tier_note="300 GB/s 带宽约为 A10 一半，单价更低但高峰期易缺货（Muse-Glimmer-1.5 / Qwen4 备选）",
    ),
    GpuProfile(
        key="A100-40GB",
        label="Modal A100-40GB (40 GB VRAM)",
        vram_gb=40,
        default_ctx=131072,
        recommended_model_key="muse-glimmer-15-ac-q6k",
        tier_note="1.5 TB/s 高带宽 · Muse-Glimmer Q6_K / Qwen4 飙 140-200 t/s",
    ),
    GpuProfile(
        key="A100-80GB",
        label="Modal A100-80GB (80 GB VRAM · 旗舰)",
        vram_gb=80,
        default_ctx=131072,
        recommended_model_key="muse-glimmer-15-ac-q6k",
        tier_note="80G 大显存全塞 Muse-Glimmer Q6_K / Qwen4 Q6_K + 满血视频",
    ),
    GpuProfile(
        key="RTX-PRO-6000",
        label="Modal RTX PRO 6000 (96 GB VRAM · 顶配)",
        vram_gb=96,
        default_ctx=131072,
        recommended_model_key="muse-glimmer-15-ac-q6k",
        tier_note="96G 超大显存旗舰 · 全塞 Muse-Glimmer Q6_K / Qwen4 Q6_K + 256K 无压力",
    ),
    GpuProfile(
        key="H100",
        label="Modal H100 (80 GB VRAM · 极速)",
        vram_gb=80,
        default_ctx=131072,
        recommended_model_key="muse-glimmer-15-ac-q6k",
        tier_note="3.35 TB/s 顶级带宽 · 极致低延迟推理与重度视频生成",
    ),
    GpuProfile(
        key="T4",
        label="Modal T4 (16 GB VRAM · 极省额度)",
        vram_gb=16,
        default_ctx=16384,
        recommended_model_key="rvn-iq3m",
        tier_note="最便宜 · VoxCPM2 语音克隆首选（单卡 16G 仅够旧 27B IQ3_M）",
    ),
]

# Approximate on-demand base hourly rates (USD/hr, per-second billed; verify on modal.com/pricing)
MODAL_GPU_PRICES_USD_HR: Dict[str, float] = {
    "T4": 0.59,
    "L4": 0.80,
    "A10": 0.99,
    "L40S": 1.95,
    "A100-40GB": 2.10,
    "A100-80GB": 2.50,
    "RTX-PRO-6000": 3.03,
    "H100": 3.95,
}


@dataclass
class ModalProfileInfo:
    name: str
    active: bool = False
    has_token: bool = False


@dataclass
class ModalHubSession:
    profile: str
    sandbox_id: str
    app_name: str
    gpu_key: str
    gpu_label: str
    ctrl_url: str
    llm_url: str
    comfy_url: str
    voxcpm_url: str
    control_token: str
    dashboard_url: str
    started_at: float
    max_hours: float = 4.0


def get_modal_gpu_profile(gpu_key: str) -> GpuProfile:
    key_up = gpu_key.upper()
    for p in MODAL_GPU_PROFILES:
        if p.key.upper() == key_up:
            return p
    return MODAL_GPU_PROFILES[0]


def is_modal_installed() -> bool:
    return importlib.util.find_spec("modal") is not None


def _parse_modal_toml_profiles() -> List[ModalProfileInfo]:
    """Parse ~/.modal.toml safely without exposing token values."""
    if not MODAL_TOML_PATH.is_file():
        return []
    try:
        text = MODAL_TOML_PATH.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []

    profiles: List[ModalProfileInfo] = []
    cur_name: Optional[str] = None
    cur_active = False
    cur_has_id = False
    cur_has_secret = False

    def _flush() -> None:
        if cur_name:
            profiles.append(
                ModalProfileInfo(
                    name=cur_name,
                    active=cur_active,
                    has_token=(cur_has_id and cur_has_secret),
                )
            )

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            _flush()
            cur_name = line[1:-1].strip().strip('"').strip("'")
            cur_active = False
            cur_has_id = False
            cur_has_secret = False
            continue
        if cur_name and "=" in line:
            k, v = line.split("=", 1)
            key = k.strip()
            val = v.strip().strip('"').strip("'")
            if key == "active" and val.lower() == "true":
                cur_active = True
            elif key == "token_id" and val:
                cur_has_id = True
            elif key == "token_secret" and val:
                cur_has_secret = True
    _flush()
    return profiles


def list_modal_profiles() -> List[ModalProfileInfo]:
    return _parse_modal_toml_profiles()


def get_active_modal_profile() -> str:
    env_p = os.environ.get("MODAL_PROFILE", "").strip()
    if env_p:
        return env_p
    profiles = _parse_modal_toml_profiles()
    for p in profiles:
        if p.active and p.has_token:
            return p.name
    for p in profiles:
        if p.has_token:
            return p.name
    return ""


def is_modal_authenticated() -> bool:
    if os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET"):
        return True
    return any(p.has_token for p in _parse_modal_toml_profiles())


def setup_modal_oauth(profile: str = "") -> Tuple[bool, str]:
    """Launch official `modal setup` browser authorization flow interactively."""
    if not is_modal_installed():
        return False, "本机未安装 modal SDK，请先运行: pip install modal"
    cmd = [sys.executable, "-m", "modal", "setup"]
    env = os.environ.copy()
    if profile:
        env["MODAL_PROFILE"] = profile
    try:
        res = subprocess.run(cmd, env=env)
        if res.returncode == 0 and is_modal_authenticated():
            return True, get_active_modal_profile() or "default"
        return False, f"modal setup 退出码 {res.returncode}"
    except Exception as exc:
        return False, str(exc)


def setup_modal_token(token_id: str, token_secret: str, profile: str = "") -> Tuple[bool, str]:
    """Save and verify Modal API token via `modal token set` (never prints secrets)."""
    if not is_modal_installed():
        return False, "本机未安装 modal SDK，请先运行: pip install modal"
    cmd = [
        sys.executable,
        "-m",
        "modal",
        "token",
        "set",
        "--token-id",
        token_id.strip(),
        "--token-secret",
        token_secret.strip(),
        "--verify",
        "--activate",
    ]
    if profile.strip():
        cmd += ["--profile", profile.strip()]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if res.returncode == 0:
            return True, profile.strip() or get_active_modal_profile() or "default"
        err = (res.stderr or res.stdout or "").strip()
        return False, err[-300:] or f"exit={res.returncode}"
    except Exception as exc:
        return False, str(exc)


def activate_modal_profile(profile: str) -> Tuple[bool, str]:
    cmd = [sys.executable, "-m", "modal", "profile", "activate", profile]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
        if res.returncode == 0:
            return True, profile
        return False, (res.stderr or res.stdout or "").strip()[-200:]
    except Exception as exc:
        return False, str(exc)


def save_active_modal_hub_session(sess: ModalHubSession) -> None:
    _write_private_json(MODAL_SESSION_PATH, asdict(sess))


def load_active_modal_hub_session() -> Optional[ModalHubSession]:
    if not MODAL_SESSION_PATH.is_file():
        return None
    try:
        data = json.loads(MODAL_SESSION_PATH.read_text(encoding="utf-8"))
        return ModalHubSession(**data)
    except Exception:
        return None


def clear_active_modal_hub_session() -> None:
    if MODAL_SESSION_PATH.exists():
        try:
            MODAL_SESSION_PATH.unlink()
        except OSError:
            pass


def _modal_client_for_profile(profile: str = "") -> Any:
    import modal

    if profile:
        os.environ["MODAL_PROFILE"] = profile
    return modal.Client.from_env()


def build_modal_hub_image() -> Any:
    """CUDA 12.8 runtime + Python 3.11 + pre-baked PyTorch cu128 (cached once per workspace)."""
    import modal

    return (
        modal.Image.from_registry("nvidia/cuda:12.8.0-runtime-ubuntu24.04", add_python="3.11")
        .apt_install(
            "git",
            "curl",
            "ca-certificates",
            "ffmpeg",
            "libsndfile1",
            "libgl1",
            "libglib2.0-0",
            "libgomp1",
        )
        .pip_install(
            "torch",
            "torchvision",
            "torchaudio",
            extra_index_url="https://download.pytorch.org/whl/cu128",
        )
        .pip_install("huggingface-hub", "requests", "packaging")
        .entrypoint([])
    )


def _format_modal_sandbox_error(exc: Exception) -> str:
    msg = str(exc)
    low = msg.lower()
    if "insufficient capacity" in low or "resourceexhausted" in low:
        return (
            f"Modal 当前所选 GPU 暂时无库存/容量不足 ({msg[:180]})。\n"
            "建议改选其他显卡重试（例如 A10、L40S、T4 或 A100-40GB；缺货期间 $0 计费）。"
        )
    if "token" in low and ("invalid" in low or "missing" in low or "auth" in low):
        return f"Modal 登录凭证无效或已过期，请运行 ./qwencolab add-modal 重新授权 ({msg[:200]})"
    if "could not connect" in low or "connection" in low and ("timeout" in low or "refused" in low or "reset" in low):
        return (
            "连不上 Modal 服务器（网络层超时，未产生费用）。常见原因：当前节点/代理到 "
            "api.modal.com 不通或被限速。建议：换一个节点（或关代理直连）后重试；"
            "终端里先跑 curl -I https://api.modal.com 验证连通性。"
        )
    if "payment" in low or "card" in low or "billing" in low:
        return (
            "Modal 提示需要完善账单/支付方式后才能解锁每月 $30 免费额度与 GPU：\n"
            "请前往 https://modal.com/settings/billing 完成配置后重试。"
        )
    return msg


def _create_sandbox_with_timeout(
    create_kwargs: Dict[str, Any],
    *,
    gpu_label: str,
    create_timeout_sec: float = 90.0,
    on_line: Optional[Callable[[str], None]] = None,
) -> Any:
    """Call `modal.Sandbox.create()` using a daemon thread with heartbeats and hard timeout so GPU stockouts never hang."""
    import threading
    import modal

    box: Dict[str, Any] = {"sb": None, "err": None, "cancelled": False}
    done = threading.Event()

    def _run() -> None:
        try:
            sb = modal.Sandbox.create(
                "python3",
                "-u",
                "-c",
                "import signal, time; signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(SystemExit(0))); time.sleep(86400)",
                **create_kwargs,
            )
            if box["cancelled"]:
                try:
                    sb.terminate(wait=False)
                except Exception:
                    pass
                return
            box["sb"] = sb
        except Exception as exc:
            box["err"] = exc
        finally:
            done.set()

    threading.Thread(target=_run, daemon=True).start()
    t0 = time.time()
    last_beat = t0
    while True:
        elapsed = time.time() - t0
        rem = create_timeout_sec - elapsed
        if rem <= 0:
            box["cancelled"] = True
            raise TimeoutError(
                f"等待 Modal 分配 {gpu_label} 超过 {int(create_timeout_sec)}s（大概率该型号当前缺货，未产生费用）。"
                f"请改试 A10 / L40S / T4 / A100-40GB！"
            )
        if done.wait(timeout=min(5.0, rem)):
            if box["err"] is not None:
                raise box["err"]
            return box["sb"]
        if time.time() - last_beat >= 15.0:
            last_beat = time.time()
            if on_line:
                on_line(f"[modal] 等待 {gpu_label} 分配中... ({int(time.time() - t0)}s / {int(create_timeout_sec)}s)")


def probe_modal_hub_session(sess: ModalHubSession, timeout: float = 4.0) -> bool:
    """Return True if the Modal Sandbox is still running and its Hub control plane responds."""
    if not sess.ctrl_url:
        return False
    client = HubClient(sess.ctrl_url, sess.control_token)
    if client.check_health(timeout=timeout):
        return True
    if not is_modal_installed() or not is_modal_authenticated():
        return False
    try:
        import modal

        mclient = _modal_client_for_profile(sess.profile)
        sb = modal.Sandbox.from_id(sess.sandbox_id, client=mclient)
        if sb.poll() is not None:
            clear_active_modal_hub_session()
            return False
    except Exception:
        return False
    return False


def boot_modal_hub(
    gpu_key: str,
    *,
    profile: str = "",
    hf_token: str = "",
    max_hours: float = 4.0,
    idle_timeout_sec: int = 3600,
    create_timeout_sec: float = 90.0,
    on_line: Optional[Callable[[str], None]] = None,
    save_active: bool = True,
) -> ModalHubSession:
    """Spin up a zero-queue Modal GPU Hub Sandbox with persistent Volume caching and TLS tunnels."""
    if not is_modal_installed():
        raise RuntimeError("本机未安装 modal SDK，请先运行: pip install modal")
    if not is_modal_authenticated():
        raise RuntimeError("尚未登录 Modal，请运行 ./qwencolab add-modal 完成授权。")

    import modal

    active_profile = profile or get_active_modal_profile() or "default"
    gpu_prof = get_modal_gpu_profile(gpu_key)
    ram_mb = 32768 if gpu_prof.vram_gb >= 48 else 24576
    timeout_sec = max(1800, int(max_hours * 3600))

    if on_line:
        on_line(
            f"[modal] 正在连接工作区 ({active_profile})，准备挂载持久化缓存卷 {MODAL_VOLUME_NAME} ..."
        )

    def _connect_phase():
        mclient = _modal_client_for_profile(profile)
        app = modal.App.lookup(MODAL_APP_NAME, create_if_missing=True, client=mclient)
        volume = modal.Volume.from_name(MODAL_VOLUME_NAME, create_if_missing=True, client=mclient)
        image = build_modal_hub_image()
        if on_line:
            on_line(
                f"[modal] 正在构建/校验 CUDA 12.8 + PyTorch 缓存镜像（首次约 1–3 分钟，后续秒开）..."
            )
        image.build(app)
        return mclient, app, volume, image

    try:
        last_exc: Optional[Exception] = None
        for attempt in range(1, 4):
            try:
                mclient, app, volume, image = _connect_phase()
                break
            except Exception as exc:
                last_exc = exc
                low = str(exc).lower()
                if "connect" not in low and "timeout" not in low and "unavailable" not in low:
                    raise
                if attempt < 3:
                    if on_line:
                        on_line(f"[modal] 连接 Modal 失败（第 {attempt} 次），{attempt * 5} 秒后重试…")
                    time.sleep(attempt * 5)
        else:
            raise last_exc  # type: ignore[misc]

        if on_line:
            on_line(
                f"[modal] 启动 {gpu_prof.label} 沙盒（最长等待 {int(create_timeout_sec)}s，缺货立刻提示不干等）..."
            )
        sb = _create_sandbox_with_timeout(
            dict(
                app=app,
                image=image,
                gpu=gpu_prof.key,
                cpu=4.0,
                memory=ram_mb,
                volumes={MODAL_CACHE_MOUNT: volume},
                encrypted_ports=[
                    HUB_REMOTE_CTRL_PORT,
                    HUB_REMOTE_LLM_PORT,
                    HUB_REMOTE_COMFY_PORT,
                    HUB_REMOTE_VOXCPM_PORT,
                ],
                timeout=timeout_sec,
                idle_timeout=int(idle_timeout_sec),
                tags={"app": "qwencolab-hub", "gpu": gpu_prof.key},
                client=mclient,
            ),
            gpu_label=gpu_prof.key,
            create_timeout_sec=create_timeout_sec,
            on_line=on_line,
        )
    except Exception as exc:
        raise RuntimeError(_format_modal_sandbox_error(exc)) from exc

    sandbox_id = sb.object_id
    try:
        dashboard_url = ""
        try:
            dashboard_url = sb.get_dashboard_url()
        except Exception:
            pass

        if on_line:
            on_line(f"[modal] 沙盒已启动 ({sandbox_id})，正在获取 4 条原生 HTTPS 加密隧道...")
        tunnels = sb.tunnels(timeout=50)
        ctrl_url = tunnels[HUB_REMOTE_CTRL_PORT].url.rstrip("/")
        llm_url = tunnels[HUB_REMOTE_LLM_PORT].url.rstrip("/")
        comfy_url = tunnels[HUB_REMOTE_COMFY_PORT].url.rstrip("/")
        voxcpm_url = tunnels[HUB_REMOTE_VOXCPM_PORT].url.rstrip("/")

        public_urls = {
            str(HUB_REMOTE_CTRL_PORT): ctrl_url,
            str(HUB_REMOTE_LLM_PORT): llm_url,
            str(HUB_REMOTE_COMFY_PORT): comfy_url,
            str(HUB_REMOTE_VOXCPM_PORT): voxcpm_url,
        }

        control_token = secrets.token_hex(24)
        daemon_src = render_hub_remote_script(
            mode="modal",
            control_token=control_token,
            hf_token=hf_token,
            max_hours=max_hours,
            cache_dir=MODAL_CACHE_MOUNT,
            public_urls=public_urls,
        )

        # 1. Write daemon source via native Modal Sandbox filesystem API (no flaky stdin EOF pipes!)
        sb.filesystem.make_directory("/tmp/qwencolab_hub", create_parents=True)
        sb.filesystem.write_text(daemon_src, "/tmp/qwencolab_hub/hub_daemon.py")

        # 2. Write & run detached launcher, then wait for local /health inside sandbox
        launcher = (
            "import subprocess, sys, time, urllib.request\n"
            "from pathlib import Path\n"
            "d = Path('/tmp/qwencolab_hub'); d.mkdir(parents=True, exist_ok=True)\n"
            "lf = open(d / 'daemon_boot.log', 'w', encoding='utf-8')\n"
            "p = subprocess.Popen([sys.executable, str(d / 'hub_daemon.py')], stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)\n"
            "t0 = time.time()\n"
            "while time.time() - t0 < 30:\n"
            "    if p.poll() is not None:\n"
            "        print((d / 'daemon_boot.log').read_text(errors='replace')[-1500:])\n"
            "        raise SystemExit(1)\n"
            "    try:\n"
            f"        with urllib.request.urlopen('http://127.0.0.1:{HUB_REMOTE_CTRL_PORT}/health', timeout=2) as r:\n"
            "            if r.status == 200:\n"
            "                print('QWENCOLAB_MODAL_HUB_OK', flush=True)\n"
            "                raise SystemExit(0)\n"
            "    except Exception:\n"
            "        pass\n"
            "    time.sleep(0.4)\n"
            "print((d / 'daemon_boot.log').read_text(errors='replace')[-1500:])\n"
            "raise SystemExit(2)\n"
        )
        sb.filesystem.write_text(launcher, "/tmp/qwencolab_hub/launch_hub.py")
        boot_proc = sb.exec("python3", "/tmp/qwencolab_hub/launch_hub.py", timeout=45)
        boot_out = boot_proc.stdout.read()
        boot_err = boot_proc.stderr.read()
        boot_rc = boot_proc.wait()
        if boot_rc != 0 or "QWENCOLAB_MODAL_HUB_OK" not in boot_out:
            raise RuntimeError(f"Modal Hub 守护进程启动失败 (exit={boot_rc}):\n{boot_out[-1000:]}\n{boot_err[-500:]}")

        # 3. Verify external HTTPS tunnel health from host
        if on_line:
            on_line(f"[modal] 正在校验外部控制隧道 {ctrl_url} ...")
        hc = HubClient(ctrl_url, control_token)
        deadline = time.time() + 45.0
        healthy = False
        while time.time() < deadline:
            if hc.check_health(timeout=4.0):
                healthy = True
                break
            time.sleep(1.5)
        if not healthy:
            raise RuntimeError(f"Modal 外部控制隧道健康检查超时: {ctrl_url}")

        sess = ModalHubSession(
            profile=active_profile,
            sandbox_id=sandbox_id,
            app_name=MODAL_APP_NAME,
            gpu_key=gpu_prof.key,
            gpu_label=gpu_prof.label,
            ctrl_url=ctrl_url,
            llm_url=llm_url,
            comfy_url=comfy_url,
            voxcpm_url=voxcpm_url,
            control_token=control_token,
            dashboard_url=dashboard_url,
            started_at=time.time(),
            max_hours=max_hours,
        )
        if save_active:
            # Web console runs many sandboxes in parallel and tracks them in
            # its own registry; only the CLI uses the single active-session file.
            save_active_modal_hub_session(sess)
        if on_line:
            on_line(f"★ [modal] {gpu_prof.label} 底座已上线！随时 0 秒热切 LLM / 4K 生图 / Sulphur 3 视频 / VoxCPM2。")
        return sess
    except Exception:
        # Never leave a dangling billed GPU sandbox on startup failure!
        try:
            sb.terminate(wait=False)
        except Exception:
            pass
        raise


def terminate_modal_hub(sess: Optional[ModalHubSession], clear_active: bool = True) -> Tuple[bool, str]:
    """Terminate the Modal Sandbox immediately so per-second billing stops right away."""
    if not sess:
        return False, "no_session"
    if clear_active:
        clear_active_modal_hub_session()
    if not is_modal_installed() or not is_modal_authenticated():
        return False, "modal_not_ready"
    try:
        import modal

        mclient = _modal_client_for_profile(sess.profile)
        sb = modal.Sandbox.from_id(sess.sandbox_id, client=mclient)
        sb.terminate(wait=False)
        return True, sess.sandbox_id
    except Exception as exc:
        return False, str(exc)


def list_running_modal_hub_sandboxes(profile: str = "") -> List[Tuple[str, str]]:
    """Return list of (sandbox_id, gpu_tag) currently running under MODAL_APP_NAME."""
    if not is_modal_installed() or not is_modal_authenticated():
        return []
    try:
        import modal

        mclient = _modal_client_for_profile(profile)
        app = modal.App.lookup(MODAL_APP_NAME, create_if_missing=False, client=mclient)
        aid = getattr(app, "app_id", None) or getattr(app, "object_id", None)
        running: List[Tuple[str, str]] = []
        for sb in modal.Sandbox.list(app_id=aid, client=mclient):
            if sb.poll() is None:
                gpu_tag = ""
                try:
                    gpu_tag = (sb.get_tags() or {}).get("gpu", "")
                except Exception:
                    pass
                running.append((sb.object_id, gpu_tag))
        return running
    except Exception:
        return []


def stop_all_modal_sandboxes(profile: str = "") -> int:
    """Terminate active saved Modal Hub session and any orphaned Hub sandboxes."""
    stopped = 0
    seen_ids = set()
    saved = load_active_modal_hub_session()
    if saved:
        seen_ids.add(saved.sandbox_id)
        ok, _ = terminate_modal_hub(saved)
        if ok:
            stopped += 1
    if is_modal_installed() and is_modal_authenticated():
        try:
            import modal

            mclient = _modal_client_for_profile(profile)
            for sid, _ in list_running_modal_hub_sandboxes(profile):
                if sid in seen_ids:
                    continue
                try:
                    modal.Sandbox.from_id(sid, client=mclient).terminate(wait=False)
                    stopped += 1
                except Exception:
                    pass
        except Exception:
            pass
    return stopped
