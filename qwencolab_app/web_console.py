"""CloudGPUEasy Web Console — browser UI + multi-deployment scheduler + OpenAI gateway.

Turns the interactive terminal CLI into a local web console:

* **Multi-task parallel deployments** — every deployment is an independent GPU
  instance (its own Modal Sandbox / Kaggle kernel / Colab session) with its own
  status, logs, lifecycle and cost meter. Deployments boot concurrently in a
  thread pool; one slow Kaggle queue never blocks a Modal launch.
* **Standard API + per-deployment API key** — LLM deployments are exposed
  through one stable OpenAI-compatible gateway served by this process::

      Base URL : http://127.0.0.1:8765/v1
      API Key  : sk-cge-<per-deployment-secret>
      Model    : <model alias shown on the deployment card>

  ``POST /v1/chat/completions``, ``POST /v1/responses`` (Codex wire API) and
  ``GET /v1/models`` are routed by API key to the right cloud GPU, with the
  same payload normalization the CLI's local Codex proxy applies. Any
  OpenAI-compatible client (Codex CLI, Cursor, OpenAI SDK, LangChain, ...)
  can consume a deployment the second it turns ready — no port juggling.
* **Zero new dependencies** — stdlib ``http.server`` only. Provider backends
  (Modal / Kaggle / Colab) are imported lazily, so the console itself starts
  even on a machine where only some provider SDKs are installed.

Run it with ``./qwencolab web`` or ``python3 -m qwencolab_app.web_console``.
Add ``--demo`` to preview the whole UI + gateway with fake deployments
(no GPU, no billing) before wiring real accounts.
"""

from __future__ import annotations

import argparse
import http.client
import json
import os
import re
import secrets
import ssl
import threading
import time
import traceback
import urllib.error
import urllib.request
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import parse_qs, urlparse

from qwencolab_app.local_proxy import normalize_chat_payload, normalize_responses_payload
from qwencolab_app.models import MODEL_PRESETS, get_model_preset, resolve_latest_llama_cuda_assets

WEB_CONFIG_DIR = Path.home() / ".config" / "qwencolab" / "web"
REGISTRY_PATH = Path(os.environ.get("CGE_REGISTRY_PATH") or (WEB_CONFIG_DIR / "deployments.json"))
CLOUD_MODE = os.environ.get("CGE_CLOUD") == "1"  # console itself hosted on Modal
STATIC_DIR = Path(__file__).resolve().parent / "web_static"
DEFAULT_WEB_PORT = 8765

# Fallback catalogs used only when a provider backend cannot be imported on
# this machine (e.g. missing keyring/colab-cli). Real launches still require
# the backend; the UI stays usable for browsing and for other providers.
_FALLBACK_MODAL_GPUS = [
    ("A10", "Modal A10 (24 GB VRAM · 日常主力)", 24, 0.99, "muse-glimmer-15-ac-iq4xs"),
    ("L40S", "Modal L40S (48 GB VRAM · 全能甜点)", 48, 1.95, "muse-glimmer-15-ac-q6k"),
    ("L4", "Modal L4 (24 GB VRAM · 省额度备选)", 24, 0.80, "muse-glimmer-15-ac-iq4xs"),
    ("A100-40GB", "Modal A100-40GB (40 GB VRAM)", 40, 2.10, "muse-glimmer-15-ac-q6k"),
    ("A100-80GB", "Modal A100-80GB (80 GB VRAM · 旗舰)", 80, 2.50, "muse-glimmer-15-ac-q6k"),
    ("RTX-PRO-6000", "Modal RTX PRO 6000 (96 GB VRAM · 顶配)", 96, 3.03, "muse-glimmer-15-ac-q6k"),
    ("H100", "Modal H100 (80 GB VRAM · 极速)", 80, 3.95, "muse-glimmer-15-ac-q6k"),
    ("T4", "Modal T4 (16 GB VRAM · 极省额度)", 16, 0.59, "rvn-iq3m"),
]
_FALLBACK_COMFY = [
    ("h3-abiray-q4km", "MiniMax-H3-Image 4K 生图 (Abiray Q4_K_M)", "image", 25.4),
    ("h3-unsloth-q4km", "MiniMax-H3-Image 4K 生图 (Unsloth Q4_K_M)", "image", 26.5),
    ("h3-abiray-q3km", "MiniMax-H3-Image 4K 生图 (Abiray Q3_K_M 省显存)", "image", 22.7),
    ("sulphur3-q4km", "Sulphur 3 无审查视频+配音 (Q4_K_M + 8步Turbo)", "video", 29.2),
    ("sulphur3-q3km", "Sulphur 3 无审查视频+配音 (Q3_K_M 省显存)", "video", 26.7),
]
_FALLBACK_VOX = [
    ("voxcpm2", "VoxCPM2 官方主模型 (openbmb/VoxCPM2)", 4.62),
    ("voxcpm15", "VoxCPM 1.5 (openbmb/VoxCPM1.5 · 轻量备选)", 2.0),
]

ACTIVE_STATUSES = ("queued", "booting", "starting_app", "ready", "idle", "stopping")


def _now() -> float:
    return time.time()


def _new_id() -> str:
    return "dep_" + secrets.token_hex(5)


def _new_api_key() -> str:
    return "sk-cge-" + secrets.token_urlsafe(24)


@dataclass
class Deployment:
    id: str
    name: str
    provider: str  # modal | kaggle | colab | demo
    account: str = ""
    gpu_key: str = ""
    gpu_label: str = ""
    app: str = "llm"  # llm | comfyui | voxcpm
    preset_key: str = ""
    preset_name: str = ""
    model_alias: str = ""
    api_key: str = ""
    speed_mode: str = "balanced"
    ctx_size: int = 131072
    max_hours: float = 4.0
    status: str = "queued"  # queued|booting|starting_app|ready|idle|stopping|stopped|error|detached
    phase_message: str = ""
    error: str = ""
    created_at: float = field(default_factory=_now)
    started_at: float = 0.0
    ready_at: float = 0.0
    stopped_at: float = 0.0
    price_usd_hr: float = 0.0
    # Runtime wiring (ctrl_url / control_token are private, never sent to UI)
    ctrl_url: str = ""
    control_token: str = ""
    upstream_url: str = ""  # LLM direct endpoint root (llama-server)
    app_url: str = ""  # ComfyUI / VoxCPM web UI
    sandbox_id: str = ""
    dashboard_url: str = ""
    hub_status: Dict[str, Any] = field(default_factory=dict)
    logs: List[str] = field(default_factory=list)

    def log(self, line: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self.logs.append(f"[{ts}] {line}")
        if len(self.logs) > 400:
            self.logs = self.logs[-400:]

    def public(self, base_url: str) -> Dict[str, Any]:
        d = asdict(self)
        d.pop("ctrl_url", None)
        d.pop("control_token", None)
        d.pop("logs", None)
        elapsed = 0.0
        if self.started_at:
            end = self.stopped_at or _now()
            elapsed = max(0.0, end - self.started_at)
        d["elapsed_sec"] = int(elapsed)
        # Estimated cost starts once the deployment is ready (GPU up and
        # serving), not from apply/boot time.
        billable = 0.0
        if self.ready_at:
            billable = max(0.0, (self.stopped_at or _now()) - self.ready_at)
        d["billable_sec"] = int(billable)
        d["est_cost_usd"] = round(billable / 3600.0 * self.price_usd_hr, 4) if self.price_usd_hr else 0.0
        d["gateway_base_url"] = base_url.rstrip("/") + "/v1"
        d["direct_base_url"] = (self.upstream_url.rstrip("/") + "/v1") if self.upstream_url else ""
        return d



_CTX_STEPS = (8192, 16384, 32768, 49152, 65536, 98304, 131072, 196608, 262144)


def model_ctx_profile(preset) -> Tuple[int, float]:
    """(max_ctx, estimated KV-cache GB per 32K tokens at q8_0) for a preset."""
    if getattr(preset, "is_muse_glimmer", False):
        return 131072, 0.9
    if getattr(preset, "is_qwen4", False):
        return 131072, 1.1
    return 65536, 2.2


def recommended_ctx(gpu_vram_gb: float, preset) -> int:
    """Pick a context length that fits VRAM left after weights + overhead.

    Conservative heuristic: reserve 2 GB for runtime/fragmentation, then fit
    as much q8_0 KV cache as the remaining VRAM allows, snapped down to a
    standard step and capped at the model's sensible maximum. Users can
    always override in the UI.
    """
    max_ctx, kv_per_32k = model_ctx_profile(preset)
    headroom = gpu_vram_gb - preset.effective_vram_gb - 2.0
    if headroom <= 0:
        return 8192
    fit = int(headroom / kv_per_32k * 32768)
    fit = min(fit, max_ctx)
    snapped = 8192
    for step in _CTX_STEPS:
        if step <= fit:
            snapped = step
    return snapped


class DeploymentManager:
    """Owns all deployments, their worker threads and the on-disk registry."""

    def __init__(self, demo: bool = False, registry_path: Path = REGISTRY_PATH) -> None:
        self.demo = demo
        self.registry_path = registry_path
        self._lock = threading.RLock()
        self._deps: Dict[str, Deployment] = {}
        self._runtime: Dict[str, Any] = {}  # id -> {client, tunnel, modal_sess, ...}
        self.default_api_key: str = ""  # stable key reused by new deployments
        self._executor = ThreadPoolExecutor(max_workers=8, thread_name_prefix="cge-deploy")
        self._load_registry()
        self._poller = threading.Thread(target=self._poll_loop, daemon=True, name="cge-poller")
        self._poller.start()

    # ---------- persistence ----------
    def _save(self) -> None:
        try:
            self.registry_path.parent.mkdir(parents=True, exist_ok=True)
            try:
                os.chmod(self.registry_path.parent, 0o700)
            except OSError:
                pass
            payload = {"deployments": [asdict(d) for d in self._deps.values()],
                       "default_api_key": self.default_api_key}
            tmp = self.registry_path.with_suffix(f".tmp-{secrets.token_hex(4)}")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
            tmp.replace(self.registry_path)
            volume_name = os.environ.get("CGE_VOLUME_NAME")
            if volume_name:  # persist registry across Modal container restarts
                try:
                    import modal

                    modal.Volume.from_name(volume_name).commit()
                except Exception:
                    pass
        except Exception:
            traceback.print_exc()

    def _load_registry(self) -> None:
        if self.demo or not self.registry_path.is_file():
            return
        try:
            data = json.loads(self.registry_path.read_text(encoding="utf-8"))
        except Exception:
            return
        self.default_api_key = str(data.get("default_api_key") or "")
        reattach_ids = []
        for raw in data.get("deployments", []):
            try:
                dep = Deployment(**{k: v for k, v in raw.items() if k in Deployment.__dataclass_fields__})
            except Exception:
                continue
            if dep.status in ("queued", "booting", "starting_app", "stopping"):
                dep.status = "error"
                dep.error = "Web 控制台重启时该部署仍在启动中，已标记为中断；云端实例可能仍在运行，请到平台后台确认并释放。"
            elif dep.status in ("ready", "idle"):
                dep.status = "detached"
                dep.phase_message = "控制台重启后待重新连接…"
                reattach_ids.append(dep.id)
            self._deps[dep.id] = dep
        # Submit only after every deployment is registered: a reattach thread
        # that runs mid-load would find no deployment (silent no-op) or _save()
        # a registry missing the not-yet-loaded deployments.
        for dep_id in reattach_ids:
            self._executor.submit(self._reattach, dep_id)

    def _reattach(self, dep_id: str) -> None:
        dep = self._deps.get(dep_id)
        if dep and dep.status in ("stopping", "stopped"):
            return  # user shut it down while a reconnect was in flight
        if not dep or dep.provider == "colab":
            if dep:
                dep.phase_message = "Colab 隧道随控制台重启断开；云端会话可能仍在运行，可在终端 ./qwencolab stop 释放，或重新部署。"
                self._save()
            return
        try:
            from qwencolab_app.gpu_hub import HubClient

            client = HubClient(dep.ctrl_url, dep.control_token)
            if client.check_health(timeout=5.0):
                st = client.get_status(timeout=8.0)
                if dep.status in ("stopping", "stopped"):
                    return  # do not resurrect a deployment shut down mid-reconnect
                dep.hub_status = st
                # Trust the hub over the saved record: the active app and its
                # tunnel URL may have changed since the console last saw it.
                active = str(st.get("active_app") or "")
                if active in ("llm", "comfyui", "voxcpm"):
                    dep.app = active
                if dep.app == "llm":
                    if dep.provider == "kaggle" and st.get("app_url"):
                        dep.upstream_url = str(st["app_url"]).rstrip("/")
                    dep.app_url = ""
                elif st.get("app_url"):
                    dep.app_url = str(st["app_url"])
                dep.status = "ready" if st.get("state") == "ready" else "idle"
                dep.phase_message = "已重新连接云端底座"
                self._runtime[dep.id] = {"client": client}
                dep.log("控制台重启后已重新连接该部署")
            else:
                if dep.status in ("stopping", "stopped"):
                    return
                dep.status = "detached"
                dep.phase_message = "重新连接失败：云端底座暂时无响应，可点「重新连接」重试，或关机释放。"
                dep.log("重新连接失败：云端底座无响应")
        except Exception as exc:
            if dep.status in ("stopping", "stopped"):
                return
            dep.status = "detached"
            dep.phase_message = f"重新连接失败：{exc}，可点「重新连接」重试，或关机释放。"
            dep.log(f"重新连接失败: {exc}")
        self._save()

    # ---------- queries ----------
    def list(self) -> List[Deployment]:
        with self._lock:
            return sorted(self._deps.values(), key=lambda d: d.created_at, reverse=True)

    def get(self, dep_id: str) -> Optional[Deployment]:
        return self._deps.get(dep_id)

    def by_api_key(self, api_key: str) -> Optional[Deployment]:
        if not api_key:
            return None
        matches = [d for d in self._deps.values()
                   if d.api_key and secrets.compare_digest(d.api_key, api_key)]
        if not matches:
            return None
        # A stable/shared key may match several deployments: route to the
        # most recently ready LLM one, so clients never reconfigure.
        ready = [d for d in matches if d.app == "llm" and d.status == "ready"]
        pool = ready or matches
        return max(pool, key=lambda d: d.ready_at or d.created_at)

    @staticmethod
    def _validate_api_key(key: str) -> str:
        key = (key or "").strip()
        if len(key) < 8 or any(c.isspace() for c in key):
            raise ValueError("API Key 至少 8 位且不能含空格")
        return key

    def set_default_api_key(self, key: str) -> str:
        # Empty clears the stable key (new deployments get random keys again).
        self.default_api_key = self._validate_api_key(key) if key.strip() else ""
        self._save()
        return self.default_api_key

    def set_deployment_api_key(self, dep_id: str, key: str) -> Deployment:
        dep = self._must_get(dep_id)
        dep.api_key = self._validate_api_key(key) if key.strip() else _new_api_key()
        dep.log("API Key 已手动更换")
        self._save()
        return dep

    def reconnect(self, dep_id: str) -> Deployment:
        dep = self._must_get(dep_id)
        if dep.status not in ("detached", "error"):
            raise ValueError(f"部署当前状态为 {dep.status}，无需重连")
        if dep.provider == "colab":
            raise ValueError("Colab 隧道随控制台重启断开，无法重连；请关机释放后重新部署")
        dep.status = "detached"
        dep.error = ""
        dep.phase_message = "正在重新连接云端底座…"
        self._save()
        self._executor.submit(self._reattach, dep.id)
        return dep

    # ---------- lifecycle ----------
    def create(self, spec: Dict[str, Any]) -> Deployment:
        provider = str(spec.get("provider") or "modal").lower()
        app = str(spec.get("app") or "llm").lower()
        if provider not in ("modal", "kaggle", "colab", "demo"):
            raise ValueError(f"未知平台: {provider}")
        if provider == "demo" and not self.demo:
            raise ValueError("演示平台仅在 --demo 模式下可用")
        if CLOUD_MODE and provider in ("kaggle", "colab"):
            raise ValueError("云端版控制台只调度 Modal（Kaggle/Colab 账号凭证在你的本地机器上）；"
                             "要用 Kaggle/Colab 请在本机运行 ./qwencolab web")
        if app not in ("llm", "comfyui", "voxcpm"):
            raise ValueError(f"未知应用: {app}")
        account = str(spec.get("account") or "").strip()
        if provider in ("kaggle", "colab") and not account:
            raise ValueError(f"{provider} 部署必须选择账号")
        with self._lock:
            if provider in ("kaggle", "colab"):
                for other in self._deps.values():
                    if (
                        other.provider == provider
                        and other.account == account
                        and other.status in ACTIVE_STATUSES + ("detached",)
                    ):
                        raise ValueError(
                            f"{provider} 账号 {account} 已有活跃部署「{other.name}」。"
                            "同一账号同时只能跑一个 GPU 底座；并行请换账号，或改用 Modal 多开。"
                        )
            dep = Deployment(
                id=_new_id(),
                name=str(spec.get("name") or "").strip(),
                provider=provider,
                account=account,
                gpu_key=str(spec.get("gpu_key") or ""),
                app=app,
                preset_key=str(spec.get("preset_key") or ""),
                speed_mode=str(spec.get("speed_mode") or "balanced"),
                ctx_size=int(spec.get("ctx_size") or 0),  # 0 = auto by GPU + model
                max_hours=float(spec.get("max_hours") or 4.0),
                api_key=self.default_api_key or _new_api_key(),
            )
            self._resolve_preset(dep)
            # Clamp user-supplied values to sane ranges (manual ctx can still
            # exceed the recommendation, but not absurdly / OOM-guaranteed).
            dep.ctx_size = max(0, min(dep.ctx_size, 262144))
            dep.max_hours = max(0.25, min(dep.max_hours, 24.0))
            if dep.speed_mode not in ("fast", "balanced", "deep"):
                dep.speed_mode = "balanced"
            if dep.app == "llm" and not dep.ctx_size:
                preset = get_model_preset(dep.preset_key)
                dep.ctx_size = recommended_ctx(self._dep_vram(dep), preset) if preset else 65536
                dep.log(f"上下文已自动推荐：{dep.ctx_size}（{dep.gpu_label} + {dep.preset_name}）")
            if not dep.name:
                dep.name = f"{provider}-{dep.app}-{dep.id[-4:]}"
            self._deps[dep.id] = dep
            dep.log(f"部署已创建：{provider} / {dep.gpu_label or dep.gpu_key} / {app} / {dep.preset_name}")
            self._save()
        self._executor.submit(self._run, dep.id)
        return dep

    @staticmethod
    def _dep_vram(dep: Deployment) -> float:
        if dep.provider == "kaggle":
            return 32
        if dep.provider == "colab":
            return {"L4": 24, "G4": 96, "A100": 40, "T4": 16}.get(dep.gpu_key, 24)
        if dep.provider == "demo":
            return 24
        return next((g[2] for g in _FALLBACK_MODAL_GPUS if g[0] == dep.gpu_key), 24)

    def _resolve_preset(self, dep: Deployment) -> None:
        if dep.provider == "modal":
            for key, label, _vram, price, rec in _FALLBACK_MODAL_GPUS:
                if key == dep.gpu_key:
                    dep.gpu_label, dep.price_usd_hr = label, price
                    if not dep.preset_key and dep.app == "llm":
                        dep.preset_key = rec
                    break
            if not dep.gpu_label:
                dep.gpu_key, dep.gpu_label, dep.price_usd_hr = "A10", _FALLBACK_MODAL_GPUS[0][1], 0.99
        elif dep.provider == "kaggle":
            dep.gpu_key = dep.gpu_key or "NvidiaTeslaT4"
            dep.gpu_label = "Kaggle 双卡 T4 ×2 (32 GB · 免费额度)"
            if not dep.preset_key and dep.app == "llm":
                dep.preset_key = "qwen4-sc117-q4km"
        elif dep.provider == "colab":
            dep.gpu_key = dep.gpu_key or "L4"
            dep.gpu_label = f"Colab {dep.gpu_key}"
            if not dep.preset_key and dep.app == "llm":
                dep.preset_key = "qwen4-sc117-iq4xs"
        elif dep.provider == "demo":
            dep.gpu_key = dep.gpu_key or "DEMO"
            dep.gpu_label = "演示 GPU（假数据，不计费）"
            if not dep.preset_key and dep.app == "llm":
                dep.preset_key = "muse-glimmer-15-ac-iq4xs"
        if dep.app == "llm":
            preset = get_model_preset(dep.preset_key) or MODEL_PRESETS[0]
            dep.preset_key, dep.preset_name = preset.key, preset.name
            dep.model_alias = preset.key
            if preset.is_muse_glimmer and dep.speed_mode == "fast":
                dep.speed_mode = "balanced"
        elif dep.app == "comfyui":
            match = [c for c in _FALLBACK_COMFY if c[0] == dep.preset_key] or [_FALLBACK_COMFY[0]]
            dep.preset_key, dep.preset_name = match[0][0], match[0][1]
        else:
            match = [c for c in _FALLBACK_VOX if c[0] == dep.preset_key] or [_FALLBACK_VOX[0]]
            dep.preset_key, dep.preset_name = match[0][0], match[0][1]

    def _set(self, dep: Deployment, status: str, message: str = "") -> None:
        dep.status = status
        if message:
            dep.phase_message = message
            dep.log(message)
        self._save()

    def _run(self, dep_id: str) -> None:
        dep = self._deps[dep_id]
        dep.started_at = _now()
        try:
            self._set(dep, "booting", f"正在启动 {dep.provider} GPU 底座（{dep.gpu_label}）…")
            if dep.provider == "demo":
                self._boot_demo(dep)
            elif dep.provider == "modal":
                self._boot_modal(dep)
            elif dep.provider == "kaggle":
                self._boot_kaggle(dep)
            elif dep.provider == "colab":
                self._boot_colab(dep)
            self._start_app(dep)
        except Exception as exc:
            dep.error = str(exc)
            self._set(dep, "error", f"部署失败：{exc}")

    # ----- provider boots (lazy imports: missing SDKs only break that provider) -----
    def _boot_demo(self, dep: Deployment) -> None:
        for msg in ("演示模式：分配假 GPU…", "演示模式：下载权重（模拟）…", "演示模式：底座就绪"):
            dep.log(msg)
            time.sleep(0.7)
        dep.upstream_url = "demo://local"
        dep.app_url = ""
        dep.hub_status = {"gpus": [{"index": 0, "used_mb": 17100, "total_mb": 24576}],
                          "disk_free_gb": 182.4, "disk_total_gb": 250.0, "uptime_sec": 3}

    def _boot_modal(self, dep: Deployment) -> None:
        from qwencolab_app.gpu_hub import HubClient
        from qwencolab_app.modal_backend import boot_modal_hub

        sess = boot_modal_hub(
            dep.gpu_key,
            profile=dep.account,
            hf_token=os.environ.get("HF_TOKEN", ""),
            max_hours=dep.max_hours,
            on_line=dep.log,
            save_active=False,
        )
        dep.ctrl_url, dep.control_token = sess.ctrl_url, sess.control_token
        dep.upstream_url, dep.sandbox_id, dep.dashboard_url = sess.llm_url, sess.sandbox_id, sess.dashboard_url
        dep.gpu_label = sess.gpu_label
        self._runtime[dep.id] = {"client": HubClient(sess.ctrl_url, sess.control_token), "modal_sess": sess}
        dep.log(f"Modal 沙盒已上线：{sess.sandbox_id}")

    def _boot_kaggle(self, dep: Deployment) -> None:
        from qwencolab_app.gpu_hub import HubClient, boot_kaggle_hub

        sess = boot_kaggle_hub(dep.account, hf_token=os.environ.get("HF_TOKEN", ""), on_line=dep.log)
        dep.ctrl_url, dep.control_token = sess.ctrl_url, sess.control_token
        self._runtime[dep.id] = {"client": HubClient(sess.ctrl_url, sess.control_token), "kaggle_sess": sess}
        dep.log(f"Kaggle 底座已上线：{dep.account}")

    def _boot_colab(self, dep: Deployment) -> None:
        from qwencolab_app.gpu_hub import ColabHubMultiTunnel, HubClient, boot_colab_hub
        from qwencolab_app.local_proxy import pick_ephemeral_local_port

        token = boot_colab_hub(dep.account, dep.gpu_key, hf_token=os.environ.get("HF_TOKEN", ""), on_line=dep.log)
        tunnel = ColabHubMultiTunnel(
            email=dep.account,
            local_llm_port=pick_ephemeral_local_port(),
            local_comfy_port=pick_ephemeral_local_port(),
            local_voxcpm_port=pick_ephemeral_local_port(),
            on_event=dep.log,
        )
        if not tunnel.start(wait_ready_seconds=45.0):
            tunnel.stop()
            raise RuntimeError("Colab SSH 隧道连接超时")
        dep.control_token = token
        dep.ctrl_url = f"http://127.0.0.1:{tunnel.local_ctrl_port}"
        dep.upstream_url = f"http://127.0.0.1:{tunnel.llm_upstream_port}"
        self._runtime[dep.id] = {"client": HubClient(dep.ctrl_url, token), "tunnel": tunnel}
        dep.log("Colab 底座与 SSH 隧道已上线")

    # ----- app start / switch -----
    def _app_config(self, dep: Deployment) -> Dict[str, Any]:
        hf_token = os.environ.get("HF_TOKEN", "")
        if dep.app == "llm":
            preset = get_model_preset(dep.preset_key) or MODEL_PRESETS[0]
            assets = resolve_latest_llama_cuda_assets()
            return {
                "model_url": preset.download_url,
                "model_filename": preset.local_filename,
                "model_name": preset.name,
                "model_alias": dep.model_alias,
                "api_key": dep.api_key,
                "ctx_size": dep.ctx_size,
                "kv_cache_type": "q8_0",
                "llama_tag": assets.tag,
                "llama_bin_url": assets.bin_url,
                "llama_cudart_url": assets.cudart_url,
                "hf_token": hf_token,
                "has_mtp": preset.has_mtp,
                "is_qwen4": preset.is_qwen4,
                "extra_downloads": [list(p) for p in preset.extra_downloads],
                "size_gb": preset.total_download_gb,
                "is_muse_glimmer": preset.is_muse_glimmer,
                "draft_url": preset.draft_download_url,
                "draft_filename": preset.draft_local_filename,
                "draft_n_max": preset.draft_n_max,
                "lora_url": preset.lora_download_url,
                "lora_filename": preset.lora_local_filename,
            }
        if dep.app == "comfyui":
            from qwencolab_app.comfy_presets import IMAGE_MODEL_PRESETS
            from qwencolab_app.gpu_hub import build_comfyui_start_config

            preset = next((p for p in IMAGE_MODEL_PRESETS if p.key == dep.preset_key), IMAGE_MODEL_PRESETS[0])
            return build_comfyui_start_config(preset, hf_token=hf_token)
        from qwencolab_app.vox_presets import VOXCPM_PRESETS, VOXCPM_REPO_URL

        preset = next((p for p in VOXCPM_PRESETS if p.key == dep.preset_key), VOXCPM_PRESETS[0])
        return {"model_id": preset.model_id, "preset_name": preset.name,
                "repo_url": VOXCPM_REPO_URL, "size_gb": preset.size_gb, "hf_token": hf_token}

    def _start_app(self, dep: Deployment) -> None:
        self._set(dep, "starting_app", f"底座已上线，正在启动应用：{dep.preset_name}（首次需下载权重，之后走缓存）…")
        if dep.provider == "demo":
            time.sleep(1.0)
            dep.ready_at = _now()
            self._set(dep, "ready", "演示部署已就绪，可直接用网关 Base URL + API Key 调用")
            return
        client = self._runtime[dep.id]["client"]
        resp = client.start_app(dep.app, self._app_config(dep))
        st = client.wait_app_ready(int(resp["op_id"]), on_line=dep.log)
        dep.hub_status = st
        if dep.app == "llm":
            # Kaggle exposes the LLM via a Cloudflare app_url; Modal/Colab URLs are fixed at boot.
            if st.get("app_url"):
                dep.upstream_url = str(st["app_url"]).rstrip("/")
            dep.app_url = ""
        else:
            dep.app_url = str(st.get("app_url") or "")
            tunnel = self._runtime[dep.id].get("tunnel")
            if tunnel is not None:  # Colab: local forwarded ports
                port = tunnel.local_comfy_port if dep.app == "comfyui" else tunnel.local_voxcpm_port
                dep.app_url = f"http://127.0.0.1:{port}"
        dep.ready_at = _now()
        self._set(dep, "ready", "部署已就绪")

    def switch_app(self, dep_id: str, app: str, preset_key: str) -> Deployment:
        dep = self._must_get(dep_id)
        if dep.status not in ("ready", "idle"):
            raise ValueError(f"部署当前状态为 {dep.status}，就绪或空闲时才能切换应用")
        if dep.provider != "demo" and dep.id not in self._runtime:
            raise ValueError("部署已与控制台断开（detached），无法切换；请重启控制台尝试重连，或关机后重新部署")
        dep.app, dep.preset_key = app, preset_key
        self._resolve_preset(dep)
        if dep.app == "llm":
            # New model may need a smaller ctx on the same GPU (OOM guard):
            # never keep a ctx above the recommendation for the new preset.
            preset = get_model_preset(dep.preset_key)
            if preset:
                rec = recommended_ctx(self._dep_vram(dep), preset)
                if dep.ctx_size > rec:
                    dep.log(f"切换模型后上下文自动下调：{dep.ctx_size} → {rec}（防显存溢出）")
                    dep.ctx_size = rec
        dep.ready_at = 0.0
        self._save()
        self._executor.submit(self._switch, dep.id)
        return dep

    def _switch(self, dep_id: str) -> None:
        dep = self._deps[dep_id]
        try:
            if dep.provider != "demo":
                self._runtime[dep.id]["client"].stop_app()
                time.sleep(1.0)
            self._start_app(dep)
        except Exception as exc:
            dep.error = str(exc)
            self._set(dep, "error", f"切换应用失败：{exc}")

    def stop_app(self, dep_id: str) -> Deployment:
        dep = self._must_get(dep_id)
        if dep.provider != "demo" and dep.id not in self._runtime:
            raise ValueError("部署已与控制台断开（detached），无法停应用；请重启控制台尝试重连，或直接关机释放")
        if dep.provider != "demo" and dep.id in self._runtime:
            self._runtime[dep.id]["client"].stop_app()
        dep.app_url = ""
        self._set(dep, "idle", "应用已停止、显存已释放；GPU 底座仍在线（Modal 仍在计费），可切换其他应用或彻底关机")
        return dep

    def stop(self, dep_id: str) -> Deployment:
        dep = self._must_get(dep_id)
        self._set(dep, "stopping", "正在释放云端 GPU…")
        self._executor.submit(self._stop, dep.id)
        return dep

    def _stop(self, dep_id: str) -> None:
        dep = self._deps[dep_id]
        runtime = self._runtime.pop(dep.id, {})
        try:
            client = runtime.get("client")
            if client is None and dep.ctrl_url and dep.provider in ("modal", "kaggle"):
                # Detached (console restarted): rebuild the hub client from the
                # saved control URL so shutdown really reaches the cloud base.
                # Without this, Kaggle stop only cleared the local record while
                # the session kept consuming quota.
                from qwencolab_app.gpu_hub import HubClient

                client = HubClient(dep.ctrl_url, dep.control_token)
            if client is not None:
                ok, info = client.shutdown_hub()
                if not ok and dep.provider == "kaggle":
                    raise RuntimeError(
                        f"Kaggle 底座关机未确认（{info}），会话可能仍在运行；"
                        "请到 Kaggle 后台确认已停，确认后可删除这条记录")
            if dep.provider == "modal" and runtime.get("modal_sess") is not None:
                from qwencolab_app.modal_backend import terminate_modal_hub

                terminate_modal_hub(runtime["modal_sess"], clear_active=False)
            elif dep.provider == "modal" and dep.sandbox_id:
                # Detached (console restarted): terminate by sandbox id so
                # billing really stops instead of only flipping UI state.
                from qwencolab_app.modal_backend import ModalHubSession, terminate_modal_hub

                ok, info = terminate_modal_hub(ModalHubSession(
                    profile=dep.account, sandbox_id=dep.sandbox_id, app_name="",
                    gpu_key=dep.gpu_key, gpu_label=dep.gpu_label, ctrl_url=dep.ctrl_url,
                    llm_url=dep.upstream_url, comfy_url="", voxcpm_url="",
                    control_token=dep.control_token, dashboard_url=dep.dashboard_url,
                    started_at=dep.started_at), clear_active=False)
                if not ok:
                    raise RuntimeError(f"Modal 沙盒终止失败（{info}），请到 Modal 后台手动停 {dep.sandbox_id}")
            elif dep.provider == "colab":
                if runtime.get("tunnel") is not None:
                    runtime["tunnel"].stop()
                from qwencolab_app.colab_runner import stop_colab_session
                from qwencolab_app.gpu_hub import HUB_COLAB_SESSION

                stop_colab_session(dep.account, HUB_COLAB_SESSION)
            elif dep.provider == "kaggle":
                from qwencolab_app.gpu_hub import clear_active_kaggle_hub_session

                clear_active_kaggle_hub_session(dep.account)
        except Exception as exc:
            dep.error = str(exc)
            dep.log(f"释放时出现异常（请到平台后台确认实例已停）：{exc}")
            self._set(dep, "error", f"释放未确认：{exc}")
            return
        dep.stopped_at = _now()
        dep.app_url = ""
        self._set(dep, "stopped", "云端 GPU 已释放，计费/额度消耗已停止")

    def delete(self, dep_id: str) -> None:
        dep = self._must_get(dep_id)
        if dep.status in ACTIVE_STATUSES + ("detached",):
            # Detached still bills in the cloud; deleting the record would
            # throw away the sandbox/control info needed to stop it.
            raise ValueError("部署仍在运行，请先关机释放 GPU 再删除记录")
        with self._lock:
            self._deps.pop(dep_id, None)
            self._runtime.pop(dep_id, None)
            self._save()

    def _must_get(self, dep_id: str) -> Deployment:
        dep = self._deps.get(dep_id)
        if dep is None:
            raise KeyError(f"部署不存在: {dep_id}")
        return dep

    def _poll_loop(self) -> None:
        while True:
            time.sleep(6.0)
            self._poll_once()

    def _poll_once(self) -> None:
        for dep in list(self._deps.values()):
            # Detached deployments still bill in the cloud, so the max-hours
            # auto-stop must cover them too, not only ACTIVE_STATUSES.
            if dep.provider == "demo" or dep.status not in ACTIVE_STATUSES + ("detached",):
                continue
            if dep.started_at and _now() - dep.started_at > dep.max_hours * 3600:
                dep.log(f"已达最长运行 {dep.max_hours} 小时，自动关机释放（防忘关计费）")
                self.stop(dep.id)
                continue
            if dep.status not in ("ready", "idle"):
                continue
            client = self._runtime.get(dep.id, {}).get("client")
            if client is None:
                continue
            try:
                dep.hub_status = client.get_status(timeout=6.0)
            except Exception:
                dep.log("状态轮询失败：云端底座暂时无响应")



# ---------------------------------------------------------------------------
# Account quota (best-effort: Modal billing summary / Kaggle accelerator quota)
# ---------------------------------------------------------------------------

_QUOTA_CACHE: Dict[str, Any] = {"at": 0.0, "data": None}


def _num(value: Any) -> Optional[float]:
    try:
        return float(value)  # Decimal/str/float
    except Exception:
        return None


def _modal_quota() -> Dict[str, Any]:
    """Current-cycle Modal usage via SDK billing summary when available.

    Modal does not expose an exact remaining-credit balance; estimate the
    Starter $30/month credit remainder from metered cost and label it as an
    estimate. Falls back to a dashboard link when the SDK lacks the API.
    """
    out: Dict[str, Any] = {"available": False, "dashboard_url": "https://modal.com/settings/usage"}
    try:
        import modal

        ws = modal.Workspace.from_context()
        summary = ws.billing.summary()
        # Summary shape varies by SDK version; read defensively.
        def pick(obj: Any, *names: str) -> Optional[float]:
            for name in names:
                v = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
                n = _num(v)
                if n is not None:
                    return n
            return None

        cycles = summary if isinstance(summary, (list, tuple)) else [summary]
        latest = cycles[-1] if cycles else None
        if latest is None:
            return out
        metered = pick(latest, "metered_cost", "total_metered_cost", "usage", "cost")
        billed = pick(latest, "billed_cost", "total_billed_cost", "amount_due")
        adjustments = latest.get("adjustments") if isinstance(latest, dict) else getattr(latest, "adjustments", None)
        credits = None
        if isinstance(adjustments, dict):
            for k, v in adjustments.items():
                if "credit" in str(k).lower():
                    credits = abs(_num(v) or 0.0)
        if metered is None:
            return out
        out.update({
            "available": True,
            "metered_cost_usd": round(metered, 2),
            "billed_cost_usd": round(billed, 2) if billed is not None else None,
            "credits_applied_usd": round(credits, 2) if credits is not None else None,
            # Starter plan includes $30/month credits; remainder is an estimate.
            "est_credit_remaining_usd": round(max(0.0, 30.0 - metered), 2),
            "credit_allowance_usd": 30.0,
        })
    except Exception as exc:
        out["error"] = str(exc)[:160]
    return out


def _kaggle_quota_one(username: str) -> Dict[str, Any]:
    """Weekly GPU quota remaining for one Kaggle account (best-effort)."""
    out: Dict[str, Any] = {"username": username, "available": False}
    try:
        from qwencolab_app.kaggle_backend import _load_secret_payload

        payload = _load_secret_payload(username) or {}
        token = payload.get("token") or payload.get("access_token") or payload.get("key") or ""
        headers = {"Accept": "application/json"}
        if str(token).startswith("KGAT_"):
            headers["Authorization"] = f"Bearer {token}"
        elif token:
            import base64

            headers["Authorization"] = "Basic " + base64.b64encode(
                f"{username}:{token}".encode()).decode()
        else:
            out["error"] = "无可用凭证（OAuth 账号请在 Kaggle 网页查看额度）"
            return out
        req = urllib.request.Request(
            "https://www.kaggle.com/api/v1/kernels/quota", headers=headers)
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        def hours(value: Any) -> Optional[float]:
            if isinstance(value, (int, float)):
                return float(value) / 3600.0 if value > 200 else float(value)
            if isinstance(value, str):
                # protobuf duration like "108000s" or "30h"
                m = re.match(r"^([\d.]+)s$", value.strip())
                if m:
                    return float(m.group(1)) / 3600.0
                m = re.match(r"^([\d.]+)h", value.strip())
                if m:
                    return float(m.group(1))
            if isinstance(value, dict):
                secs = _num(value.get("seconds")) or 0.0
                secs += (_num(value.get("nanos")) or 0.0) / 1e9
                return secs / 3600.0 if secs else None
            return None

        gpu = data.get("gpuQuota") or data.get("gpu_quota") or {}
        total = hours(gpu.get("totalTimeAllowed") or gpu.get("total_time_allowed"))
        used = hours(gpu.get("timeUsed") or gpu.get("time_used"))
        reserved = hours(gpu.get("timeReserved") or gpu.get("time_reserved")) or 0.0
        if total is None or used is None:
            out["error"] = "额度接口返回格式未知"
            return out
        out.update({
            "available": True,
            "gpu_total_hours": round(total, 1),
            "gpu_used_hours": round(used, 1),
            "gpu_remaining_hours": round(max(0.0, total - used - reserved), 1),
            "refresh_time": data.get("quotaRefreshTime") or data.get("quota_refresh_time") or "",
        })
    except Exception as exc:
        out["error"] = str(exc)[:160]
    return out


def build_quota() -> Dict[str, Any]:
    now = _now()
    if _QUOTA_CACHE["data"] is not None and now - _QUOTA_CACHE["at"] < 300:
        return _QUOTA_CACHE["data"]
    kaggle_accounts: List[Dict[str, Any]] = []
    if not CLOUD_MODE:
        try:
            from qwencolab_app.kaggle_backend import list_kaggle_accounts

            kaggle_accounts = [_kaggle_quota_one(r.username) for r in list_kaggle_accounts()]
        except Exception:
            pass
    data = {"modal": _modal_quota(), "kaggle": kaggle_accounts, "checked_at": int(now)}
    _QUOTA_CACHE.update({"at": now, "data": data})
    return data


# ---------------------------------------------------------------------------
# Catalog & accounts (best-effort, never leak secrets)
# ---------------------------------------------------------------------------

def build_catalog(demo: bool = False) -> Dict[str, Any]:
    modal_gpus = [
        {"key": k, "label": label, "vram_gb": vram, "price_usd_hr": price, "recommended_model": rec}
        for k, label, vram, price, rec in _FALLBACK_MODAL_GPUS
    ]
    try:
        from qwencolab_app.modal_backend import MODAL_GPU_PRICES_USD_HR, MODAL_GPU_PROFILES

        modal_gpus = [
            {"key": p.key, "label": p.label, "vram_gb": p.vram_gb,
             "price_usd_hr": MODAL_GPU_PRICES_USD_HR.get(p.key, 0),
             "recommended_model": p.recommended_model_key, "note": p.tier_note}
            for p in MODAL_GPU_PROFILES
        ]
    except Exception:
        pass
    comfy = [{"key": k, "name": n, "kind": kind, "size_gb": s} for k, n, kind, s in _FALLBACK_COMFY]
    try:
        from qwencolab_app.comfy_presets import IMAGE_MODEL_PRESETS

        comfy = [{"key": p.key, "name": p.name, "kind": p.kind, "size_gb": round(p.total_gb, 1),
                  "badge": p.badge, "notes": p.notes} for p in IMAGE_MODEL_PRESETS]
    except Exception:
        pass
    vox = [{"key": k, "name": n, "size_gb": s} for k, n, s in _FALLBACK_VOX]
    try:
        from qwencolab_app.vox_presets import VOXCPM_PRESETS

        vox = [{"key": p.key, "name": p.name, "size_gb": p.size_gb, "badge": p.badge, "notes": p.notes}
               for p in VOXCPM_PRESETS]
    except Exception:
        pass
    providers = [
        {"key": "modal", "label": "Modal.com ★ 第一优先级", "note": "零排队秒开 · 按秒计费 · 可多开并行 · $30/月免费额度",
         "gpus": modal_gpus, "needs_account": False, "parallel": "同一账号可多开多个部署并行"},
        {"key": "kaggle", "label": "Kaggle 双卡 T4", "note": "免费 30h/周 · 双 T4 32GB · 需排队抢卡",
         "gpus": [{"key": "NvidiaTeslaT4", "label": "双卡 T4 ×2 (32 GB)", "vram_gb": 32, "price_usd_hr": 0,
                   "recommended_model": "qwen4-sc117-q4km"}],
         "needs_account": True, "parallel": "每个账号同时 1 个部署，多账号可并行"},
        {"key": "colab", "label": "Google Colab", "note": "L4 / G4 96GB / A100 / 免费 T4 · SSH 隧道",
         "gpus": [
             {"key": "L4", "label": "NVIDIA L4 (24 GB)", "vram_gb": 24, "price_usd_hr": 0, "recommended_model": "qwen4-sc117-iq4xs"},
             {"key": "G4", "label": "NVIDIA G4 / RTX PRO 6000 (96 GB)", "vram_gb": 96, "price_usd_hr": 0, "recommended_model": "qwen4-openunc-q6k"},
             {"key": "A100", "label": "NVIDIA A100 (40/80 GB)", "vram_gb": 40, "price_usd_hr": 0, "recommended_model": "qwen4-sc117-q4km"},
             {"key": "T4", "label": "NVIDIA T4 (16 GB · 免费)", "vram_gb": 16, "price_usd_hr": 0, "recommended_model": "rvn-iq3m"},
         ],
         "needs_account": True, "parallel": "每个账号同时 1 个部署，多账号可并行"},
    ]
    if CLOUD_MODE:
        providers = [p for p in providers if p["key"] == "modal"]
        providers[0] = {**providers[0], "note": providers[0]["note"] + " · 云端版控制台（Kaggle/Colab 请用本地版）"}
    if demo:
        providers.append({"key": "demo", "label": "演示平台（假 GPU）", "note": "预览 UI 与 API 网关，不计费",
                          "gpus": [{"key": "DEMO", "label": "演示 GPU 24 GB", "vram_gb": 24, "price_usd_hr": 0,
                                    "recommended_model": "muse-glimmer-15-ac-iq4xs"}],
                          "needs_account": False, "parallel": "可任意多开"})
    return {
        "providers": providers,
        "apps": [
            {"key": "llm", "label": "LLM API", "note": "OpenAI 兼容 · Chat + Responses(Codex) · 独立 API Key"},
            {"key": "comfyui", "label": "ComfyUI 生图/视频", "note": "MiniMax-H3 4K 生图 / Sulphur 3 视频+配音"},
            {"key": "voxcpm", "label": "VoxCPM2 语音", "note": "语音合成与声音克隆 WebUI"},
        ],
        "llm_models": [
            {"key": m.key, "name": m.name, "size_gb": round(m.total_download_gb, 1),
             "effective_vram_gb": round(m.effective_vram_gb, 1),
             "max_ctx": model_ctx_profile(m)[0], "kv_gb_per_32k": model_ctx_profile(m)[1],
             "min_vram_gb": m.min_vram_gb, "badge": m.badge, "notes": m.notes,
             "recommended_for": list(m.recommended_for)}
            for m in MODEL_PRESETS
        ],
        "comfy_models": comfy,
        "vox_models": vox,
    }


def build_accounts() -> Dict[str, Any]:
    out: Dict[str, Any] = {"modal": {}, "kaggle": [], "colab": []}
    try:
        from qwencolab_app.modal_backend import (
            get_active_modal_profile, is_modal_authenticated, is_modal_installed, list_modal_profiles,
        )

        out["modal"] = {
            "installed": is_modal_installed(),
            "authenticated": is_modal_authenticated(),
            "active_profile": get_active_modal_profile(),
            "profiles": [{"name": p.name, "active": p.active, "has_token": p.has_token}
                         for p in list_modal_profiles()],
        }
    except Exception as exc:
        out["modal"] = {"installed": False, "authenticated": False, "error": str(exc)[:200]}
    try:
        from qwencolab_app.kaggle_backend import list_kaggle_accounts

        out["kaggle"] = [{"username": r.username, "alias": r.alias} for r in list_kaggle_accounts()]
    except Exception as exc:
        out["kaggle_error"] = str(exc)[:200]
    try:
        from qwencolab_app.accounts import list_accounts

        out["colab"] = [{"email": r.email, "alias": r.alias} for r in list_accounts()]
    except Exception as exc:
        out["colab_error"] = str(exc)[:200]
    return out


# ---------------------------------------------------------------------------
# OpenAI-compatible gateway
# ---------------------------------------------------------------------------

def _openai_error(handler: BaseHTTPRequestHandler, status: int, message: str, err_type: str = "invalid_request_error") -> None:
    body = json.dumps({"error": {"message": message, "type": err_type, "code": status}},
                      ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Connection", "close")
    handler.end_headers()
    handler.wfile.write(body)


def _demo_completion(dep: Deployment, payload: dict, is_responses: bool) -> dict:
    text = (f"[演示部署 {dep.name}] 这是 CloudGPUEasy 网关的模拟回复。"
            f"真实部署时，这里会由云端 GPU 上的 {dep.preset_name} 生成。")
    if is_responses:
        return {"id": "resp_demo", "object": "response", "status": "completed", "model": dep.model_alias,
                "output": [{"type": "message", "role": "assistant",
                            "content": [{"type": "output_text", "text": text}]}],
                "usage": {"input_tokens": 12, "output_tokens": 24, "total_tokens": 36}}
    return {"id": "chatcmpl-demo", "object": "chat.completion", "model": dep.model_alias,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 12, "completion_tokens": 24, "total_tokens": 36}}


def handle_gateway(manager: DeploymentManager, handler: BaseHTTPRequestHandler, path: str, body: bytes) -> None:
    """Route /v1/* by per-deployment API key to the right cloud GPU."""
    auth = handler.headers.get("Authorization") or ""
    api_key = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
    dep = manager.by_api_key(api_key)
    if dep is None:
        _openai_error(handler, 401, "无效的 API Key：请使用部署卡片上显示的 sk-cge- 密钥。", "authentication_error")
        return
    if path.rstrip("/").endswith("/models"):
        data = [{"id": dep.model_alias, "object": "model", "owned_by": "cloudgpueasy"}] \
            if dep.app == "llm" else []
        payload = json.dumps({"object": "list", "data": data}).encode("utf-8")
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(payload)))
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.wfile.write(payload)
        return
    if dep.app != "llm" or dep.status != "ready":
        _openai_error(handler, 503,
                      f"部署「{dep.name}」当前状态为 {dep.status}（应用 {dep.app}），LLM 就绪后才能调用。",
                      "service_unavailable")
        return
    try:
        payload_in = json.loads(body.decode("utf-8")) if body else {}
    except Exception:
        _openai_error(handler, 400, "请求体不是合法 JSON")
        return
    is_responses = path.rstrip("/").endswith("/responses")
    if dep.provider == "demo":
        result = _demo_completion(dep, payload_in, is_responses)
        if payload_in.get("stream"):
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.send_header("Cache-Control", "no-cache")
            handler.send_header("Connection", "close")
            handler.end_headers()
            if is_responses:
                chunk = {"type": "response.output_text.delta",
                         "delta": result["output"][0]["content"][0]["text"]}
                handler.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
            else:
                chunk = {"id": "chatcmpl-demo", "object": "chat.completion.chunk", "model": dep.model_alias,
                         "choices": [{"index": 0, "delta": {"content": result["choices"][0]["message"]["content"]},
                                      "finish_reason": None}]}
                handler.wfile.write(f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n".encode("utf-8"))
            handler.wfile.write(b"data: [DONE]\n\n")
            handler.wfile.flush()
            return
        payload = json.dumps(result, ensure_ascii=False).encode("utf-8")
        handler.send_response(200)
        handler.send_header("Content-Type", "application/json")
        handler.send_header("Content-Length", str(len(payload)))
        handler.send_header("Connection", "close")
        handler.end_headers()
        handler.wfile.write(payload)
        return

    # Normalize like the CLI Codex proxy, then forward to llama-server.
    if is_responses:
        payload_in = normalize_responses_payload(payload_in, speed_mode=dep.speed_mode)
    else:
        payload_in = normalize_chat_payload(payload_in, speed_mode=dep.speed_mode)
    payload_in["model"] = dep.model_alias
    fwd_body = json.dumps(payload_in, ensure_ascii=False).encode("utf-8")

    upstream = dep.upstream_url.rstrip("/")
    if upstream.endswith("/v1"):
        upstream = upstream[:-3]
    suffix = "/v1/responses" if is_responses else "/v1/chat/completions"
    parsed = urlparse(upstream + suffix)
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {dep.api_key}",
               "Host": parsed.netloc, "Connection": "close",
               "Content-Length": str(len(fwd_body))}
    if parsed.scheme == "https":
        conn: http.client.HTTPConnection = http.client.HTTPSConnection(
            parsed.hostname, parsed.port or 443, timeout=600, context=ssl.create_default_context())
    else:
        conn = http.client.HTTPConnection(parsed.hostname, parsed.port or 80, timeout=600)
    try:
        conn.request("POST", parsed.path + (f"?{parsed.query}" if parsed.query else ""),
                     body=fwd_body, headers=headers)
        resp = conn.getresponse()
        handler.send_response(resp.status, resp.reason)
        is_sse = "text/event-stream" in (resp.getheader("Content-Type") or "")
        for hk, hv in resp.getheaders():
            if hk.lower() in ("connection", "keep-alive", "transfer-encoding", "content-length"):
                continue
            handler.send_header(hk, hv)
        if is_sse or payload_in.get("stream"):
            handler.send_header("Transfer-Encoding", "chunked")
            handler.send_header("Cache-Control", "no-cache")
            handler.send_header("Connection", "close")
            handler.end_headers()
            while True:
                chunk = resp.read1(8192) if hasattr(resp, "read1") else resp.read(8192)
                if not chunk:
                    break
                handler.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                handler.wfile.write(chunk)
                handler.wfile.write(b"\r\n")
                handler.wfile.flush()
            handler.wfile.write(b"0\r\n\r\n")
            handler.wfile.flush()
        else:
            data = resp.read()
            handler.send_header("Content-Length", str(len(data)))
            handler.send_header("Connection", "close")
            handler.end_headers()
            handler.wfile.write(data)
    except Exception as exc:
        _openai_error(handler, 502, f"网关转发到云端 GPU 失败: {exc}", "proxy_error")
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------

def make_handler(manager: DeploymentManager, web_token: str = "") -> type:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "CloudGPUEasy/1.0"

        def log_message(self, format: str, *args: Any) -> None:
            return

        # ----- helpers -----
        def _base_url(self) -> str:
            host = self.headers.get("Host") or f"127.0.0.1:{DEFAULT_WEB_PORT}"
            proto = (self.headers.get("X-Forwarded-Proto") or "http").split(",")[0].strip()
            return f"{proto}://{host}"

        def _json(self, status: int, obj: Any) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(body)

        def _read_body(self) -> bytes:
            length = int(self.headers.get("Content-Length") or 0)
            return self.rfile.read(length) if length > 0 else b""

        def _authorized(self, query: Dict[str, List[str]]) -> bool:
            if not web_token:
                return True
            given = self.headers.get("X-CGE-Token") or (query.get("token") or [""])[0]
            return secrets.compare_digest(given, web_token)

        # ----- routing -----
        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path, query = parsed.path, parse_qs(parsed.query)
            try:
                if path in ("/", "/index.html"):
                    return self._serve_static("index.html", "text/html; charset=utf-8")
                if path.startswith("/v1/"):
                    return handle_gateway(manager, self, path, b"")
                if not self._authorized(query):
                    return self._json(401, {"error": "需要 Web 访问令牌（URL ?token= 或 X-CGE-Token 头）"})
                if path == "/api/health":
                    return self._json(200, {"ok": True, "demo": manager.demo,
                                            "deployments": len(manager.list())})
                if path == "/api/catalog":
                    return self._json(200, build_catalog(demo=manager.demo))
                if path == "/api/accounts":
                    return self._json(200, build_accounts())
                if path == "/api/quota":
                    return self._json(200, build_quota())
                if path == "/api/settings":
                    return self._json(200, {"default_api_key": manager.default_api_key})
                if path == "/api/deployments":
                    return self._json(200, {"deployments": [d.public(self._base_url()) for d in manager.list()]})
                if path.startswith("/api/deployments/"):
                    parts = path.strip("/").split("/")
                    dep = manager.get(parts[2]) if len(parts) >= 3 else None
                    if dep is None:
                        return self._json(404, {"error": "部署不存在"})
                    if len(parts) == 4 and parts[3] == "logs":
                        lines = int((query.get("lines") or ["200"])[0])
                        return self._json(200, {"logs": dep.logs[-lines:]})
                    return self._json(200, dep.public(self._base_url()))
                return self._json(404, {"error": f"未知路径: {path}"})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                traceback.print_exc()
                self._json(500, {"error": str(exc)})

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path, query = parsed.path, parse_qs(parsed.query)
            body = self._read_body()
            try:
                if path.startswith("/v1/"):
                    return handle_gateway(manager, self, path, body)
                if not self._authorized(query):
                    return self._json(401, {"error": "需要 Web 访问令牌"})
                payload = json.loads(body.decode("utf-8")) if body else {}
                if path == "/api/settings/api-key":
                    try:
                        key = manager.set_default_api_key(str(payload.get("api_key") or ""))
                    except ValueError as exc:
                        return self._json(400, {"error": str(exc)})
                    return self._json(200, {"default_api_key": key})
                if path == "/api/deployments":
                    try:
                        dep = manager.create(payload)
                    except ValueError as exc:
                        return self._json(409, {"error": str(exc)})
                    return self._json(201, dep.public(self._base_url()))
                if path.startswith("/api/deployments/"):
                    parts = path.strip("/").split("/")
                    if len(parts) != 4:
                        return self._json(404, {"error": "未知操作"})
                    dep_id, action = parts[2], parts[3]
                    try:
                        if action == "stop":
                            dep = manager.stop(dep_id)
                        elif action == "api-key":
                            dep = manager.set_deployment_api_key(
                                dep_id, str(payload.get("api_key") or ""))
                        elif action == "reconnect":
                            dep = manager.reconnect(dep_id)
                        elif action == "stop-app":
                            dep = manager.stop_app(dep_id)
                        elif action == "switch":
                            dep = manager.switch_app(dep_id, str(payload.get("app") or "llm"),
                                                     str(payload.get("preset_key") or ""))
                        elif action == "delete":
                            manager.delete(dep_id)
                            return self._json(200, {"ok": True})
                        elif action == "test":
                            return self._json(200, self._test_llm(dep_id))
                        else:
                            return self._json(404, {"error": f"未知操作: {action}"})
                    except KeyError as exc:
                        return self._json(404, {"error": str(exc)})
                    except ValueError as exc:
                        return self._json(409, {"error": str(exc)})
                    return self._json(200, dep.public(self._base_url()))
                return self._json(404, {"error": f"未知路径: {path}"})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as exc:
                traceback.print_exc()
                self._json(500, {"error": str(exc)})

        def _test_llm(self, dep_id: str) -> Dict[str, Any]:
            dep = manager.get(dep_id)
            if dep is None:
                return {"ok": False, "detail": "部署不存在"}
            if dep.app != "llm" or dep.status != "ready":
                return {"ok": False, "detail": f"部署状态 {dep.status} / 应用 {dep.app}，LLM 就绪后才能测试"}
            t0 = time.time()
            req = urllib.request.Request(
                self._base_url() + "/v1/chat/completions",
                data=json.dumps({"model": dep.model_alias, "max_tokens": 16, "temperature": 0,
                                 "messages": [{"role": "user", "content": "Reply with exactly: OK"}]}).encode("utf-8"),
                headers={"Authorization": f"Bearer {dep.api_key}", "Content-Type": "application/json"},
                method="POST",
            )
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            try:
                with opener.open(req, timeout=120) as r:
                    data = json.loads(r.read().decode("utf-8"))
                text = data["choices"][0]["message"].get("content", "")[:80]
                return {"ok": True, "detail": f"{text!r}（{time.time() - t0:.2f}s，经网关 /v1/chat/completions）"}
            except Exception as exc:
                return {"ok": False, "detail": str(exc)[:300]}

        def _serve_static(self, name: str, content_type: str) -> None:
            file_path = STATIC_DIR / name
            if not file_path.is_file():
                return self._json(500, {"error": f"静态文件缺失: {name}"})
            data = file_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

    return Handler


def serve(host: str = "127.0.0.1", port: int = DEFAULT_WEB_PORT, demo: bool = False,
          open_browser: bool = True, token: str = "") -> int:
    is_local = host in ("127.0.0.1", "localhost", "::1")
    if not is_local and not token:
        token = secrets.token_urlsafe(18)
        print("⚠️  正在监听非本地地址，已自动生成 Web 访问令牌（控制台与部署 API 需要它；"
              "LLM 网关仍用每个部署自己的 API Key）。")
    manager = DeploymentManager(demo=demo)
    server = ThreadingHTTPServer((host, port), make_handler(manager, web_token=token))
    server.daemon_threads = True
    url = f"http://{host}:{port}/" + (f"?token={token}" if token else "")
    print(f"☁️  CloudGPUEasy Web 控制台已启动: {url}")
    print(f"    OpenAI 兼容网关 Base URL: http://{host}:{port}/v1（每个 LLM 部署卡片上有独立 API Key）")
    if demo:
        print("    演示模式：假 GPU 部署，不计费；去掉 --demo 即接真实 Modal/Kaggle/Colab。")
    print("    Ctrl+C 退出控制台（云端部署不会被自动释放，记得在页面里关机省额度）。")
    if open_browser:
        try:
            webbrowser.open(url)
        except Exception:
            pass
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已退出 Web 控制台。")
    finally:
        server.server_close()
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="qwencolab web", description="CloudGPUEasy Web 控制台")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址（默认仅本机 127.0.0.1）")
    parser.add_argument("--port", type=int, default=DEFAULT_WEB_PORT, help=f"端口（默认 {DEFAULT_WEB_PORT}）")
    parser.add_argument("--demo", action="store_true", help="演示模式：假 GPU 预览 UI 与网关，不计费")
    parser.add_argument("--no-browser", action="store_true", help="不自动打开浏览器")
    parser.add_argument("--token", default="", help="Web 访问令牌（非本地监听时必填，未给则自动生成）")
    args = parser.parse_args(argv)
    return serve(host=args.host, port=args.port, demo=args.demo,
                 open_browser=not args.no_browser, token=args.token)


if __name__ == "__main__":
    raise SystemExit(main())
