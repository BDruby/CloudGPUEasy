"""One-click ComfyUI + MiniMax-H3-Image (GGUF, native 4K) backend for Kaggle Dual-T4 & Colab.

Features:
- All-GGUF + FP16 stack compatible with Tesla T4 (Turing sm_75, no BF16/FP8 needed) as well as L4/G4/A100
- Pre-installs ComfyUI + ComfyUI-GGUF + ComfyUI-MultiGPU + ready-to-run T2I/Edit workflows
- Parallel 16-connection HTTP Range download for DiT GGUF + Qwen3-VL-32B Text Encoder GGUF + FP16 VAE
- On Kaggle: runs on free dual T4 x2 (32 GB VRAM) with Cloudflare tunnel + remote `s` shutdown + 0s reattach
- On Colab: runs on L4/G4/A100/T4 with encrypted SSH local port forward to `http://127.0.0.1:8188`
"""

from __future__ import annotations

import json
import os
import re
import secrets
import tempfile
import threading
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from qwencolab_app.accounts import _write_private_json
from qwencolab_app.colab_runner import (
    SshTunnelSupervisor,
    ensure_colab_session,
    run_colab_cmd,
    stop_colab_session,
)
from qwencolab_app.kaggle_backend import (
    CLOUDFLARED_URL,
    KaggleActiveSession,
    build_authenticated_kaggle_api,
    check_kaggle_tunnel_health,
    get_kaggle_account_dir,
)


COMFY_COLAB_SESSION = "comfyui-h3"
COMFY_KAGGLE_SLUG = "qwencolab-comfyui-h3"
COMFY_KAGGLE_TITLE = "QwenColab ComfyUI H3"
COMFY_REMOTE_PORT = 18188
COMFY_DEFAULT_LOCAL_PORT = 8188


@dataclass(frozen=True)
class ImageModelPreset:
    key: str
    name: str
    dit_repo: str
    dit_file: str
    dit_size_gb: float
    te_repo: str
    te_file: str
    te_size_gb: float
    vae_repo: str
    vae_file: str
    vae_size_gb: float
    badge: str
    notes: str
    kind: str = "image"  # "image" | "video"
    audio_vae_repo: str = ""
    audio_vae_file: str = ""
    audio_vae_size_gb: float = 0.0
    lora_repo: str = ""
    lora_file: str = ""
    lora_size_gb: float = 0.0

    @property
    def dit_url(self) -> str:
        return f"https://huggingface.co/{self.dit_repo}/resolve/main/{self.dit_file}"

    @property
    def te_url(self) -> str:
        return f"https://huggingface.co/{self.te_repo}/resolve/main/{self.te_file}"

    @property
    def vae_url(self) -> str:
        return f"https://huggingface.co/{self.vae_repo}/resolve/main/{self.vae_file}"

    @property
    def vae_basename(self) -> str:
        return self.vae_file.rsplit("/", 1)[-1]

    @property
    def audio_vae_url(self) -> str:
        if not self.audio_vae_repo or not self.audio_vae_file:
            return ""
        return f"https://huggingface.co/{self.audio_vae_repo}/resolve/main/{self.audio_vae_file}"

    @property
    def audio_vae_basename(self) -> str:
        return self.audio_vae_file.rsplit("/", 1)[-1] if self.audio_vae_file else ""

    @property
    def lora_url(self) -> str:
        if not self.lora_repo or not self.lora_file:
            return ""
        return f"https://huggingface.co/{self.lora_repo}/resolve/main/{self.lora_file}"

    @property
    def lora_basename(self) -> str:
        return self.lora_file.rsplit("/", 1)[-1] if self.lora_file else ""

    @property
    def total_gb(self) -> float:
        return (
            self.dit_size_gb
            + self.te_size_gb
            + self.vae_size_gb
            + self.audio_vae_size_gb
            + self.lora_size_gb
        )


IMAGE_MODEL_PRESETS: List[ImageModelPreset] = [
    ImageModelPreset(
        key="h3-abiray-q4km",
        name="MiniMax-H3-Image 4K 生图 (Abiray Q4_K_M + 视觉编码器)",
        dit_repo="Abiray/MiniMax-H3-Image-GGUF",
        dit_file="MiniMax-H3-Image-Pruned-Q4_K_M.gguf",
        dit_size_gb=11.57,
        te_repo="pottokao/MiniMax-H3-TextEncoder-16GB-GGUF",
        te_file="MiniMax-H3-TextEncoder-Qwen3VL-32B-11.5G_vis.gguf",
        te_size_gb=12.65,
        vae_repo="Comfy-Org/MiniMax-H3-Image",
        vae_file="vae/minimax_h3_image_vae_fp16.safetensors",
        vae_size_gb=1.17,
        badge="★ 生图双T4首选",
        notes="【原生4K文生图/修图】11.57G DiT + 12.65G 视觉编码器 + 1.17G VAE，6步出图，双卡T4最稳",
        kind="image",
    ),
    ImageModelPreset(
        key="h3-unsloth-q4km",
        name="MiniMax-H3-Image 4K 生图 (Unsloth Q4_K_M)",
        dit_repo="unsloth/MiniMax-H3-Image-GGUF",
        dit_file="minimax_h3_image_pruned-Q4_K_M.gguf",
        dit_size_gb=12.72,
        te_repo="pottokao/MiniMax-H3-TextEncoder-16GB-GGUF",
        te_file="MiniMax-H3-TextEncoder-Qwen3VL-32B-11.5G_vis.gguf",
        te_size_gb=12.65,
        vae_repo="Comfy-Org/MiniMax-H3-Image",
        vae_file="vae/minimax_h3_image_vae_fp16.safetensors",
        vae_size_gb=1.17,
        badge="生图 Unsloth 校准",
        notes="【原生4K文生图/修图】Unsloth Q4_K_M 量化(12.72G)，细节保持略高，适合双卡 T4 / L4 / G4",
        kind="image",
    ),
    ImageModelPreset(
        key="h3-abiray-q3km",
        name="MiniMax-H3-Image 4K 生图 (Abiray Q3_K_M 省显存)",
        dit_repo="Abiray/MiniMax-H3-Image-GGUF",
        dit_file="MiniMax-H3-Image-Pruned-Q3_K_M.gguf",
        dit_size_gb=8.91,
        te_repo="pottokao/MiniMax-H3-TextEncoder-16GB-GGUF",
        te_file="MiniMax-H3-TextEncoder-Qwen3VL-32B-11.5G_vis.gguf",
        te_size_gb=12.65,
        vae_repo="Comfy-Org/MiniMax-H3-Image",
        vae_file="vae/minimax_h3_image_vae_fp16.safetensors",
        vae_size_gb=1.17,
        badge="生图冲4K省显存",
        notes="【原生4K文生图】DiT 仅 8.91G，16GB T4 上留出最大 7GB 采样空间，更容易拉到 3K–4K",
        kind="image",
    ),
    ImageModelPreset(
        key="sulphur3-q4km",
        name="Sulphur 3 无审查视频+立体声配音 (Abiray Q4_K_M + 8步Turbo)",
        dit_repo="Abiray/Sulphur-3-GGUF",
        dit_file="Sulphur-3-Q4_K_M.gguf",
        dit_size_gb=10.77,
        te_repo="Abiray/Qwen3-VL-32B-Instruct-GGUF",
        te_file="Qwen3vl_32b_h3-Q3_K_M.gguf",
        te_size_gb=11.18,
        vae_repo="Comfy-Org/MiniMax-H3",
        vae_file="vae/minimax_h3_video_vae_fp16.safetensors",
        vae_size_gb=4.85,
        audio_vae_repo="Comfy-Org/MiniMax-H3",
        audio_vae_file="vae/minimax_h3_audio_vae_fp32.safetensors",
        audio_vae_size_gb=0.56,
        lora_repo="Comfy-Org/MiniMax-H3",
        lora_file="loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
        lora_size_gb=1.82,
        badge="★ 无审查视频双T4首选",
        notes="【无审查文/图生视频 + 32kHz立体声】预装官方8步Turbo LoRA，双T4跑832×480 3秒约2-4分钟出片",
        kind="video",
    ),
    ImageModelPreset(
        key="sulphur3-q3km",
        name="Sulphur 3 无审查视频+立体声配音 (Abiray Q3_K_M 省显存+8步Turbo)",
        dit_repo="Abiray/Sulphur-3-GGUF",
        dit_file="Sulphur-3-Q3_K_M.gguf",
        dit_size_gb=8.29,
        te_repo="Abiray/Qwen3-VL-32B-Instruct-GGUF",
        te_file="Qwen3vl_32b_h3-Q3_K_M.gguf",
        te_size_gb=11.18,
        vae_repo="Comfy-Org/MiniMax-H3",
        vae_file="vae/minimax_h3_video_vae_fp16.safetensors",
        vae_size_gb=4.85,
        audio_vae_repo="Comfy-Org/MiniMax-H3",
        audio_vae_file="vae/minimax_h3_audio_vae_fp32.safetensors",
        audio_vae_size_gb=0.56,
        lora_repo="Comfy-Org/MiniMax-H3",
        lora_file="loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors",
        lora_size_gb=1.82,
        badge="视频省显存冲720p",
        notes="【无审查视频+配音】主模型仅8.29G，在16GB T4上留足7GB采样显存，更容易拉高到960×544/5秒",
        kind="video",
    ),
]


@dataclass(frozen=True)
class ComfyDeployConfig:
    mode: str  # "kaggle" | "colab"
    preset: ImageModelPreset
    control_token: str = ""
    hf_token: str = ""
    default_width: int = 2048
    default_height: int = 2048
    max_hours: float = 11.5


def get_kaggle_comfy_session_path(username: str) -> Path:
    return get_kaggle_account_dir(username) / "active_comfyui_session.json"


def save_active_kaggle_comfy_session(sess: KaggleActiveSession) -> None:
    _write_private_json(get_kaggle_comfy_session_path(sess.username), asdict(sess))


def load_active_kaggle_comfy_session(username: str) -> Optional[KaggleActiveSession]:
    p = get_kaggle_comfy_session_path(username)
    if not p.is_file():
        return None
    try:
        return KaggleActiveSession(**json.loads(p.read_text(encoding="utf-8")))
    except Exception:
        return None


def clear_active_kaggle_comfy_session(username: str) -> None:
    p = get_kaggle_comfy_session_path(username)
    if p.exists():
        try:
            p.unlink()
        except OSError:
            pass


def check_comfy_health(url: str, timeout: float = 5.0) -> bool:
    try:
        req = urllib.request.Request(
            url.rstrip("/") + "/system_stats",
            headers={"User-Agent": "QwenColab/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def build_ready_t2i_workflow(preset: ImageModelPreset, width: int = 2048, height: int = 2048) -> dict:
    """Build a clean, zero-extra-dependency ComfyUI workflow for MiniMax-H3-Image GGUF + Tiled VAE."""
    return {
        "id": "qwencolab-minimax-h3-t2i-gguf",
        "revision": 0,
        "last_node_id": 10,
        "last_link_id": 10,
        "nodes": [
            {
                "id": 1,
                "type": "UnetLoaderGGUF",
                "pos": [40, 80],
                "size": [340, 60],
                "flags": {},
                "order": 0,
                "mode": 0,
                "inputs": [],
                "outputs": [{"name": "MODEL", "type": "MODEL", "links": [1]}],
                "title": "MiniMax-H3-Image DiT (GGUF)",
                "properties": {"Node name for S&R": "UnetLoaderGGUF"},
                "widgets_values": [preset.dit_file],
            },
            {
                "id": 2,
                "type": "CLIPLoaderGGUF",
                "pos": [40, 190],
                "size": [340, 82],
                "flags": {},
                "order": 1,
                "mode": 0,
                "inputs": [],
                "outputs": [{"name": "CLIP", "type": "CLIP", "links": [2]}],
                "title": "Qwen3-VL-32B MiniMax-H3 Text Encoder (GGUF)",
                "properties": {"Node name for S&R": "CLIPLoaderGGUF"},
                "widgets_values": [preset.te_file, "minimax"],
            },
            {
                "id": 3,
                "type": "VAELoader",
                "pos": [40, 320],
                "size": [340, 60],
                "flags": {},
                "order": 2,
                "mode": 0,
                "inputs": [],
                "outputs": [{"name": "VAE", "type": "VAE", "links": [7]}],
                "title": "MiniMax-H3 VAE (FP16)",
                "properties": {"Node name for S&R": "VAELoader"},
                "widgets_values": [preset.vae_basename],
            },
            {
                "id": 4,
                "type": "MiniMaxH3ImageConditioning",
                "pos": [430, 150],
                "size": [420, 220],
                "flags": {},
                "order": 3,
                "mode": 0,
                "inputs": [{"name": "clip", "type": "CLIP", "link": 2}],
                "outputs": [
                    {"name": "conditioning", "type": "CONDITIONING", "links": [3, 4]},
                    {"name": "latent", "type": "LATENT", "links": [5]},
                ],
                "title": "Prompt & Resolution (最高支持 4096x4096)",
                "properties": {"Node name for S&R": "MiniMaxH3ImageConditioning"},
                "widgets_values": [
                    "A breathtaking cinematic photograph of a neon-lit cyberpunk street in Tokyo after rain, ultra detailed reflections on wet asphalt, dramatic atmospheric lighting, 8k photorealistic masterpiece",
                    width,
                    height,
                ],
            },
            {
                "id": 5,
                "type": "ConditioningZeroOut",
                "pos": [500, 420],
                "size": [240, 30],
                "flags": {},
                "order": 4,
                "mode": 0,
                "inputs": [{"name": "conditioning", "type": "CONDITIONING", "link": 4}],
                "outputs": [{"name": "CONDITIONING", "type": "CONDITIONING", "links": [6]}],
                "properties": {"Node name for S&R": "ConditioningZeroOut"},
            },
            {
                "id": 6,
                "type": "KSampler",
                "pos": [900, 110],
                "size": [320, 262],
                "flags": {},
                "order": 5,
                "mode": 0,
                "inputs": [
                    {"name": "model", "type": "MODEL", "link": 1},
                    {"name": "positive", "type": "CONDITIONING", "link": 3},
                    {"name": "negative", "type": "CONDITIONING", "link": 6},
                    {"name": "latent_image", "type": "LATENT", "link": 5},
                ],
                "outputs": [{"name": "LATENT", "type": "LATENT", "links": [8]}],
                "title": "KSampler (官方 6 步 · CFG=1)",
                "properties": {"Node name for S&R": "KSampler"},
                "widgets_values": [42, "randomize", 6, 1, "euler", "simple", 1],
            },
            {
                "id": 7,
                "type": "VAEDecodeTiled",
                "pos": [1260, 150],
                "size": [260, 150],
                "flags": {},
                "order": 6,
                "mode": 0,
                "inputs": [
                    {"name": "samples", "type": "LATENT", "link": 8},
                    {"name": "vae", "type": "VAE", "link": 7},
                ],
                "outputs": [{"name": "IMAGE", "type": "IMAGE", "links": [9]}],
                "title": "VAE Decode Tiled (防 4K 爆显存)",
                "properties": {"Node name for S&R": "VAEDecodeTiled"},
                "widgets_values": [512, 64, 64, 8],
            },
            {
                "id": 8,
                "type": "SaveImage",
                "pos": [1560, 110],
                "size": [360, 360],
                "flags": {},
                "order": 7,
                "mode": 0,
                "inputs": [{"name": "images", "type": "IMAGE", "link": 9}],
                "outputs": [],
                "properties": {"Node name for S&R": "SaveImage"},
                "widgets_values": ["MiniMax_H3_4K"],
            },
        ],
        "links": [
            [1, 1, 0, 6, 0, "MODEL"],
            [2, 2, 0, 4, 0, "CLIP"],
            [3, 4, 0, 6, 1, "CONDITIONING"],
            [4, 4, 0, 5, 0, "CONDITIONING"],
            [5, 4, 1, 6, 3, "LATENT"],
            [6, 5, 0, 6, 2, "CONDITIONING"],
            [7, 3, 0, 7, 1, "VAE"],
            [8, 6, 0, 7, 0, "LATENT"],
            [9, 7, 0, 8, 0, "IMAGE"],
        ],
        "groups": [],
        "config": {},
        "extra": {},
        "version": 0.4,
    }


def render_comfyui_remote_script(cfg: ComfyDeployConfig) -> str:
    """Render self-contained remote Python script for ComfyUI + MiniMax-H3-Image / Sulphur 3 Video (GGUF)."""
    wf_json = json.dumps(
        build_ready_t2i_workflow(cfg.preset, cfg.default_width, cfg.default_height),
        ensure_ascii=False,
    )
    payload = json.dumps(
        {
            "mode": cfg.mode,
            "kind": cfg.preset.kind,
            "dit_url": cfg.preset.dit_url,
            "dit_file": cfg.preset.dit_file,
            "te_url": cfg.preset.te_url,
            "te_file": cfg.preset.te_file,
            "vae_url": cfg.preset.vae_url,
            "vae_file": cfg.preset.vae_basename,
            "audio_vae_url": cfg.preset.audio_vae_url,
            "audio_vae_file": cfg.preset.audio_vae_basename,
            "lora_url": cfg.preset.lora_url,
            "lora_file": cfg.preset.lora_basename,
            "cloudflared_url": CLOUDFLARED_URL,
            "control_token": cfg.control_token,
            "hf_token": cfg.hf_token,
            "comfy_port": COMFY_REMOTE_PORT,
            "max_hours": cfg.max_hours,
        },
        ensure_ascii=False,
    )

    return f'''# Auto-generated by QwenColab — ComfyUI + MiniMax-H3-Image (GGUF)
import concurrent.futures
import http.client
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CFG = json.loads({payload!r})
WORKFLOW_READY = json.loads({wf_json!r})

BASE_DIR = Path("/tmp/qwencolab_comfy")
COMFY_DIR = BASE_DIR / "ComfyUI"
LOG_PATH = BASE_DIR / "comfyui.log"
PID_PATH = BASE_DIR / "comfyui.pid"
CF_BIN = BASE_DIR / "cloudflared"
COMFY_PORT = int(CFG["comfy_port"])
ROUTER_PORT = COMFY_PORT - 1  # Kaggle control router sits in front of ComfyUI

BASE_DIR.mkdir(parents=True, exist_ok=True)
SHUTDOWN_EVT = threading.Event()


def log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    print(f"[{{ts}}] {{msg}}", flush=True)


def run_cmd(cmd, cwd=None, check=False):
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=check)


def find_nvidia_smi():
    for c in (shutil.which("nvidia-smi"), "/usr/bin/nvidia-smi", "/usr/local/nvidia/bin/nvidia-smi"):
        if c and os.path.isfile(c):
            return c
    return None


def http_headers():
    h = {{"User-Agent": "QwenColab/1.0"}}
    if CFG.get("hf_token"):
        h["Authorization"] = f"Bearer {{CFG['hf_token']}}"
    return h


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
        log(f"Reusing cached {{label}} ({{total/1e9:.2f}} GB)")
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
        while not stop_rep.wait(4.0):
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


def setup_comfyui():
    t0 = time.time()
    if not (COMFY_DIR / "main.py").exists():
        log("Cloning ComfyUI (shallow clone)...")
        tmp_clone = BASE_DIR / "ComfyUI_git_tmp"
        shutil.rmtree(tmp_clone, ignore_errors=True)
        res = run_cmd(["git", "clone", "--depth", "1", "https://github.com/comfyanonymous/ComfyUI.git", str(tmp_clone)])
        if res.returncode != 0:
            raise RuntimeError(f"git clone ComfyUI failed: {{res.stderr}}")
        COMFY_DIR.mkdir(parents=True, exist_ok=True)
        for item in tmp_clone.iterdir():
            dest = COMFY_DIR / item.name
            if item.name == "models" and dest.exists():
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

    log("Installing ComfyUI + GGUF Python dependencies...")
    pip_cmd = [
        sys.executable, "-m", "pip", "install", "-q", "--no-input",
        "gguf", "comfyui-frontend-package", "comfyui-workflow-templates",
        "comfyui-embedded-docs", "torchsde", "einops", "kornia", "spandrel",
        "av", "alembic", "SQLAlchemy", "pydantic-settings", "aiohttp", "yarl",
        "safetensors", "sentencepiece", "protobuf",
    ]
    run_cmd(pip_cmd)
    req_file = COMFY_DIR / "requirements.txt"
    if req_file.exists():
        # Install remaining lightweight deps without reinstalling PyTorch
        reqs = [
            ln.strip() for ln in req_file.read_text().splitlines()
            if ln.strip() and not ln.strip().startswith("#")
            and not ln.strip().lower().startswith(("torch", "torchvision", "torchaudio"))
        ]
        if reqs:
            run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-input"] + reqs)
    log(f"ComfyUI environment ready ({{time.time()-t0:.1f}}s)")


def install_workflows():
    wf_dir = COMFY_DIR / "user" / "default" / "workflows"
    wf_dir.mkdir(parents=True, exist_ok=True)

    if CFG.get("kind") == "video":
        templates = [
            ("video_minimax_h3_t2v.json", "Sulphur3-T2V-Turbo8Step-Ready.json"),
            ("video_minimax_h3_i2v.json", "Sulphur3-I2V-Turbo8Step-Ready.json"),
        ]
        for tpl_name, out_name in templates:
            try:
                url = f"https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/templates/{{tpl_name}}"
                req = urllib.request.Request(url, headers={{"User-Agent": "QwenColab/1.0"}})
                with urllib.request.urlopen(req, timeout=20) as r:
                    wf = json.loads(r.read().decode("utf-8"))

                def _patch_vid_nodes(nodes):
                    for n in nodes:
                        t = n.get("type", "")
                        wv = n.get("widgets_values")
                        if t == "UNETLoader" and isinstance(wv, list) and wv:
                            n["type"] = "UnetLoaderGGUF"
                            n["widgets_values"] = [CFG["dit_file"]]
                        elif t == "CLIPLoader" and isinstance(wv, list) and wv and "qwen3vl_32b" in str(wv[0]).lower():
                            n["type"] = "CLIPLoaderGGUF"
                            n["widgets_values"] = [CFG["te_file"], "minimax"]
                        elif t == "VAELoader" and isinstance(wv, list) and wv:
                            v0 = str(wv[0]).lower()
                            if "audio" in v0 and CFG.get("audio_vae_file"):
                                n["widgets_values"] = [CFG["audio_vae_file"]]
                            else:
                                n["widgets_values"] = [CFG["vae_file"]]
                        elif t == "LoraLoaderModelOnly" and isinstance(wv, list) and wv and CFG.get("lora_file"):
                            n["widgets_values"] = [CFG["lora_file"], 1]
                        elif t == "MiniMaxH3ImageToVideo" and isinstance(wv, list) and len(wv) >= 4:
                            # Use T4-safe default resolution (832x480, 73 frames ~3s) on Kaggle dual-T4
                            if CFG.get("mode") == "kaggle":
                                wv[1] = 832
                                wv[2] = 480
                                wv[3] = 73

                _patch_vid_nodes(wf.get("nodes", []))
                for sg in wf.get("definitions", {{}}).get("subgraphs", []):
                    _patch_vid_nodes(sg.get("nodes", []))

                (wf_dir / out_name).write_text(json.dumps(wf, indent=2, ensure_ascii=False), encoding="utf-8")
            except Exception as exc:
                log(f"Warning: failed to patch template {{tpl_name}}: {{exc}}")
        log("Preloaded Sulphur 3 Video+Audio (8-step Turbo GGUF) workflows into ComfyUI!")
        return

    (wf_dir / "MiniMax-H3-Image-T2I-Ready.json").write_text(
        json.dumps(WORKFLOW_READY, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    # Also fetch official T2I & Image Edit templates and patch loader nodes to our GGUF files
    for fname in ("image_minimax_h3_image_t2i.json", "image_minimax_h3_image_edit.json"):
        try:
            url = f"https://raw.githubusercontent.com/Comfy-Org/workflow_templates/main/templates/{{fname}}"
            req = urllib.request.Request(url, headers={{"User-Agent": "QwenColab/1.0"}})
            with urllib.request.urlopen(req, timeout=15) as r:
                wf = json.loads(r.read().decode("utf-8"))

            def _patch_nodes(nodes):
                for n in nodes:
                    t = n.get("type", "")
                    wv = n.get("widgets_values")
                    if t == "UNETLoader" and isinstance(wv, list) and wv:
                        n["type"] = "UnetLoaderGGUF"
                        n["widgets_values"] = [CFG["dit_file"]]
                    elif t == "CLIPLoader" and isinstance(wv, list) and wv and "qwen3vl_32b" in str(wv[0]).lower():
                        n["type"] = "CLIPLoaderGGUF"
                        n["widgets_values"] = [CFG["te_file"], "minimax"]
                    elif t == "VAELoader" and isinstance(wv, list) and wv:
                        n["widgets_values"] = [CFG["vae_file"]]

            _patch_nodes(wf.get("nodes", []))
            for sg in wf.get("definitions", {{}}).get("subgraphs", []):
                _patch_nodes(sg.get("nodes", []))

            out_name = fname.replace(".json", "_GGUF.json")
            (wf_dir / out_name).write_text(json.dumps(wf, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
    log("Preloaded MiniMax-H3-Image GGUF workflows into ComfyUI!")


def download_all_models():
    models_root = COMFY_DIR / "models"
    dit_dest = models_root / "diffusion_models" / CFG["dit_file"]
    te_dest = models_root / "text_encoders" / CFG["te_file"]
    vae_dest = models_root / "vae" / CFG["vae_file"]
    hdrs = http_headers()
    if CFG.get("audio_vae_url") and CFG.get("audio_vae_file"):
        aud_dest = models_root / "vae" / CFG["audio_vae_file"]
        download_parallel_file(CFG["audio_vae_url"], aud_dest, f"AudioVAE ({{CFG['audio_vae_file']}})", workers=8, headers=hdrs, report_progress=False)
    if CFG.get("lora_url") and CFG.get("lora_file"):
        lora_dest = models_root / "loras" / CFG["lora_file"]
        download_parallel_file(CFG["lora_url"], lora_dest, f"TurboLoRA ({{CFG['lora_file']}})", workers=12, headers=hdrs, report_progress=True)
    download_parallel_file(CFG["vae_url"], vae_dest, f"VAE ({{CFG['vae_file']}})", workers=12, headers=hdrs, report_progress=(CFG.get("kind") == "video"))
    download_parallel_file(CFG["dit_url"], dit_dest, f"DiT ({{CFG['dit_file']}})", workers=16, headers=hdrs, report_progress=True)
    download_parallel_file(CFG["te_url"], te_dest, f"TextEncoder ({{CFG['te_file']}})", workers=16, headers=hdrs, report_progress=True)


def start_kaggle_control_router():
    token = CFG["control_token"]

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        def log_message(self, format, *args): return

        def _handle(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/__qwencolab/shutdown" and self.command == "POST":
                if self.headers.get("X-Control-Token") != token:
                    self.send_response(403); self.end_headers(); return
                body = b'{{"status":"shutting_down"}}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers(); self.wfile.write(body); self.wfile.flush()
                SHUTDOWN_EVT.set()
                return
            if parsed.path == "/__qwencolab/logs" and self.command == "GET":
                if self.headers.get("X-Control-Token") != token:
                    self.send_response(403); self.end_headers(); return
                qs = urllib.parse.parse_qs(parsed.query)
                n = int(qs.get("lines", ["40"])[0])
                txt = "\\n".join(LOG_PATH.read_text(errors="replace").splitlines()[-n:]) if LOG_PATH.exists() else ""
                data = txt.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Connection", "close")
                self.end_headers(); self.wfile.write(data); self.wfile.flush()
                return

            # Note: ComfyUI uses WebSockets (/ws), so for Kaggle cloudflared points directly to ComfyUI
            # and control endpoints run on a dedicated second tunnel OR sidecar. Here we proxy HTTP fallback.
            self.send_response(404); self.end_headers()

        def do_GET(self): self._handle()
        def do_POST(self): self._handle()

    class ReuseServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = ReuseServer(("127.0.0.1", ROUTER_PORT), Handler)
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
    gpu_lines = run_cmd([nvsmi, "--query-gpu=name,memory.total", "--format=csv,noheader"]).stdout.strip().splitlines() if nvsmi else []
    log("GPU hardware: " + " | ".join(gpu_lines))

    # Stop any previous ComfyUI instance on Colab reuse
    run_cmd(["pkill", "-f", "ComfyUI/main.py"])
    time.sleep(0.5)

    # Parallel setup: ComfyUI+nodes + GGUF models (+ cloudflared on Kaggle)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        f_env = pool.submit(setup_comfyui)
        f_mod = pool.submit(download_all_models)
        f_cf = pool.submit(download_parallel_file, CFG["cloudflared_url"], CF_BIN, "cloudflared", 4, None, False) if CFG["mode"] == "kaggle" else None
        f_env.result()
        f_mod.result()
        if f_cf:
            f_cf.result()
            os.chmod(CF_BIN, 0o755)

    install_workflows()

    # Build ComfyUI command (auto lowvram on single 16GB T4, normalvram on dual-T4 / 24GB+)
    cmd = [
        sys.executable,
        str(COMFY_DIR / "main.py"),
        "--listen", "127.0.0.1",
        "--port", str(COMFY_PORT),
        "--preview-method", "auto",
        "--dont-print-server",
    ]
    if len(gpu_lines) == 1 and "T4" in gpu_lines[0]:
        cmd.append("--lowvram")

    log("Starting ComfyUI server...")
    log_f = open(LOG_PATH, "w", encoding="utf-8")
    comfy_proc = subprocess.Popen(
        cmd,
        cwd=str(COMFY_DIR),
        stdout=log_f,
        stderr=subprocess.STDOUT,
        start_new_session=(CFG["mode"] == "colab"),
    )
    PID_PATH.write_text(str(comfy_proc.pid), encoding="utf-8")

    # Wait for ComfyUI /system_stats -> 200 OK
    t_wait = time.time()
    while time.time() - t_wait < 180:
        if comfy_proc.poll() is not None:
            tail = LOG_PATH.read_text(errors="replace")[-2500:]
            raise RuntimeError(f"ComfyUI exited unexpectedly (code={{comfy_proc.returncode}}):\\n{{tail}}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{{COMFY_PORT}}/system_stats", timeout=3) as r:
                if r.status == 200:
                    log(f"ComfyUI is READY! (total setup {{time.time()-t0:.1f}}s)")
                    break
        except Exception:
            pass
        time.sleep(1.5)
    else:
        tail = LOG_PATH.read_text(errors="replace")[-2500:]
        raise RuntimeError(f"ComfyUI startup timed out:\\n{{tail}}")

    if CFG["mode"] == "colab":
        print("QWENCOLAB_COMFY_READY", flush=True)
        return

    # Kaggle mode: expose ComfyUI directly via cloudflared (preserves native WebSockets!)
    # AND expose a tiny control tunnel for remote `s` shutdown + `l` logs.
    ctrl_srv = start_kaggle_control_router()
    url_re = re.compile(r"https://[a-zA-Z0-9-]+\\.trycloudflare\\.com")

    def _start_cf(target_port: int, label: str):
        p = subprocess.Popen(
            [str(CF_BIN), "tunnel", "--url", f"http://127.0.0.1:{{target_port}}", "--no-autoupdate"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        found = None
        reg = False
        assert p.stdout is not None
        ts = time.time()
        while time.time() - ts < 60:
            ln = p.stdout.readline()
            if not ln:
                if p.poll() is not None:
                    break
                time.sleep(0.2)
                continue
            if not found:
                m = url_re.search(ln)
                if m:
                    found = m.group(0)
            if "Registered tunnel connection" in ln:
                reg = True
                if found:
                    break
        if not found:
            raise RuntimeError(f"Failed to start cloudflared for {{label}}")
        time.sleep(2.0 if reg else 4.0)
        return p, found

    log("Starting Cloudflare encrypted tunnel for ComfyUI WebUI (WebSockets enabled)...")
    cf_ui, ui_url = _start_cf(COMFY_PORT, "ComfyUI")
    cf_ctrl, ctrl_url = _start_cf(ROUTER_PORT, "Control")

    print(f"QWENCOLAB_COMFY_URL={{ui_url}}", flush=True)
    print(f"QWENCOLAB_CTRL_URL={{ctrl_url}}", flush=True)
    log(f"ComfyUI + MiniMax-H3-Image ready! Total cold start {{time.time()-t0:.1f}}s.")

    max_sec = float(CFG.get("max_hours", 11.5)) * 3600.0
    t_serve = time.time()
    try:
        while not SHUTDOWN_EVT.wait(5.0):
            if comfy_proc.poll() is not None:
                log("ComfyUI exited, ending Kaggle session.")
                break
            if time.time() - t_serve >= max_sec:
                log("Reached max runtime limit, shutting down Kaggle GPU.")
                break
    finally:
        log("Shutting down ComfyUI and releasing Kaggle GPU...")
        for p in (cf_ui, cf_ctrl, comfy_proc):
            try:
                p.terminate()
                p.wait(timeout=5)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
        try:
            ctrl_srv.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
'''


def deploy_comfyui_on_colab(
    email: str,
    gpu_key: str,
    cfg: ComfyDeployConfig,
    on_line: Optional[Callable[[str], None]] = None,
) -> None:
    ensure_colab_session(
        email,
        COMFY_COLAB_SESSION,
        gpu_key,
        alloc_timeout_sec=120,
        on_line=on_line,
    )
    script = render_comfyui_remote_script(cfg)
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(script)
        tmp_path = f.name
    try:
        res = run_colab_cmd(
            email,
            ["exec", "-s", COMFY_COLAB_SESSION, "--timeout", "0", "-f", tmp_path],
            stream=True,
            on_line=on_line,
        )
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
    if res.returncode != 0 or "QWENCOLAB_COMFY_READY" not in res.stdout:
        raise RuntimeError(f"Colab ComfyUI 部署未完成 (exit={res.returncode})，请检查上方日志。")


def check_colab_comfy_running(email: str) -> bool:
    code = (
        "import urllib.request\n"
        f"try:\n"
        f"    r = urllib.request.urlopen('http://127.0.0.1:{COMFY_REMOTE_PORT}/system_stats', timeout=3)\n"
        "    print('COMFY_OK' if r.status == 200 else 'COMFY_NO')\n"
        "except Exception:\n"
        "    print('COMFY_NO')\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        tmp = f.name
    try:
        res = run_colab_cmd(
            email,
            ["exec", "-s", COMFY_COLAB_SESSION, "--timeout", "12", "-f", tmp],
            timeout=20,
            extra_env={"COLAB_CLI_REQUEST_TIMEOUT": "12"},
        )
        return "COMFY_OK" in res.stdout
    except Exception:
        return False
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def fetch_colab_comfy_logs(email: str, lines: int = 35) -> str:
    code = (
        "from pathlib import Path\n"
        "p = Path('/tmp/qwencolab_comfy/comfyui.log')\n"
        "print('\\n'.join(p.read_text(errors='replace').splitlines()[-" + str(int(lines)) + ":]) if p.exists() else '(暂无日志)')\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        tmp = f.name
    try:
        res = run_colab_cmd(email, ["exec", "-s", COMFY_COLAB_SESSION, "--timeout", "15", "-f", tmp], timeout=22)
        return (res.stdout or res.stderr).strip()
    except Exception as exc:
        return f"(拉取日志失败: {exc})"
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


class ColabComfyTunnelSupervisor(SshTunnelSupervisor):
    """Direct SSH port-forward for ComfyUI (supports native WebSockets on 127.0.0.1:<local_port>)."""

    def __init__(
        self,
        email: str,
        local_port: int = COMFY_DEFAULT_LOCAL_PORT,
        on_event: Optional[Callable[[str], None]] = None,
    ) -> None:
        super().__init__(
            email=email,
            session_name=COMFY_COLAB_SESSION,
            local_port=local_port,
            remote_port=COMFY_REMOTE_PORT,
            on_event=on_event,
        )
        # Bind SSH -L directly on local_port (no LLM JSON proxy needed for ComfyUI WebSockets!)
        self.tunnel_port = local_port

    def _check_health(self, timeout: float = 3.0) -> bool:
        import http.client
        conn = None
        try:
            conn = http.client.HTTPConnection("127.0.0.1", self.local_port, timeout=timeout)
            conn.request("GET", "/system_stats")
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

    def start(self, wait_ready_seconds: float = 30.0) -> bool:
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        deadline = time.time() + wait_ready_seconds
        while time.time() < deadline:
            if self._check_health(timeout=2.0):
                self.connected = True
                return True
            time.sleep(0.5)
        return False

    def stop(self) -> None:
        self._stop_evt.set()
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


def deploy_comfyui_on_kaggle(
    username: str,
    cfg: ComfyDeployConfig,
    on_line: Optional[Callable[[str], None]] = None,
) -> Tuple[str, str, str]:
    """Push ComfyUI Kaggle dual-T4 kernel and return (kernel_ref, ui_url, ctrl_url)."""
    api = build_authenticated_kaggle_api(username)
    kernel_ref = f"{username}/{COMFY_KAGGLE_SLUG}"
    script_src = render_comfyui_remote_script(cfg)

    with tempfile.TemporaryDirectory(prefix="qwencolab_comfy_") as tmpdir:
        tmp_path = Path(tmpdir)
        (tmp_path / "run_comfyui_h3.py").write_text(script_src, encoding="utf-8")
        meta = {
            "id": kernel_ref,
            "title": COMFY_KAGGLE_TITLE,
            "code_file": "run_comfyui_h3.py",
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
                    f"Kaggle 并发 GPU 任务数已满 (上限 2 个): {err_txt}\n"
                    f"请在 kaggle.com 左下角 Active Events 停掉旧任务后再试。"
                )
            raise RuntimeError(f"Kaggle 推送 ComfyUI 内核失败: {err_txt}")
        if on_line:
            ver = getattr(resp, "version_number", "")
            on_line(f"已提交 Kaggle 双卡 ComfyUI 任务 (v{ver}): https://www.kaggle.com/code/{kernel_ref}")

    ui_url: Optional[str] = None
    ctrl_url: Optional[str] = None
    remote_error: Optional[str] = None
    ui_re = re.compile(r"QWENCOLAB_COMFY_URL=(https://[a-zA-Z0-9-]+\.trycloudflare\.com)")
    ctrl_re = re.compile(r"QWENCOLAB_CTRL_URL=(https://[a-zA-Z0-9-]+\.trycloudflare\.com)")

    t_push = time.time()
    last_beat = 0.0
    deadline = t_push + 900  # 15 min max for queue + ~25GB download + pip setup

    while time.time() < deadline and not (ui_url and ctrl_url):
        try:
            st = api.kernels_status(kernel_ref)
            st_str = str(getattr(st, "status", st)).upper()
            fail_msg = getattr(st, "failure_message", "") or ""
            if "ERROR" in st_str or "CANCEL" in st_str:
                raise RuntimeError(f"Kaggle ComfyUI 运行失败 ({st_str}): {remote_error or fail_msg}")
            if "QUEUED" in st_str:
                now = time.time()
                if on_line and now - last_beat >= 15.0:
                    last_beat = now
                    on_line(f"[QUEUED] Kaggle 正在排队分配双卡 T4... 已等待 {int(now - t_push)}s")
                time.sleep(5.0)
                continue
        except RuntimeError:
            raise
        except Exception:
            pass

        try:
            for ev in api.kernels_logs_stream(kernel_ref):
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
                        remote_error = line.split("QWENCOLAB_ERROR=", 1)[1].strip()
                    m1 = ui_re.search(line)
                    if m1:
                        ui_url = m1.group(1)
                        continue
                    m2 = ctrl_re.search(line)
                    if m2:
                        ctrl_url = m2.group(1)
                        continue
                    if on_line and (line.startswith("[") or "Error" in line or "Traceback" in line):
                        on_line(line)
                if ui_url and ctrl_url:
                    break
        except Exception:
            time.sleep(4.0)

        if not (ui_url and ctrl_url):
            try:
                st = api.kernels_status(kernel_ref)
                st_str = str(getattr(st, "status", st)).upper()
                if "COMPLETE" in st_str or "ERROR" in st_str or "CANCEL" in st_str:
                    raise RuntimeError(f"Kaggle ComfyUI 已结束 ({st_str}): {remote_error or getattr(st, 'failure_message', '')}")
            except RuntimeError:
                raise
            except Exception:
                pass
            time.sleep(3.0)

    if not ui_url:
        raise RuntimeError("等待 Kaggle ComfyUI 启动超时。")

    save_active_kaggle_comfy_session(
        KaggleActiveSession(
            username=username,
            kernel_ref=kernel_ref,
            tunnel_url=ui_url,
            control_token=f"{ctrl_url or ''}|{cfg.control_token}",
            model_alias=cfg.preset.key,
            model_name=cfg.preset.name,
            ctx_size=cfg.default_width,
            api_key="",
            started_at=time.time(),
        )
    )

    if on_line:
        on_line(f"收到 ComfyUI 地址 {ui_url}，等待 Cloudflare DNS/TLS 生效（约 5–15s）...")
    time.sleep(5.0)
    t_w = time.time()
    while time.time() - t_w < 90:
        if check_comfy_health(ui_url, timeout=5.0):
            return kernel_ref, ui_url, ctrl_url or ""
        time.sleep(3.0)

    raise RuntimeError(f"ComfyUI 地址 {ui_url} 健康检查超时，请稍后重试秒连。")


def shutdown_kaggle_comfy_remote(sess: KaggleActiveSession) -> Tuple[bool, str]:
    ctrl_url, token = ("", "")
    if "|" in sess.control_token:
        ctrl_url, token = sess.control_token.split("|", 1)
    if not ctrl_url or not token:
        clear_active_kaggle_comfy_session(sess.username)
        return False, "缺少远端控制地址，请在 Kaggle Active Events 手动停止"
    try:
        req = urllib.request.Request(
            ctrl_url.rstrip("/") + "/__qwencolab/shutdown",
            data=b"{}",
            headers={"X-Control-Token": token, "Content-Type": "application/json", "User-Agent": "QwenColab/1.0"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=12) as r:
            msg = r.read().decode("utf-8", errors="replace")
        clear_active_kaggle_comfy_session(sess.username)
        return True, msg or "OK"
    except Exception as exc:
        clear_active_kaggle_comfy_session(sess.username)
        return False, str(exc)


def fetch_kaggle_comfy_logs(sess: KaggleActiveSession, lines: int = 40) -> str:
    ctrl_url, token = ("", "")
    if "|" in sess.control_token:
        ctrl_url, token = sess.control_token.split("|", 1)
    if not ctrl_url or not token:
        return "(无远端日志控制通道)"
    try:
        req = urllib.request.Request(
            ctrl_url.rstrip("/") + f"/__qwencolab/logs?lines={int(lines)}",
            headers={"X-Control-Token": token, "User-Agent": "QwenColab/1.0"},
        )
        with urllib.request.urlopen(req, timeout=15) as r:
            return r.read().decode("utf-8", errors="replace").strip()
    except Exception as exc:
        return f"(拉取 ComfyUI 日志失败: {exc})"
