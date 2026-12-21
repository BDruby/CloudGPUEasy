"""Curated Qwen4 (35B-A3B MoE) & legacy Qwen3.6/3.8 uncensored GGUF models, GPU profiles, and llama.cpp resolver."""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass
from typing import List, Optional, Tuple


DEFAULT_MODEL_ALIAS = "qwen3.8-27b-uncensored"  # Keep stable alias so ~/.codex/config.toml needs zero edits!
DEFAULT_API_KEY = "sk-colab-qwen"
DEFAULT_LOCAL_PORT = 8080
# Colab's own internal Jupyter/proxy server occupies port 8080 inside the VM,
# so llama-server binds 18080 remotely while SSH forwards it to local 8080.
DEFAULT_REMOTE_PORT = 18080

# Known-good fallback release supporting native Qwen4 + PLE + MTP and Muse-Glimmer 1.5 + DFlash-2.
FALLBACK_LLAMA_TAG = "b13559"
FALLBACK_LLAMA_CUDA = "12.8"


@dataclass(frozen=True)
class ModelPreset:
    key: str
    name: str
    repo_id: str
    filename: str
    quant: str
    size_gb: float
    min_vram_gb: int
    recommended_for: Tuple[str, ...]
    badge: str
    notes: str
    has_mtp: bool = False
    speed_hint_t4: str = ""
    speed_hint_fast_gpu: str = ""
    extra_files: Tuple[str, ...] = ()
    is_qwen4: bool = False
    vram_weight_gb: float = 0.0  # GPU weight footprint excluding CPU/mmap PLE table; 0 -> size_gb
    is_muse_glimmer: bool = False
    draft_repo_id: str = ""
    draft_filename: str = ""
    draft_size_gb: float = 0.0
    draft_n_max: int = 8
    lora_repo_id: str = ""
    lora_filename: str = ""

    @property
    def download_url(self) -> str:
        return f"https://huggingface.co/{self.repo_id}/resolve/main/{self.filename}"

    @property
    def local_filename(self) -> str:
        return self.filename.rsplit("/", 1)[-1]

    @property
    def draft_download_url(self) -> str:
        if not self.draft_repo_id or not self.draft_filename:
            return ""
        return f"https://huggingface.co/{self.draft_repo_id}/resolve/main/{self.draft_filename}"

    @property
    def draft_local_filename(self) -> str:
        return self.draft_filename.rsplit("/", 1)[-1] if self.draft_filename else ""

    @property
    def lora_download_url(self) -> str:
        if not self.lora_repo_id or not self.lora_filename:
            return ""
        return f"https://huggingface.co/{self.lora_repo_id}/resolve/main/{self.lora_filename}"

    @property
    def lora_local_filename(self) -> str:
        return self.lora_filename.rsplit("/", 1)[-1] if self.lora_filename else ""

    @property
    def total_download_gb(self) -> float:
        return self.size_gb + self.draft_size_gb

    @property
    def extra_downloads(self) -> List[Tuple[str, str]]:
        return [
            (f"https://huggingface.co/{self.repo_id}/resolve/main/{ef}", ef.rsplit("/", 1)[-1])
            for ef in self.extra_files
        ]

    @property
    def effective_vram_gb(self) -> float:
        return (self.vram_weight_gb if self.vram_weight_gb > 0 else self.size_gb) + self.draft_size_gb


@dataclass(frozen=True)
class GpuProfile:
    key: str          # Passed to `colab new --gpu` (uppercase: L4, A100, H100, T4, G4)
    label: str
    vram_gb: int
    default_ctx: int
    recommended_model_key: str
    tier_note: str
    kv_cache_type: str = "q8_0"


GPU_PROFILES: List[GpuProfile] = [
    GpuProfile(
        key="L4",
        label="NVIDIA L4 (24 GB VRAM)",
        vram_gb=24,
        default_ctx=65536,
        recommended_model_key="qwen4-sc117-iq4xs",
        tier_note="★ 货源充足、额度省 · 跑 Qwen4-35B-A3B 可飙 65-95 t/s + 64K（查表层自动走 53G 内存）",
    ),
    GpuProfile(
        key="G4",
        label="NVIDIA G4 / RTX PRO 6000 (96 GB VRAM)",
        vram_gb=96,
        default_ctx=131072,
        recommended_model_key="qwen4-openunc-q6k",
        tier_note="★ 顶配旗舰 · 96GB 超大显存全塞 Qwen4 Q6_K 近无损 + 查表层，飙 150-220 t/s",
    ),
    GpuProfile(
        key="A100",
        label="NVIDIA A100 (40/80 GB VRAM)",
        vram_gb=40,
        default_ctx=131072,
        recommended_model_key="qwen4-sc117-q4km",
        tier_note="高带宽 128K · Qwen4-35B-A3B 飙 140-200 t/s（高峰期较难抢）",
    ),
    GpuProfile(
        key="H100",
        label="NVIDIA H100 (80 GB VRAM)",
        vram_gb=80,
        default_ctx=131072,
        recommended_model_key="qwen4-openunc-q6k",
        tier_note="旗舰极速推理（仅部分订阅/区域开放）",
    ),
    GpuProfile(
        key="T4",
        label="NVIDIA T4 (16 GB VRAM)",
        vram_gb=16,
        default_ctx=16384,
        recommended_model_key="rvn-iq3m",
        tier_note="免费账号/保底可用 · 单卡 16G 仅够旧 27B IQ3_M（要免费跑 Qwen4 请选 Kaggle 双卡 T4！）",
    ),
]


MODEL_PRESETS: List[ModelPreset] = [
    # --- Muse-Glimmer 1.5 (30B Dense, DeepSWE 74.1%, 1M ctx + DFlash-2) ---
    ModelPreset(
        key="muse-glimmer-15-ac-iq4xs",
        name="Muse-Glimmer-1.5-30B 无审查 + DFlash-2 (AtomicChat IQ4_XS · 新主力)",
        repo_id="AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF",
        filename="Muse-Glimmer-1.5-30B-Uncensored-IQ4_XS.gguf",
        quant="IQ4_XS+DFlash2",
        size_gb=15.22,
        min_vram_gb=20,
        recommended_for=("L4", "A10", "NvidiaTeslaT4"),
        badge="★ Muse1.5 L4新主力",
        notes="【无审查0拒答·代码霸主】DeepSWE 74.1% 碾压 Qwen4(61.8%)！imatrix 量化比 Q4_K_M 更小更准，配 DFlash-2 合计仅 17.1G 全进 L4 显存+128K",
        is_muse_glimmer=True,
        draft_repo_id="unsloth/Muse-Glimmer-1.5-30B-GGUF",
        draft_filename="dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
        draft_size_gb=1.88,
        draft_n_max=8,
        speed_hint_t4="🚀 ~40-70 t/s",
        speed_hint_fast_gpu="🚀 100-180+ t/s",
    ),
    ModelPreset(
        key="muse-glimmer-15-ac-q6k",
        name="Muse-Glimmer-1.5-30B 无审查旗舰 + DFlash-2 (AtomicChat Q6_K)",
        repo_id="AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF",
        filename="Muse-Glimmer-1.5-30B-Uncensored-Q6_K.gguf",
        quant="Q6_K+DFlash2",
        size_gb=22.87,
        min_vram_gb=28,
        recommended_for=("L40S", "A100-40GB", "A100-80GB", "G4", "RTX-PRO-6000", "H100"),
        badge="★ Muse1.5 大卡旗舰",
        notes="【无审查近无损·Top-1 96.85%】L40S 48G / A100 / 96G 全显存直出 + DFlash-2，DeepSWE 74.1% 满血体验",
        is_muse_glimmer=True,
        draft_repo_id="unsloth/Muse-Glimmer-1.5-30B-GGUF",
        draft_filename="dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
        draft_size_gb=1.88,
        draft_n_max=8,
        speed_hint_t4="⚠️ 需 ≥28G 显存",
        speed_hint_fast_gpu="🚀 90-160+ t/s",
    ),
    ModelPreset(
        key="muse-glimmer-15-ac-q4km",
        name="Muse-Glimmer-1.5-30B 无审查 + DFlash-2 (AtomicChat Q4_K_M)",
        repo_id="AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF",
        filename="Muse-Glimmer-1.5-30B-Uncensored-Q4_K_M.gguf",
        quant="Q4_K_M+DFlash2",
        size_gb=16.94,
        min_vram_gb=22,
        recommended_for=("L40S", "A100-40GB", "NvidiaTeslaT4"),
        badge="Muse1.5 Q4_K_M",
        notes="【无审查标准 K-quant】16.9G 主权重 + 1.9G DFlash-2，适合偏好传统 Q4_K_M 的 24G-48G 卡",
        is_muse_glimmer=True,
        draft_repo_id="unsloth/Muse-Glimmer-1.5-30B-GGUF",
        draft_filename="dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
        draft_size_gb=1.88,
        draft_n_max=8,
        speed_hint_t4="🚀 ~38-65 t/s",
        speed_hint_fast_gpu="🚀 100-170+ t/s",
    ),
    ModelPreset(
        key="muse-glimmer-15-unsloth-q4kxl-unc",
        name="Muse-Glimmer-1.5-30B Unsloth UD-Q4_K_XL + 无审查 LoRA + DFlash-2",
        repo_id="unsloth/Muse-Glimmer-1.5-30B-GGUF",
        filename="Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf",
        quant="UD-Q4_K_XL+DFlash2",
        size_gb=15.69,
        min_vram_gb=21,
        recommended_for=("L4", "A10", "L40S"),
        badge="Unsloth动态+0拒答",
        notes="【Unsloth 动态量化 + AtomicChat 去拒答 LoRA】15.7G 主权重 + 0.01G rank-1 LoRA + DFlash-2，无损叠加去审查",
        is_muse_glimmer=True,
        draft_repo_id="unsloth/Muse-Glimmer-1.5-30B-GGUF",
        draft_filename="dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf",
        draft_size_gb=1.88,
        draft_n_max=8,
        lora_repo_id="AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF",
        lora_filename="Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf",
        speed_hint_t4="🚀 ~40-68 t/s",
        speed_hint_fast_gpu="🚀 100-175+ t/s",
    ),
    # --- Qwen4-35B-A3B MoE (Native Chinese & ultra-fast 3B active MoE) ---
    ModelPreset(
        key="qwen4-sc117-q4km",
        name="Qwen4-35B-A3B 无审查 + 原生 MTP (SC117 UD-Q4_K_M · 新一代主力)",
        repo_id="SC117/Qwen4-35B-A3B-abliterated-UD-GGUF",
        filename="UD-Q4_K_M/Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00001-of-00002.gguf",
        extra_files=("UD-Q4_K_M/Qwen4-35B-A3B-abliterated-UD-Q4_K_M-00002-of-00002.gguf",),
        quant="UD-Q4_K_M+MTP",
        size_gb=32.77,
        vram_weight_gb=22.04,
        min_vram_gb=24,
        recommended_for=("NvidiaTeslaT4", "L40S", "A100", "A100-40GB", "G4", "H100"),
        badge="★ Qwen4 双T4首选",
        notes="【无审查·全面替代 Qwen3.8】DeepSWE 61.8% 暴打旧 27B + 内置原生 MTP；22G 主权重全进双 T4，10.7G 查表走 mmap，快 6-8 倍",
        has_mtp=True,
        is_qwen4=True,
        speed_hint_t4="🚀 70-110 t/s",
        speed_hint_fast_gpu="🚀 150-220 t/s",
    ),
    ModelPreset(
        key="qwen4-unsloth-q4km",
        name="Qwen4-35B-A3B 官方原版 + 原生 MTP (Unsloth UD-Q4_K_M)",
        repo_id="unsloth/Qwen4-35B-A3B-GGUF",
        filename="UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf",
        extra_files=("UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf",),
        quant="UD-Q4_K_M+MTP",
        size_gb=32.77,
        vram_weight_gb=22.04,
        min_vram_gb=24,
        recommended_for=("NvidiaTeslaT4", "L40S", "A100", "A100-40GB", "G4", "H100"),
        badge="Qwen4 官方原版",
        notes="【常规安全·千万下载官方版】Unsloth Dynamic v3.1 量化 + 内置 MTP，纯写代码最高精度（保留常规安全限制）",
        has_mtp=True,
        is_qwen4=True,
        speed_hint_t4="🚀 70-110 t/s",
        speed_hint_fast_gpu="🚀 150-220 t/s",
    ),
    ModelPreset(
        key="qwen4-sc117-iq4xs",
        name="Qwen4-35B-A3B 无审查 + 原生 MTP (SC117 UD-IQ4_XS · L4 24G 首选)",
        repo_id="SC117/Qwen4-35B-A3B-abliterated-UD-GGUF",
        filename="UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00001-of-00002.gguf",
        extra_files=("UD-IQ4_XS/Qwen4-35B-A3B-abliterated-UD-IQ4_XS-00002-of-00002.gguf",),
        quant="UD-IQ4_XS+MTP",
        size_gb=29.84,
        vram_weight_gb=19.11,
        min_vram_gb=22,
        recommended_for=("L4", "A10", "NvidiaTeslaT4"),
        badge="★ Qwen4 L4 首选",
        notes="【无审查·L4 24GB 满血版】19.1G 主权重轻松装进 L4 + 留足 64K 缓存，10.7G 查表层走大内存/mmap，内置 MTP",
        has_mtp=True,
        is_qwen4=True,
        speed_hint_t4="🚀 75-115 t/s",
        speed_hint_fast_gpu="🚀 160-230 t/s",
    ),
    ModelPreset(
        key="qwen4-unsloth-iq4xs",
        name="Qwen4-35B-A3B 官方原版 + 原生 MTP (Unsloth UD-IQ4_XS · L4 24G)",
        repo_id="unsloth/Qwen4-35B-A3B-GGUF",
        filename="UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
        extra_files=("UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",),
        quant="UD-IQ4_XS+MTP",
        size_gb=29.84,
        vram_weight_gb=19.11,
        min_vram_gb=22,
        recommended_for=("L4", "A10", "NvidiaTeslaT4"),
        badge="Qwen4 L4 原版",
        notes="【常规安全·L4 省显存原版】19.1G 主权重进 L4 + 64K 上下文，兼顾极速与 Unsloth 4-bit 精度",
        has_mtp=True,
        is_qwen4=True,
        speed_hint_t4="🚀 75-115 t/s",
        speed_hint_fast_gpu="🚀 160-230 t/s",
    ),
    ModelPreset(
        key="qwen4-openunc-q6k",
        name="Qwen4-35B-A3B 无审查近无损旗舰 (OpenUncensored Q6_K · G4/H100)",
        repo_id="OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF",
        filename="Qwen4-35B-A3B-Uncensored-Q6_K.gguf",
        quant="Q6_K",
        size_gb=47.51,
        vram_weight_gb=47.51,
        min_vram_gb=56,
        recommended_for=("G4", "RTX-PRO-6000", "A100-80GB", "H100"),
        badge="★ G4 96G 顶配无损",
        notes="【无审查·6-bit 顶配旗舰】243万下载 OpenUncensored 配方，G4 96GB / H100 80GB 全显存直出不卸载",
        has_mtp=False,
        is_qwen4=True,
        speed_hint_t4="⚠️ 仅限 G4/H100",
        speed_hint_fast_gpu="🚀 140-200 t/s",
    ),
    ModelPreset(
        key="qwen4-openunc-q4km",
        name="Qwen4-35B-A3B 无审查单文件 (OpenUncensored Q4_K_M)",
        repo_id="OpenUncensored/Qwen4-35B-A3B-Uncensored-GGUF",
        filename="Qwen4-35B-A3B-Uncensored-Q4_K_M.gguf",
        quant="Q4_K_M",
        size_gb=33.53,
        vram_weight_gb=22.00,
        min_vram_gb=24,
        recommended_for=("NvidiaTeslaT4", "L40S", "A100", "A100-40GB", "G4", "H100"),
        badge="Qwen4 单文件稳健",
        notes="【无审查·243万下载单文件】与 ggml-org 官方同配方 imatrix 校准（无内置 MTP 头，作为稳健备选）",
        has_mtp=False,
        is_qwen4=True,
        speed_hint_t4="🚀 55-80 t/s",
        speed_hint_fast_gpu="🚀 120-160 t/s",
    ),
    ModelPreset(
        key="qwen4-heretic-iq3m",
        name="Qwen4-35B-A3B Heretic 无审查轻显存 (IQ3_M · 25.8G 单文件)",
        repo_id="synthetic0x/Qwen4-35B-A3B-Heretic-GGUF",
        filename="Qwen4-35B-A3B-Heretic-IQ3_M.gguf",
        quant="IQ3_M",
        size_gb=25.83,
        vram_weight_gb=15.50,
        min_vram_gb=18,
        recommended_for=("L4", "A10", "NvidiaTeslaT4"),
        badge="Qwen4 轻显存 3-bit",
        notes="【无审查·105万下载 Heretic】主权重仅 ~15.5G，适合 L4 超大上下文或 Kaggle 留足磁盘空间",
        has_mtp=False,
        is_qwen4=True,
        speed_hint_t4="🚀 60-85 t/s",
        speed_hint_fast_gpu="🚀 130-170 t/s",
    ),
    # --- Legacy Qwen3.6 / Qwen3.8 fallbacks ---
    ModelPreset(
        key="qwen36-35b-a3b-heretic-q4km",
        name="[旧代备选] Qwen3.6-35B-A3B 无审查 + 原生 MTP (Q4_K_M)",
        repo_id="llmfan46/Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-GGUF",
        filename="Qwen3.6-35B-A3B-uncensored-heretic-Native-MTP-Preserved-Q4_K_M.gguf",
        quant="Q4_K_M+MTP",
        size_gb=20.28,
        min_vram_gb=24,
        recommended_for=(),
        badge="旧代 3.6 省盘备选",
        notes="【仅 20.3G 不带 PLE 查表】磁盘占用比 Qwen4 少 12G，适合在 Kaggle Hub 同时缓存多个模型时备选",
        has_mtp=True,
        speed_hint_t4="🚀 80-110 t/s",
        speed_hint_fast_gpu="🚀 150+ t/s",
    ),
    ModelPreset(
        key="rvn-q4km-mtp",
        name="[旧代备选] Qwen3.8-27B RVN 无审查 + MTP (Q4_K_M · 稠密 27B)",
        repo_id="0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF",
        filename="RVN-Q4_K_M-multilingual-mtp.gguf",
        quant="Q4_K_M+MTP",
        size_gb=17.00,
        min_vram_gb=22,
        recommended_for=(),
        badge="旧代 3.8 稠密备选",
        notes="【稠密 27B】纯学术题 (GPQA) 略高于 Qwen4，但代码/Agent 能力与速度均已被 Qwen4-35B-A3B 全面超越",
        has_mtp=True,
        speed_hint_t4="⚡ 18-25 t/s",
        speed_hint_fast_gpu="🚀 100-140 t/s",
    ),
    ModelPreset(
        key="rvn-iq3m",
        name="[免费单卡 T4 专享] Qwen3.8-27B RVN 无审查 (IQ3_M · 12.6G)",
        repo_id="0bserverx/Qwen3.8-27B-Heretic-Abliterated-Uncensored-GGUF",
        filename="RVN-IQ3_M-multilingual.gguf",
        quant="IQ3_M",
        size_gb=12.58,
        min_vram_gb=15,
        recommended_for=("T4",),
        badge="单卡 T4 16GB 保底",
        notes="【16GB 单卡保底】12.58GB 刚好全显存装进免费 Colab 单卡 T4（免费跑 Qwen4 建议直接用 Kaggle 双卡 T4）",
        speed_hint_t4="🐢 13-16 t/s",
        speed_hint_fast_gpu="🚀 80-100 t/s",
    ),
]


def get_gpu_profile(gpu_key: str) -> GpuProfile:
    key_up = gpu_key.upper()
    for p in GPU_PROFILES:
        if p.key == key_up:
            return p
    return GPU_PROFILES[0]


def get_model_preset(key: str) -> Optional[ModelPreset]:
    for m in MODEL_PRESETS:
        if m.key == key:
            return m
    return None


@dataclass(frozen=True)
class LlamaReleaseAssets:
    tag: str
    bin_url: str
    cudart_url: str


def resolve_latest_llama_cuda_assets(timeout: float = 6.0) -> LlamaReleaseAssets:
    """Resolve the latest prebuilt Ubuntu CUDA 12.8 llama.cpp release locally.

    Resolving locally avoids GitHub API 403 rate limits that frequently happen on
    shared Colab egress IPs; direct `github.com/.../releases/download/...` URLs
    never consume GitHub API quota.
    """
    fallback = LlamaReleaseAssets(
        tag=FALLBACK_LLAMA_TAG,
        bin_url=(
            f"https://github.com/ggml-org/llama.cpp/releases/download/"
            f"{FALLBACK_LLAMA_TAG}/llama-{FALLBACK_LLAMA_TAG}-bin-ubuntu-cuda-{FALLBACK_LLAMA_CUDA}-x64.tar.gz"
        ),
        cudart_url=(
            f"https://github.com/ggml-org/llama.cpp/releases/download/"
            f"{FALLBACK_LLAMA_TAG}/cudart-llama-{FALLBACK_LLAMA_TAG}-bin-ubuntu-cuda-{FALLBACK_LLAMA_CUDA}-x64.tar.gz"
        ),
    )
    try:
        req = urllib.request.Request(
            "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=8",
            headers={"User-Agent": "QwenColab/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            releases = json.loads(resp.read().decode("utf-8"))

        for rel in releases:
            tag = rel.get("tag_name", "")
            assets = rel.get("assets", [])
            bin_url = None
            cudart_url = None
            for asset in assets:
                name = asset.get("name", "")
                if name.endswith("-bin-ubuntu-cuda-12.8-x64.tar.gz"):
                    if name.startswith("llama-"):
                        bin_url = asset.get("browser_download_url")
                    elif name.startswith("cudart-llama-"):
                        cudart_url = asset.get("browser_download_url")
            if bin_url and cudart_url:
                return LlamaReleaseAssets(tag=tag, bin_url=bin_url, cudart_url=cudart_url)
    except Exception:
        pass
    return fallback
