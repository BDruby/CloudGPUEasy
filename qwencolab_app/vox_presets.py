"""VoxCPM2 presets (stdlib-only, cloud-importable). See comfy_presets."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


VOXCPM_REPO_URL = "https://github.com/BDruby/VoxCPM.git"
VOXCPM_COLAB_SESSION = "voxcpm-tts"
VOXCPM_KAGGLE_SLUG = "qwencolab-voxcpm2-tts"
VOXCPM_KAGGLE_TITLE = "QwenColab VoxCPM2 TTS"
VOXCPM_REMOTE_PORT = 18808
VOXCPM_DEFAULT_LOCAL_PORT = 8808


@dataclass(frozen=True)
class VoxCpmModelPreset:
    key: str
    name: str
    model_id: str
    size_gb: float
    badge: str
    notes: str


VOXCPM_PRESETS: List[VoxCpmModelPreset] = [
    VoxCpmModelPreset(
        key="voxcpm2",
        name="VoxCPM2 官方主模型 (openbmb/VoxCPM2 · 48kHz 多语种)",
        model_id="openbmb/VoxCPM2",
        size_gb=4.62,
        badge="★ 推荐首选",
        notes="支持音色设计(无参考音频捏声线)、可控克隆、极致续写克隆 + 自动 ASR，单卡 T4 轻松秒级生成",
    ),
    VoxCpmModelPreset(
        key="voxcpm15",
        name="VoxCPM 1.5 (openbmb/VoxCPM1.5 · 轻量备选)",
        model_id="openbmb/VoxCPM1.5",
        size_gb=2.00,
        badge="经典轻量",
        notes="更小巧的前代版本（若需兼容旧 VoxCPM 1.5 工作流可选）",
    ),
]


