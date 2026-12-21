"""ComfyUI model presets & ready workflow (stdlib-only, cloud-importable).

Extracted from comfyui_backend so the Web console running on Modal can build
ComfyUI start configs without keyring/colab-cli/kaggle installed locally.
comfyui_backend re-exports these names, so existing imports keep working.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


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


