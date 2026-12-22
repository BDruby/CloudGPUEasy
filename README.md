# CloudGPUEasy

统一调度 **Modal.com（第一优先级 · 零排队秒开）**、**Kaggle（每周 30h 免费双卡 T4 × 2 = 32 GB）** 与 **Google Colab（L4 / G4 96GB / A100 / 免费 T4）** 的交互式云端 GPU 底座 CLI，实现**零本地模型存储**与**四大应用 0 秒热切换**：

1. **LLM API（兼容 Codex CLI）**：默认推荐 **`Muse-Glimmer-1.5-30B 无审查 + DFlash-2`**（DeepSWE v1.1 `74.1%`，128K 上下文），同时保留 **`Qwen4-35B-A3B 无审查 + 原生 MTP`**（中文/MoE 极速备选），本地固定入口 `http://127.0.0.1:8080/v1`（Key: `sk-colab-qwen`）
2. **ComfyUI 原生 4K 生图**：MiniMax-H3-Image GGUF
3. **ComfyUI 无审查视频+配音**：Sulphur 3 GGUF + 8 步 Turbo
4. **VoxCPM2 语音合成 & 声音克隆**：`BDruby/VoxCPM`

## 平台优先级与对比

| 顺位 | 平台 | 优势与规格 | 适合场景 |
| :---: | --- | --- | --- |
| **★ 1** | **Modal.com** *(最高优先级)* | **零排队秒开** · 默认 **`A10`（24 GB / 600 GB/s，带宽为 L4 的 2 倍）** · 可选 `L40S` / `L4` / `A100` / `RTX-PRO-6000` / `H100` / `T4` · Starter 享 **\$30/月免费额度**（按秒计费）· **`modal.Volume` 持久化缓存**免重下 · 原生 HTTPS 加密隧道 | **日常主力首选**（LLM / 4K 生图 / Sulphur 3 视频 / VoxCPM2 全能热切） |
| 2 | **Kaggle** *(备选)* | 免费双卡 **T4 × 2 = 32 GB**，每周 30h；内置多号并行抢卡排队 + 保顺位续排 + 到卡语音提醒 | 零成本跑 `Qwen4-35B-A3B` |
| 3 | **Google Colab** *(备选)* | L4 / G4 96GB / A100 / 免费单卡 T4，加密 SSH 多端口转发 | 已有 Colab 额度或临时使用免费 T4 |

## 内置主力 LLM 预设

| 模型预设 | 适用显卡 | 体积 | 特点 |
| --- | --- | ---: | --- |
| **`Muse-Glimmer-1.5-30B Uncensored IQ4_XS + DFlash-2`** *(Modal A10/L4 默认)* | A10 / L4 / 双T4 | 17.1 GB | `AtomicChat` 烤入权重 0 拒答 + `unsloth` DFlash-2 投机加速，DeepSWE `74.1%`，128K 混合滑窗上下文 |
| **`Muse-Glimmer-1.5-30B Uncensored Q6_K + DFlash-2`** *(L40S+ 默认)* | L40S / A100 / RTX-PRO-6000 / H100 | 24.8 GB | 近无损 Top-1 `96.85%` + DFlash-2 满血体验 |
| **`Muse-Glimmer-1.5-30B UD-Q4_K_XL + 无审查 LoRA + DFlash-2`** | A10 / L4 / L40S | 17.6 GB | `unsloth` 动态量化 + 运行时 `--lora` 叠加 `AtomicChat` 去拒答 |
| **`Qwen4-35B-A3B 无审查 + 原生 MTP`** *(Kaggle 双T4 默认)* | 双T4 / A10 / L4 / L40S / A100 / G4 | 29.8–32.8 GB | 中文原生顶级 + 仅 3B 激活 MoE，PLE 查表层自动走内存/mmap |

> 启动 `Muse-Glimmer-1.5` 时会自动将本地 Codex 代理切至 `balanced` 模式，避开 Qwen 专用惩罚参数并保留官方推荐采样（`temp=1.0, top_k=64`）。

## 环境准备与快速开始

依赖：Python 3.10+、[`modal`](https://modal.com)（主力平台可选）、`google-colab-cli`（Colab 可选）、`kaggle`（Kaggle 可选）。

```bash
git clone https://github.com/BDruby/CloudGPUEasy.git
cd CloudGPUEasy

# 安装 Modal SDK（如尚未安装）
pip install modal

# 1. 首次配置 Modal 账号（支持浏览器一键授权 modal setup，或粘贴 Token ID/Secret）
./qwencolab add-modal

# 2. 直接启动（默认 ★ 1 即为 Modal A10 零排队底座）
./qwencolab
# 或直达 Modal：
./qwencolab modal
```

> 首次在 Modal 启动会构建并缓存一次 **CUDA 12.8 (Ubuntu 24.04) + PyTorch** 运行镜像，后续重启秒开；模型权重自动缓存在 Modal 持久化 Volume（`qwencolab-hub-cache`）中，切回或重启免重下。退出控制台按 **`s`** 会立即终止沙盒停止按秒计费，且内置 **1 小时未用自动停机 + 最长存活上限 + 90 秒缺货超时保护**防止忘关或干等。

## Web 控制台（多任务并行 + 标准 API）

不想用终端向导时，用网页版：连续创建多个部署并行启动（Modal 可多开），
每个 LLM 部署就绪后直接给出 **Base URL + 独立 API Key + Model**，
Codex / OpenAI SDK 填上就能用（`/v1/chat/completions`、`/v1/responses`、流式）。

```bash
./qwencolab web-cloud deploy   # ★ 把控制台部署到 Modal 云端，任何设备打开网址即用
./qwencolab web                # 本地版控制台 http://127.0.0.1:8765（Modal/Kaggle/Colab 全平台）
./qwencolab web --demo         # 演示模式预览（假 GPU，不计费）
```

云端版只调度 Modal；Kaggle/Colab 凭证在本地，用本地版。详见
[docs/WEB_CONSOLE.md](docs/WEB_CONSOLE.md)。

## 常用子命令

```bash
./qwencolab              # 交互式向导（默认 ★ 1 Modal.com A10 零排队底座）
./qwencolab modal        # 直达 Modal.com GPU Hub（最高优先级 · 零排队秒开）
./qwencolab hub          # 多平台 GPU Hub（Modal 优先 / Kaggle / Colab）
./qwencolab queue        # Kaggle 智能抢卡排队模式（多账号并行 + 保顺位续排 + 语音播报）
./qwencolab colab        # 独立进入 Google Colab LLM 流程
./qwencolab kaggle       # 独立进入 Kaggle 免费双卡 T4×2 LLM 流程
./qwencolab image        # 独立进入 ComfyUI（4K 生图 / Sulphur 3 视频）
./qwencolab video        # 独立进入 ComfyUI 并默认选中 Sulphur 3 视频
./qwencolab voxcpm       # 独立进入 VoxCPM2 语音合成 & 声音克隆
./qwencolab accounts     # 查看 Modal / Colab / Kaggle 账号状态与额度
./qwencolab add-modal    # 配置或切换 Modal.com 授权（OAuth / Token）
./qwencolab add          # 添加新的 Google Colab 账号
./qwencolab add-kaggle   # 添加新的 Kaggle 账号
./qwencolab test-alert   # 试听算力就绪提示音 + 中文语音播报 + macOS 系统通知
./qwencolab stop         # 一键停止所有活跃的 Modal / Colab / Kaggle GPU 会话
./qwencolab codex        # 打印 Codex CLI 接入配置片段
./qwencolab web          # Web 控制台（多任务并行部署 + 标准 OpenAI API 网关）
./qwencolab web-cloud deploy  # 把控制台部署到 Modal 云端（网址即用）
```

## 接入 Codex CLI

在 Hub 控制台启动 LLM 后，按 **`c`** 自动写入 `~/.codex/config.toml` 的 provider 并生成 profile 文件 `~/.codex/colab-qwen.config.toml`（含 82% 自动压缩阈值，自动备份原文件）：

```bash
export COLAB_QWEN_API_KEY="sk-colab-qwen"
codex --profile colab-qwen
```

## 零本地模型存储

所有模型权重（Muse-Glimmer / Qwen4 / MiniMax-H3 / Sulphur 3 / VoxCPM2）均存储在云端容器或 Modal 持久化 Volume 中，本机占 `0 GB`。
