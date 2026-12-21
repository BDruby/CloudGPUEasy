# QwenColab

以 **Modal.com（第一优先级 · 零排队秒开）** 为主力，同时保留 **Kaggle（每周 30h 免费双卡 T4 × 2 = 32 GB）** 与 **Google Colab（L4 / G4 96GB / A100 / 免费 T4）** 作为备选底座，一键部署并 0 秒热切换：

1. **Qwen4-35B-A3B 无审查 LLM API**（兼容 Codex CLI，本地固定入口 `http://127.0.0.1:8080/v1`，Key: `sk-colab-qwen`）
2. **ComfyUI 原生 4K 生图**（MiniMax-H3-Image GGUF）
3. **ComfyUI 无审查视频+配音**（Sulphur 3 GGUF + 8 步 Turbo）
4. **VoxCPM2 语音合成 & 声音克隆**（`BDruby/VoxCPM`）

## 平台优先级与对比

| 顺位 | 平台 | 优势与规格 | 适合场景 |
| :---: | --- | --- | --- |
| **★ 1** | **Modal.com** *(最高优先级)* | **零排队秒开** · 按秒计费 · Starter 享 **\$30/月免费额度**（L4 ~37h / L40S ~15h / A100-80G ~12h）· **`modal.Volume` 持久化缓存**免重下 · 原生 HTTPS 加密隧道 | **日常主力首选**（LLM / 4K 生图 / Sulphur 3 视频 / VoxCPM2 全能热切） |
| 2 | **Kaggle** *(备选)* | 免费双卡 **T4 × 2 = 32 GB**，每周 30h；内置多号并行抢卡排队 + 保顺位续排 + 到卡语音提醒 | 零成本白嫖跑 Qwen4-35B-A3B |
| 3 | **Google Colab** *(备选)* | L4 / G4 96GB / A100 / 免费单卡 T4，加密 SSH 多端口转发 | 已有 Colab 额度或临时使用免费 T4 |

## 快速开始

```bash
cd /Users/hongbaoshi/开发/QwenColab

# 1. 首次配置 Modal 账号（支持浏览器一键授权 modal setup，或粘贴 Token ID/Secret）
./qwencolab add-modal

# 2. 直接启动（默认 ★ 1 即为 Modal 零排队 GPU Hub）
./qwencolab
# 或直达 Modal：
./qwencolab modal
```

> 首次在 Modal 启动会构建并缓存一次 CUDA 12.8 + PyTorch 运行镜像，后续重启秒开；模型权重自动缓存在 Modal 持久化 Volume（`qwencolab-hub-cache`）中，切回或重启免重下。退出控制台按 **`s`** 会立即终止沙盒停止按秒计费，且内置 **1 小时未用自动停机 + 最长存活上限**双保险防止忘关烧额度。

## 常用子命令

```bash
./qwencolab              # 交互式向导（默认 ★ 1 Modal.com 全能 GPU Hub）
./qwencolab modal        # 直达 Modal.com GPU Hub（最高优先级 · 零排队秒开）
./qwencolab hub          # 多平台 GPU Hub（Modal 优先 / Kaggle / Colab）
./qwencolab queue        # Kaggle 智能抢卡排队模式（多账号并行 + 保顺位续排 + 语音播报）
./qwencolab colab        # 独立进入 Google Colab Qwen4 LLM 流程
./qwencolab kaggle       # 独立进入 Kaggle 免费双卡 T4×2 Qwen4 LLM 流程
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
```

## 接入 Codex CLI

在 Hub 控制台启动 LLM 后，按 **`c`** 自动写入 `~/.codex/config.toml` 的 `[profiles.colab-qwen]`（自动备份原文件）：

```bash
export COLAB_QWEN_API_KEY="sk-colab-qwen"
codex --profile colab-qwen
```

## 零本地模型存储

所有模型权重（Qwen4 / MiniMax-H3 / Sulphur 3 / VoxCPM2）均存储在云端容器或 Modal 持久化 Volume 中，本机占 `0 GB`。
