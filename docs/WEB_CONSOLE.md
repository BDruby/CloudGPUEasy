# CloudGPUEasy Web 控制台

把终端交互式 CLI 升级为网页控制台：**多任务并行部署云端模型，每个 LLM 部署
直接交付标准 OpenAI API（Base URL + 独立 API Key + Model）**，Codex CLI、
OpenAI SDK、Cursor 等任何 OpenAI 兼容客户端填上就能用。

## 两种运行方式

### 1. 云端版（推荐，任何设备打开网址即用）

控制台本身托管在你的 Modal 工作区，本地不用开终端：

```bash
./qwencolab web-cloud deploy   # 一次部署，打印你的专属控制台网址
./qwencolab web-cloud url      # 之后随时查看网址
./qwencolab web-cloud stop     # 下线云端控制台
```

- 控制台是极小的 CPU 容器，闲置自动休眠，几乎不花钱；部署注册表存在
  Modal Volume，控制台重启后自动重连仍在运行的 GPU 部署。
- 云端版只调度 **Modal**（Kaggle/Colab 的账号凭证在你本地机器上）。
- 控制台网址带访问令牌；LLM 网关用每个部署自己的 API Key 鉴权。

### 2. 本地版（Modal + Kaggle + Colab 全平台）

```bash
./qwencolab web          # 打开 http://127.0.0.1:8765
./qwencolab web --demo   # 演示模式：假 GPU 预览 UI 与网关，不计费
```

零新依赖（Python 标准库），默认只监听本机。监听非本地地址时自动生成
访问令牌。

## 核心概念

- **部署（Deployment）= 一台独立云端 GPU 实例**。连续创建多个部署会
  并行启动、互不阻塞：Modal 同账号可多开；Kaggle/Colab 每账号同时 1 个、
  多账号并行。每个部署有独立状态、日志、运行时长与预估花费。
- **应用热切换**：同一底座内可在 LLM / ComfyUI 生图视频 / VoxCPM2 之间
  秒切，不重新排队（沿用 GPU Hub 机制）；停应用释放显存但保留底座，
  关机则彻底释放 GPU 停止计费。
- **标准 API 网关**：所有 LLM 部署共用一个稳定入口，按 API Key 路由到
  对应云端 GPU，并做与 CLI 本地 Codex 代理相同的请求规范化
  （多 system 合并、Responses 兼容、思考预算）：

  ```
  Base URL : <控制台地址>/v1
  API Key  : sk-cge-…（每个部署独立，卡片上一键复制）
  Model    : 部署的模型别名
  接口     : POST /v1/chat/completions · POST /v1/responses · GET /v1/models（均支持流式）
  ```

  卡片内附 curl / Python（OpenAI SDK）/ Codex CLI 三种接入代码。

## 安全

- 每个部署的控制令牌（Hub control token）只存在服务端注册表
  （本地 `~/.config/qwencolab/web/deployments.json`，0600；云端在 Volume），
  永不下发到浏览器；浏览器只拿到该部署的 LLM API Key。
- 云端部署时你的 Modal Token 以 Modal Secret 形式存放在你自己的工作区。
- API Key 可随部署删除而失效；怀疑泄露时关机重建部署即可换新 Key。

## 架构

```
浏览器 ──> Web 控制台（本地进程 或 Modal CPU 容器）
             ├─ 部署调度器（线程池，多部署并行；注册表持久化）
             ├─ OpenAI 网关 /v1/*（按 Key 路由 + 请求规范化 + 流式转发）
             └─ 平台后端（复用现有 modal/kaggle/colab GPU Hub）
                    └─ 云端 GPU 实例 × N（LLM / ComfyUI / VoxCPM2 热切换）
```

平台后端改为懒加载：控制台在只有 Modal SDK 的云端容器里也能完整运行，
本地则自动启用已安装的 Kaggle/Colab。

## 后续路线

- 部署模板/一键复刻、定时自动关机、预算上限告警
- 网关用量统计（每部署请求数/token/延迟）与多 Key 管理
- Anthropic Messages 兼容层（Claude Code 直连）
- 自定义域名与多用户登录（团队版）

## OpenCode 插件（免改配置）

把 `integrations/opencode/cloudgpueasy.js` 复制到 `~/.config/opencode/plugins/cloudgpueasy.js`，
OpenCode 启动时会自动从控制台拉取就绪的 LLM 部署并注册为 provider（多部署并行时每个部署一个 provider），
API Key 每次部署都换也不用再改配置文件。云端版控制台需设置环境变量 `CGE_CONSOLE_URL` 与 `CGE_WEB_TOKEN`。

## 额度显示

控制台左侧显示 Modal 本周期已用金额与 $30 额度预估剩余（Modal 不提供精确剩余额度接口，为估算值；
查不到时给官方后台链接），以及每个 Kaggle 账号本周 GPU 剩余时长。预估花费从部署就绪后开始计算。
