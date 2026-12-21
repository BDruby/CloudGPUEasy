"""Interactive Rich CLI & subcommands for QwenColab."""

from __future__ import annotations

import os
import secrets
import signal
import sys
import time
import webbrowser
from typing import Optional

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm, IntPrompt, Prompt
from rich.table import Table

from qwencolab_app import __version__
from qwencolab_app.accounts import (
    AccountLiveStatus,
    AccountRecord,
    auto_import_existing_colab_cli_account,
    fetch_account_live_status,
    fetch_all_accounts_live_status,
    list_accounts,
    login_new_google_account,
    remove_account,
    touch_account_used,
)
from qwencolab_app.codex_helper import (
    build_codex_profile_snippet,
    install_codex_profile,
    probe_openai_endpoints,
)
from qwencolab_app.colab_runner import (
    ColabAllocError,
    DEFAULT_SESSION_NAME,
    SshTunnelSupervisor,
    check_remote_llama_running,
    deploy_model_on_colab,
    ensure_colab_session,
    ensure_ed25519_ssh_key,
    fetch_remote_server_logs,
    is_local_port_free,
    run_colab_cmd,
    stop_colab_session,
)
from qwencolab_app.comfyui_backend import (
    COMFY_COLAB_SESSION,
    COMFY_DEFAULT_LOCAL_PORT,
    IMAGE_MODEL_PRESETS,
    ColabComfyTunnelSupervisor,
    ComfyDeployConfig,
    ImageModelPreset,
    check_colab_comfy_running,
    check_comfy_health,
    deploy_comfyui_on_colab,
    deploy_comfyui_on_kaggle,
    fetch_colab_comfy_logs,
    fetch_kaggle_comfy_logs,
    load_active_kaggle_comfy_session,
    shutdown_kaggle_comfy_remote,
)
from qwencolab_app.gpu_hub import (
    HUB_COLAB_SESSION,
    ColabHubMultiTunnel,
    HubClient,
    KaggleHubSession,
    boot_colab_hub,
    boot_kaggle_hub,
    build_comfyui_start_config,
    clear_active_kaggle_hub_session,
    clear_pending_kaggle_queue,
    load_active_kaggle_hub_session,
    load_pending_kaggle_queue,
    probe_colab_hub_meta,
    queue_kaggle_hub_multi,
)
from qwencolab_app.modal_backend import (
    MODAL_APP_NAME,
    MODAL_GPU_PRICES_USD_HR,
    MODAL_GPU_PROFILES,
    MODAL_MONTHLY_FREE_USD,
    MODAL_VOLUME_NAME,
    ModalHubSession,
    activate_modal_profile,
    boot_modal_hub,
    clear_active_modal_hub_session,
    get_active_modal_profile,
    get_modal_gpu_profile,
    is_modal_authenticated,
    is_modal_installed,
    list_modal_profiles,
    list_running_modal_hub_sandboxes,
    load_active_modal_hub_session,
    probe_modal_hub_session,
    setup_modal_oauth,
    setup_modal_token,
    stop_all_modal_sandboxes,
    terminate_modal_hub,
)
from qwencolab_app.notifier import notify_gpu_ready
from qwencolab_app.kaggle_backend import (
    KAGGLE_GPU_PROFILES,
    KaggleAccountRecord,
    KaggleActiveSession,
    KaggleDeployConfig,
    KaggleLiveStatus,
    KaggleProxyController,
    deploy_and_wait_kaggle_kernel,
    fetch_all_kaggle_live_status,
    fetch_kaggle_live_status,
    fetch_kaggle_remote_logs,
    list_kaggle_accounts,
    login_kaggle_api_token,
    login_kaggle_legacy_json,
    login_kaggle_oauth,
    remove_kaggle_account,
    save_active_kaggle_session,
    shutdown_kaggle_remote,
    touch_kaggle_account_used,
)
from qwencolab_app.models import (
    DEFAULT_API_KEY,
    DEFAULT_LOCAL_PORT,
    DEFAULT_MODEL_ALIAS,
    DEFAULT_REMOTE_PORT,
    GPU_PROFILES,
    MODEL_PRESETS,
    GpuProfile,
    ModelPreset,
    get_gpu_profile,
    get_model_preset,
    resolve_latest_llama_cuda_assets,
)
from qwencolab_app.remote_bootstrap import RemoteDeployConfig
from qwencolab_app.voxcpm_backend import (
    VOXCPM_COLAB_SESSION,
    VOXCPM_DEFAULT_LOCAL_PORT,
    VOXCPM_PRESETS,
    VOXCPM_REPO_URL,
    ColabVoxCpmTunnelSupervisor,
    VoxCpmDeployConfig,
    VoxCpmModelPreset,
    check_colab_voxcpm_running,
    check_voxcpm_health,
    deploy_voxcpm_on_colab,
    deploy_voxcpm_on_kaggle,
    fetch_colab_voxcpm_logs,
    fetch_kaggle_voxcpm_logs,
    load_active_kaggle_voxcpm_session,
    shutdown_kaggle_voxcpm_remote,
)


console = Console()


def _banner() -> None:
    console.print(
        Panel.fit(
            "[bold cyan]QwenColab[/bold cyan] [dim]v" + __version__ + "[/dim]\n"
            "[white]Google Colab + Kaggle 双平台 · GPU Hub 热切换 · 零本地存储 · Qwen4-35B-A3B 无审查极速 API[/white]\n"
            "[dim]统一本地固定入口 http://127.0.0.1:8080/v1 · 内置 Codex 兼容代理[/dim]",
            border_style="cyan",
            padding=(0, 2),
        )
    )


def _format_ccu(st: Optional[AccountLiveStatus]) -> str:
    if st is None:
        return "[dim]查询中...[/dim]"
    if not st.ok:
        return f"[red]需重新登录[/red] [dim]({st.error[:30]})[/dim]"
    if st.ccu_balance is None:
        return "[yellow]免费/未知额度[/yellow]"
    if st.ccu_balance > 0:
        rate_str = f" · 消耗 {st.usage_rate:.2f}/h" if st.usage_rate and st.usage_rate > 0 else ""
        return f"[bold green]{st.ccu_balance:.2f} CCU[/bold green]{rate_str}"
    return "[yellow]0.00 CCU (免费额度)[/yellow]"


def _format_sessions(st: Optional[AccountLiveStatus]) -> str:
    if not st or not st.ok:
        return "[dim]-[/dim]"
    if not st.active_assignments:
        return "[dim]无活跃 GPU[/dim]"
    parts = [f"[bold magenta]{a.accelerator.value}[/bold magenta]" for a in st.active_assignments]
    return f"{len(parts)} 个 ({', '.join(parts)})"


def _add_account_interactive() -> Optional[AccountRecord]:
    console.print("\n[bold cyan]添加 Google 账号[/bold cyan] [dim](将打开浏览器官方 OAuth 授权页)[/dim]")
    alias = Prompt.ask("账号备注（可选，例如 主号 / Pro号 / 小号1，直接回车跳过）", default="").strip()

    def _show_url(url: str) -> None:
        console.print(
            Panel(
                f"[bold]请在浏览器中选择要登录的 Google 账号并点击允许：[/bold]\n\n[link={url}]{url}[/link]\n\n"
                "[dim]（已尝试自动在默认浏览器打开；若未弹出请手动复制上方链接）[/dim]",
                border_style="blue",
                title="Google OAuth2 授权",
            )
        )

    try:
        rec = login_new_google_account(
            alias=alias,
            open_browser=True,
            on_url=_show_url,
            read_code=lambda: Prompt.ask("[bold yellow]请粘贴浏览器返回的授权码[/bold yellow]"),
        )
        console.print(f"[bold green]✓ 登录成功:[/bold green] {rec.email}" + (f" ({rec.alias})" if rec.alias else ""))
        return rec
    except KeyboardInterrupt:
        console.print("\n[yellow]已取消登录。[/yellow]")
        return None
    except Exception as exc:
        console.print(f"[bold red]✗ 登录失败:[/bold red] {exc}")
        return None


def _select_account_interactive() -> Optional[AccountRecord]:
    imported = auto_import_existing_colab_cli_account()
    if imported:
        console.print(f"[green]✓ 已自动导入本机 colab-cli 当前账号:[/green] [bold]{imported.email}[/bold]")

    while True:
        records = list_accounts()
        if not records:
            console.print("\n[yellow]当前还没有保存任何 Google 账号，先登录第一个账号吧：[/yellow]")
            rec = _add_account_interactive()
            if not rec:
                return None
            records = list_accounts()

        with console.status("[cyan]正在并行查询各账号 Colab 额度与运行状态...[/cyan]"):
            statuses = fetch_all_accounts_live_status(records)

        table = Table(
            title="选择 Google 账号",
            box=box.ROUNDED,
            header_style="bold cyan",
            show_lines=False,
        )
        table.add_column("#", style="bold yellow", width=4, justify="right")
        table.add_column("Google 账号", style="bold white")
        table.add_column("备注", style="dim")
        table.add_column("Colab 额度")
        table.add_column("可申请 GPU")
        table.add_column("活跃会话")

        for idx, rec in enumerate(records, 1):
            st = statuses.get(rec.email)
            table.add_row(
                str(idx),
                rec.email,
                rec.alias or "-",
                _format_ccu(st),
                _format_eligible_gpus(st),
                _format_sessions(st),
            )
        console.print()
        console.print(table)
        console.print(
            "[dim]输入编号选择账号  |  [bold]a[/bold] 添加新账号  |  [bold]d[/bold] 删除账号  |  [bold]r[/bold] 刷新额度  |  [bold]q[/bold] 退出[/dim]"
        )

        choice = Prompt.ask("请选择", default="1").strip().lower()
        if choice == "q":
            return None
        if choice == "a":
            _add_account_interactive()
            continue
        if choice == "r":
            continue
        if choice == "d":
            del_idx = Prompt.ask("输入要删除的账号编号（回车取消）", default="").strip()
            if del_idx.isdigit() and 1 <= int(del_idx) <= len(records):
                target = records[int(del_idx) - 1]
                if Confirm.ask(f"确定移除本地保存的账号 [bold]{target.email}[/bold] 吗？", default=False):
                    remove_account(target.email)
                    console.print(f"[green]已移除 {target.email}[/green]")
            continue

        if choice.isdigit() and 1 <= int(choice) <= len(records):
            selected = records[int(choice) - 1]
            st = statuses.get(selected.email)
            if st and not st.ok:
                console.print(f"[yellow]账号 {selected.email} 凭证已失效，需要重新授权。[/yellow]")
                if Confirm.ask("立即重新登录该账号？", default=True):
                    _add_account_interactive()
                continue
            touch_account_used(selected.email)
            return selected

        console.print("[red]无效输入，请重试。[/red]")


def _format_eligible_gpus(st: Optional[AccountLiveStatus]) -> str:
    if not st or not st.ok:
        return "[dim]-[/dim]"
    if not st.eligible_gpus:
        return "[dim]默认(T4)[/dim]"
    return "[cyan]" + ", ".join(st.eligible_gpus) + "[/cyan]"


def _select_gpu_interactive(live_status: Optional[AccountLiveStatus]) -> GpuProfile:
    eligible = set(live_status.eligible_gpus) if (live_status and live_status.ok and live_status.eligible_gpus) else set()
    ineligible = set(live_status.ineligible_gpus) if (live_status and live_status.ok and live_status.ineligible_gpus) else set()

    # Pick smartest default: L4 if eligible & has CCU, else T4
    default_idx = "1"
    if live_status and live_status.ok and (live_status.ccu_balance is None or live_status.ccu_balance <= 0.01):
        default_idx = str(next((i for i, g in enumerate(GPU_PROFILES, 1) if g.key == "T4"), 1))
    elif eligible and "L4" not in eligible:
        for pref in ("G4", "A100", "T4"):
            if pref in eligible:
                default_idx = str(next((i for i, g in enumerate(GPU_PROFILES, 1) if g.key == pref), 1))
                break

    table = Table(title="选择 Colab GPU 算力", box=box.ROUNDED, header_style="bold cyan")
    table.add_column("#", style="bold yellow", width=4, justify="right")
    table.add_column("GPU", style="bold white")
    table.add_column("账号权限", justify="center")
    table.add_column("默认上下文", justify="right")
    table.add_column("说明", style="dim")

    for idx, gp in enumerate(GPU_PROFILES, 1):
        if gp.key in ineligible:
            perm = "[red]✗ 不可用[/red]"
        elif gp.key in eligible:
            perm = "[green]✓ 支持[/green]"
        else:
            perm = "[dim]待探测[/dim]"
        table.add_row(str(idx), gp.label, perm, f"{gp.default_ctx // 1024}K", gp.tier_note)

    console.print()
    console.print(table)
    console.print("[dim]提示：Colab 冷分配高端 GPU 通常需要 15–120s；若超时可一键延长至 180s 重试或快速切卡。[/dim]")
    while True:
        raw = Prompt.ask("选择 GPU 编号", default=default_idx).strip()
        if raw.isdigit() and 1 <= int(raw) <= len(GPU_PROFILES):
            chosen = GPU_PROFILES[int(raw) - 1]
            if chosen.key in ineligible:
                if not Confirm.ask(f"[yellow]{chosen.key} 在当前账号权限列表中标记为不可用，仍要尝试吗？[/yellow]", default=False):
                    continue
            return chosen
        console.print("[red]请输入有效编号。[/red]")


def _select_model_interactive(gpu: GpuProfile) -> tuple[ModelPreset, int]:
    # Sort so GPU-recommended models appear first
    ordered = sorted(
        MODEL_PRESETS,
        key=lambda m: (
            0 if m.key == gpu.recommended_model_key else (1 if gpu.key in m.recommended_for else 2),
            MODEL_PRESETS.index(m),
        ),
    )

    is_fast_gpu = gpu.key.upper() in ("G4", "A100", "A100-40GB", "A100-80GB", "L40S", "RTX-PRO-6000", "H100", "H200")

    table = Table(
        title=f"选择部署模型 (当前 GPU: {gpu.label} · 已按当前显卡自动排好推荐顺序)",
        box=box.ROUNDED,
        header_style="bold cyan",
        show_lines=True,
    )
    table.add_column("#", style="bold yellow", width=3, justify="right")
    table.add_column("模型 / 量化", style="bold white")
    table.add_column("体积", justify="right", style="cyan", no_wrap=True)
    table.add_column("预计速度", justify="center", no_wrap=True)
    table.add_column("推荐定位", style="green", no_wrap=True)
    table.add_column("傻瓜说明（怎么选）", style="dim")

    for idx, m in enumerate(ordered, 1):
        fit_warn = ""
        if gpu.vram_gb < m.min_vram_gb:
            fit_warn = " [yellow](显存偏紧，将触发混合卸载)[/yellow]"
        speed_raw = m.speed_hint_fast_gpu if is_fast_gpu else m.speed_hint_t4
        if "🚀" in speed_raw:
            speed_cell = f"[bold green]{speed_raw}[/bold green]"
        elif "⚡" in speed_raw:
            speed_cell = f"[yellow]{speed_raw}[/yellow]"
        else:
            speed_cell = f"[dim]{speed_raw or '-'}[/dim]"
        row_prefix = "[bold yellow]★ 1[/bold yellow]" if idx == 1 else str(idx)
        if m.is_qwen4 and m.vram_weight_gb and abs(m.size_gb - m.vram_weight_gb) > 1.0:
            size_cell = f"{m.effective_vram_gb:.1f}G显存\n[dim](盘{m.size_gb:.1f}G)[/dim]"
        elif m.is_muse_glimmer and m.draft_size_gb > 0:
            size_cell = f"{m.total_download_gb:.1f}G\n[dim](含DFlash)[/dim]"
        else:
            size_cell = f"{m.size_gb:.2f} GB"
        table.add_row(
            row_prefix,
            f"{m.name}",
            size_cell,
            speed_cell,
            m.badge,
            m.notes + fit_warn,
        )

    console.print()
    console.print(table)
    if is_fast_gpu:
        guide = (
            "[bold cyan]傻瓜速选指南（高带宽旗舰卡）：[/bold cyan]\n"
            "  • [bold green]直接回车选 #1[/bold green]：Muse-Glimmer-1.5-30B 无审查 + DFlash-2（[bold]DeepSWE 74.1% 代码霸主[/bold]），中文重度写作可选 Qwen4-35B-A3B\n"
            "  • [bold]无审查 vs 中文强项[/bold]：Muse-Glimmer-1.5 写代码/Agent 最强；Qwen4-35B-A3B 排在下方，中文 PRD 与 MoE 极速最佳\n"
            "  • [dim]无论选哪个模型，本地接口与 Codex 配置完全不变，切完直接 codex --profile colab-qwen[/dim]"
        )
    else:
        guide = (
            "[bold cyan]傻瓜速选指南（一眼看懂）：[/bold cyan]\n"
            "  • [bold green]直接回车选 #1（推荐主力）[/bold green]：L4/A10 首选 [bold]Muse-Glimmer-1.5-30B 无审查 + DFlash-2[/bold]（DeepSWE 74.1%），双T4 默认 Qwen4-35B-A3B\n"
            "  • [bold]双强随切[/bold]：代码/英文 Agent 首推 Muse-Glimmer-1.5；重度中文/MoE 极速随时切 Qwen4-35B-A3B\n"
            "  • [dim]本地接口与 Codex 配置完全不变（切到 Muse-Glimmer 会自动切至 balanced 避免 Qwen 专用惩罚参数）[/dim]"
        )
    console.print(Panel(guide, border_style="blue", padding=(0, 2)))
    console.print("[dim]输入编号选择预设模型（直接回车 = 选 #1），或输入 [bold]c[/bold] 自定义任意 HuggingFace GGUF 链接[/dim]")

    selected_preset: Optional[ModelPreset] = None
    while selected_preset is None:
        raw = Prompt.ask("选择模型编号", default="1").strip()
        if raw.lower() == "c":
            repo_id = Prompt.ask("HuggingFace Repo ID (例如 owner/repo-GGUF)").strip()
            filename = Prompt.ask("GGUF 文件名 (例如 model-Q4_K_M.gguf)").strip()
            if repo_id and filename:
                selected_preset = ModelPreset(
                    key="custom",
                    name=f"Custom ({filename})",
                    repo_id=repo_id,
                    filename=filename,
                    quant="CUSTOM",
                    size_gb=0.0,
                    min_vram_gb=16,
                    recommended_for=(gpu.key,),
                    badge="自定义",
                    notes=repo_id,
                    has_mtp=("mtp" in filename.lower() or "mtp" in repo_id.lower()),
                    is_qwen4=("qwen4" in filename.lower() or "qwen4" in repo_id.lower()),
                )
        elif raw.isdigit() and 1 <= int(raw) <= len(ordered):
            selected_preset = ordered[int(raw) - 1]
        else:
            console.print("[red]请输入有效编号或 c。[/red]")

    ctx_size = gpu.default_ctx
    eff_vram = selected_preset.effective_vram_gb
    if gpu.key == "NvidiaTeslaT4" and not selected_preset.is_qwen4:
        # Legacy dense/3.6 models use larger KV cache per token; keep 128K default on dual-T4
        ctx_size = min(ctx_size, 131072)
    elif gpu.key in ("L4", "A10") and selected_preset.is_muse_glimmer:
        # Muse-Glimmer uses hybrid SWA KV cache; 128K fits comfortably on 24G alongside DFlash-2
        ctx_size = 131072 if eff_vram <= 19.5 else 65536
    elif gpu.key in ("L4", "A10") and eff_vram <= 19.5:
        ctx_size = 65536
    elif gpu.key in ("L4", "A10") and eff_vram > 19.5:
        ctx_size = 32768

    custom_ctx = Prompt.ask(
        f"上下文长度 Context Window (回车使用推荐值 {ctx_size})",
        default=str(ctx_size),
    ).strip()
    if custom_ctx.isdigit() and int(custom_ctx) >= 4096:
        ctx_size = int(custom_ctx)

    return selected_preset, ctx_size


def _pick_local_port(default_port: int = DEFAULT_LOCAL_PORT) -> int:
    suggested = default_port
    while not is_local_port_free(suggested) and suggested < default_port + 50:
        suggested += 1
    while True:
        port = IntPrompt.ask("本地监听端口 (API 将暴露在 127.0.0.1:<端口>/v1)", default=suggested)
        if 1024 <= port <= 65535 and is_local_port_free(port):
            return port
        console.print(f"[red]端口 {port} 已被占用或无效，请换一个端口。[/red]")


def _render_ready_dashboard(
    *,
    email: str,
    gpu_label: str,
    model_name: str,
    model_alias: str,
    port: int,
    api_key: str,
    ctx_size: int,
    session_name: str,
) -> None:
    base_url = f"http://127.0.0.1:{port}/v1"
    snippet = build_codex_profile_snippet(port, model_alias, api_key, ctx_size)

    info = (
        f"[bold green]● 服务运行中[/bold green]   "
        f"[dim]账号:[/dim] [white]{email}[/white]   "
        f"[dim]会话:[/dim] [white]{session_name}[/white]   "
        f"[dim]算力:[/dim] [magenta]{gpu_label}[/magenta]\n"
        f"[dim]模型:[/dim] [white]{model_name}[/white]   [dim]上下文:[/dim] [cyan]{ctx_size}[/cyan]\n\n"
        f"[bold cyan]OpenAI Base URL:[/bold cyan]  [bold white]{base_url}[/bold white]\n"
        f"[bold cyan]Responses API:[/bold cyan]    [white]{base_url}/responses[/white]  [dim](Codex 原生协议)[/dim]\n"
        f"[bold cyan]Chat API:[/bold cyan]         [white]{base_url}/chat/completions[/white]\n"
        f"[bold cyan]Model ID:[/bold cyan]         [bold yellow]{model_alias}[/bold yellow]\n"
        f"[bold cyan]API Key:[/bold cyan]          [white]{api_key}[/white]"
    )
    console.print()
    console.print(Panel(info, title="[bold green]Qwen3.8 API 已就绪[/bold green]", border_style="green", padding=(1, 2)))

    codex_help = (
        f"[bold]1. 快速在 Codex 中使用（按 [cyan]c[/cyan] 可一键写入 ~/.codex/config.toml，不改动默认配置）：[/bold]\n"
        f"[dim]{snippet}[/dim]\n\n"
        f"[bold]启动 Codex 使用该模型：[/bold]\n"
        f"  [green]export COLAB_QWEN_API_KEY={api_key}[/green]\n"
        f"  [green]codex --profile colab-qwen[/green]\n\n"
        f"[bold]2. 任意 OpenAI 兼容工具 / 环境变量调用：[/bold]\n"
        f"  [green]export OPENAI_BASE_URL={base_url}[/green]\n"
        f"  [green]export OPENAI_API_KEY={api_key}[/green]"
    )
    console.print(Panel(codex_help, title="Codex / OpenAI 接入指南", border_style="cyan", padding=(0, 2)))


def _print_live_slot_progress(port: int, api_key: str) -> None:
    import http.client
    import json

    conn = None
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/slots", headers={"Authorization": f"Bearer {api_key}"})
        r = conn.getresponse()
        data = json.loads(r.read().decode("utf-8", errors="replace"))
        if not data:
            console.print("[dim](未获取到槽位信息)[/dim]")
            return
        s = data[0]
        busy = s.get("is_processing", False)
        n_ctx = s.get("n_ctx", 0)
        n_prompt = s.get("n_prompt_tokens", 0)
        n_proc = s.get("n_prompt_tokens_processed", 0)
        n_cache = s.get("n_prompt_tokens_cache", 0)
        spec = s.get("speculative", False)
        hit = f"{(n_cache / n_prompt * 100):.1f}%" if n_prompt else "-"
        state_str = "[bold yellow]推理中 (GPU 正在生成)[/bold yellow]" if busy else "[green]空闲 (等待请求)[/green]"
        console.print(
            f"  状态: {state_str} | 上下文: {n_ctx} | MTP加速: {'[green]开启[/green]' if spec else '[dim]未开启[/dim]'}\n"
            f"  当前请求: Prompt={n_prompt} tokens | 缓存命中={n_cache} ({hit}) | 新算={n_proc}"
        )
    except Exception as exc:
        console.print(f"  [red]查询 /slots 失败: {exc}[/red]")
    finally:
        if conn:
            try:
                conn.close()
            except Exception:
                pass


def _switch_speed_mode_interactive(controller) -> None:
    console.print(
        f"\n当前速度模式: [bold cyan]{controller.speed_mode}[/bold cyan]\n"
        "  [1] [bold green]fast[/bold green]     极速免思考 (关闭 <think>，Codex 工具调用 10–30 秒直出，双卡 T4 强烈推荐)\n"
        "  [2] [bold yellow]balanced[/bold yellow] 轻思考限额 (最多思考 1536 tokens，避免 30 分钟死循环)\n"
        "  [3] [bold magenta]deep[/bold magenta]     深度思考   (最多思考 6144 tokens，适合复杂难题但较慢)"
    )
    pick = Prompt.ask("选择速度模式", choices=["1", "2", "3"], default="1")
    mode = {"1": "fast", "2": "balanced", "3": "deep"}[pick]
    controller.set_speed_mode(mode)
    console.print(f"[bold green]✓ 已实时切换为 {mode} 模式（下一轮请求立即生效，无需重启）！[/bold green]")


def _run_interactive_session_loop(
    *,
    supervisor: SshTunnelSupervisor,
    email: str,
    session_name: str,
    port: int,
    model_alias: str,
    api_key: str,
    ctx_size: int,
) -> None:
    console.print(
        f"[bold]当前速度模式：[/bold][green]{supervisor.speed_mode}[/green]（按 [cyan]m[/cyan] 实时切换 fast/balanced/deep）\n"
        "[bold]控制命令：[/bold] "
        "[cyan]m[/cyan] 切速度模式  |  "
        "[cyan]p[/cyan] 实时进度  |  "
        "[cyan]t[/cyan] 测试 API  |  "
        "[cyan]c[/cyan] 写入 Codex  |  "
        "[cyan]u[/cyan] 查额度  |  "
        "[cyan]l[/cyan] 远端日志  |  "
        "[yellow]q[/yellow] 断开(留后台)  |  "
        "[red]s[/red] 释放GPU"
    )

    try:
        while True:
            cmd = Prompt.ask(f"\n[bold cyan]qwencolab({supervisor.speed_mode})>[/bold cyan]", default="").strip().lower()
            if not cmd:
                status_txt = "[green]已连接[/green]" if supervisor.connected else "[yellow]重连中[/yellow]"
                console.print(f"隧道状态: {status_txt} | 模式: {supervisor.speed_mode} | 地址: http://127.0.0.1:{port}/v1")
                continue

            if cmd == "m":
                _switch_speed_mode_interactive(supervisor)
            elif cmd == "p":
                _print_live_slot_progress(port, api_key)
            elif cmd == "t":
                with console.status("[cyan]正在测试 /v1/models, /v1/chat/completions, /v1/responses ...[/cyan]"):
                    rep = probe_openai_endpoints(port, model_alias, api_key)
                for k, (ok, detail) in rep.items():
                    icon = "[green]✓[/green]" if ok else "[red]✗[/red]"
                    console.print(f"  {icon} [bold]{k}[/bold]: {detail}")

            elif cmd == "c":
                cfg_path, bak_path = install_codex_profile(port, model_alias, api_key, ctx_size)
                console.print(f"[bold green]✓ 已写入 Codex Profile 到[/bold green] {cfg_path}")
                if bak_path:
                    console.print(f"[dim]原配置已备份至: {bak_path}[/dim]")
                console.print(
                    f"[cyan]运行方式：[/cyan] [green]export COLAB_QWEN_API_KEY={api_key} && codex --profile colab-qwen[/green]"
                )

            elif cmd == "u":
                with console.status("[cyan]查询当前账号 Colab 额度...[/cyan]"):
                    st = fetch_account_live_status(email)
                console.print(f"  账号: [bold]{email}[/bold]")
                console.print(f"  额度: {_format_ccu(st)}")
                console.print(f"  会话: {_format_sessions(st)}")

            elif cmd == "l":
                with console.status("[cyan]拉取远端 llama-server 日志...[/cyan]"):
                    logs = fetch_remote_server_logs(email, session_name, lines=35)
                console.print(Panel(logs or "(空)", title="远端 llama-server 日志", border_style="dim"))

            elif cmd == "s":
                if Confirm.ask("[bold red]确认停止并释放 Colab GPU 运行时？[/bold red]", default=True):
                    supervisor.stop()
                    with console.status("[yellow]正在释放 Colab GPU 算力...[/yellow]"):
                        out = stop_colab_session(email, session_name)
                    console.print(f"[green]✓ 已释放 Colab 会话:[/green] {out}")
                    return

            elif cmd == "q":
                supervisor.stop()
                console.print(
                    "[yellow]已断开本地隧道（Colab 后台继续运行）。下次运行 ./qwencolab 选择该账号即可秒连！[/yellow]"
                )
                return

            else:
                console.print("[dim]可用命令: t(测试) / c(写入Codex配置) / u(额度) / l(日志) / q(断开保留后台) / s(停止释放GPU)[/dim]")

    except KeyboardInterrupt:
        console.print("\n[yellow]收到中断信号 (Ctrl+C)[/yellow]")
        supervisor.stop()
        if Confirm.ask("是否同时停止并释放 Colab GPU（避免继续扣减额度）？", default=True):
            with console.status("[yellow]正在释放 Colab GPU...[/yellow]"):
                stop_colab_session(email, session_name)
            console.print("[green]✓ Colab GPU 已释放。[/green]")
        else:
            console.print("[yellow]已保留 Colab 后台运行，下次可秒连。[/yellow]")


def _format_kaggle_quota(st: Optional[KaggleLiveStatus]) -> str:
    if st is None:
        return "[dim]查询中...[/dim]"
    if not st.ok:
        return f"[red]需重新登录[/red] [dim]({st.error[:28]})[/dim]"
    if st.gpu_remaining_hours is None or st.gpu_total_hours is None:
        return "[yellow]未返回额度（请确认已绑定手机号）[/yellow]"
    color = "bold green" if st.gpu_remaining_hours >= 2.0 else ("yellow" if st.gpu_remaining_hours > 0 else "red")
    return f"[{color}]{st.gpu_remaining_hours:.2f}h / {st.gpu_total_hours:.0f}h[/{color}]"


def _add_kaggle_account_interactive() -> Optional[KaggleAccountRecord]:
    console.print(
        Panel(
            "[bold]添加 Kaggle 账号[/bold]\n\n"
            "  [cyan][1][/cyan] 浏览器一键 OAuth 登录 [green](最简单 · 推荐)[/green]\n"
            "  [cyan][2][/cyan] 粘贴 API Token (`KGAT_...`) [dim](多账号无痕切号推荐：kaggle.com/settings/api -> Generate New Token)[/dim]\n"
            "  [cyan][3][/cyan] 输入旧版 `kaggle.json` (`username` + `key`)\n\n"
            "[dim]注意：Kaggle 账号需在 Settings 中完成手机号验证，才会解锁每周 30 小时免费双卡 T4×2 与联网权限。[/dim]",
            border_style="blue",
            title="Kaggle 登录",
        )
    )
    mode = Prompt.ask("选择登录方式", choices=["1", "2", "3", "q"], default="1").strip().lower()
    if mode == "q":
        return None
    alias = Prompt.ask("账号备注（可选，例如 主号 / 小号1，回车跳过）", default="").strip()

    try:
        if mode == "1":
            console.print("[cyan]正在打开浏览器进行 Kaggle 官方 OAuth 授权，请在浏览器中点击允许...[/cyan]")
            rec = login_kaggle_oauth(alias=alias)
        elif mode == "2":
            console.print("[dim]请打开 https://www.kaggle.com/settings/api 点击 'Generate New Token' 复制 KGAT_...[/dim]")
            tok = Prompt.ask("[bold yellow]请粘贴 Kaggle API Token[/bold yellow]", password=True).strip()
            with console.status("[cyan]正在验证 Kaggle API Token...[/cyan]"):
                rec = login_kaggle_api_token(tok, alias=alias)
        else:
            uname = Prompt.ask("Kaggle username").strip()
            key = Prompt.ask("Kaggle API key", password=True).strip()
            with console.status("[cyan]正在验证 Kaggle 凭证...[/cyan]"):
                rec = login_kaggle_legacy_json(uname, key, alias=alias)
        console.print(f"[bold green]✓ Kaggle 登录成功:[/bold green] {rec.username}" + (f" ({rec.alias})" if rec.alias else ""))
        return rec
    except KeyboardInterrupt:
        console.print("\n[yellow]已取消登录。[/yellow]")
        return None
    except Exception as exc:
        console.print(f"[bold red]✗ Kaggle 登录失败:[/bold red] {exc}")
        return None


def _select_kaggle_account_interactive() -> Optional[KaggleAccountRecord]:
    while True:
        records = list_kaggle_accounts()
        if not records:
            console.print("\n[yellow]当前还没有保存任何 Kaggle 账号，先登录一个账号吧：[/yellow]")
            rec = _add_kaggle_account_interactive()
            if not rec:
                return None
            records = list_kaggle_accounts()

        with console.status("[cyan]正在并行查询各 Kaggle 账号本周免费 GPU 剩余时长...[/cyan]"):
            statuses = fetch_all_kaggle_live_status(records)

        table = Table(title="选择 Kaggle 账号 (免费双卡 T4 × 2 = 32 GB)", box=box.ROUNDED, header_style="bold cyan")
        table.add_column("#", style="bold yellow", width=4, justify="right")
        table.add_column("Kaggle 账号", style="bold white")
        table.add_column("备注", style="dim")
        table.add_column("本周剩余 GPU 额度")
        table.add_column("活跃会话")

        for idx, rec in enumerate(records, 1):
            st = statuses.get(rec.username)
            sess_str = "[bold green]运行中 (可秒连)[/bold green]" if (st and st.tunnel_healthy) else "[dim]无活跃任务[/dim]"
            table.add_row(str(idx), rec.username, rec.alias or "-", _format_kaggle_quota(st), sess_str)

        console.print()
        console.print(table)
        console.print(
            "[dim]输入编号选择账号  |  [bold]a[/bold] 添加新账号  |  [bold]d[/bold] 删除账号  |  [bold]r[/bold] 刷新额度  |  [bold]q[/bold] 返回[/dim]"
        )
        choice = Prompt.ask("请选择", default="1").strip().lower()
        if choice == "q":
            return None
        if choice == "a":
            _add_kaggle_account_interactive()
            continue
        if choice == "r":
            continue
        if choice == "d":
            del_idx = Prompt.ask("输入要删除的账号编号（回车取消）", default="").strip()
            if del_idx.isdigit() and 1 <= int(del_idx) <= len(records):
                target = records[int(del_idx) - 1]
                if Confirm.ask(f"确定移除本地保存的 Kaggle 账号 [bold]{target.username}[/bold] 吗？", default=False):
                    remove_kaggle_account(target.username)
                    console.print(f"[green]已移除 {target.username}[/green]")
            continue

        if choice.isdigit() and 1 <= int(choice) <= len(records):
            selected = records[int(choice) - 1]
            st = statuses.get(selected.username)
            if st and not st.ok:
                console.print(f"[yellow]Kaggle 账号 {selected.username} 凭证已失效，请重新登录。[/yellow]")
                if Confirm.ask("立即重新登录？", default=True):
                    _add_kaggle_account_interactive()
                continue
            touch_kaggle_account_used(selected.username)
            return selected

        console.print("[red]无效输入，请重试。[/red]")


def _run_kaggle_session_loop(
    *,
    proxy_ctrl: KaggleProxyController,
    active_sess: KaggleActiveSession,
    port: int,
) -> None:
    console.print(
        f"[bold]当前速度模式：[/bold][green]{proxy_ctrl.speed_mode}[/green]（按 [cyan]m[/cyan] 实时切换 fast/balanced/deep）\n"
        "[bold]控制命令：[/bold] "
        "[cyan]m[/cyan] 切速度模式  |  "
        "[cyan]p[/cyan] 实时进度  |  "
        "[cyan]t[/cyan] 测试 API  |  "
        "[cyan]c[/cyan] 写入 Codex  |  "
        "[cyan]u[/cyan] 查额度  |  "
        "[cyan]l[/cyan] 远端日志  |  "
        "[yellow]q[/yellow] 断开(留后台)  |  "
        "[red]s[/red] 远程关机"
    )
    try:
        while True:
            cmd = Prompt.ask(f"\n[bold cyan]qwencolab(kaggle/{proxy_ctrl.speed_mode})>[/bold cyan]", default="").strip().lower()
            if not cmd:
                ok_txt = "[green]已连接[/green]" if proxy_ctrl.connected else "[yellow]待检测[/yellow]"
                console.print(
                    f"代理状态: {ok_txt} | 模式: {proxy_ctrl.speed_mode} | 本地: http://127.0.0.1:{port}/v1 -> 远端: {active_sess.tunnel_url}"
                )
                continue

            if cmd == "m":
                _switch_speed_mode_interactive(proxy_ctrl)
            elif cmd == "p":
                _print_live_slot_progress(port, active_sess.api_key)
            elif cmd == "t":
                with console.status("[cyan]正在测试 /v1/models, /v1/chat/completions, /v1/responses ...[/cyan]"):
                    rep = probe_openai_endpoints(port, active_sess.model_alias, active_sess.api_key)
                for k, (ok, detail) in rep.items():
                    icon = "[green]✓[/green]" if ok else "[red]✗[/red]"
                    console.print(f"  {icon} [bold]{k}[/bold]: {detail}")

            elif cmd == "c":
                cfg_path, bak_path = install_codex_profile(
                    port, active_sess.model_alias, active_sess.api_key, active_sess.ctx_size
                )
                console.print(f"[bold green]✓ 已写入 Codex Profile 到[/bold green] {cfg_path}")
                if bak_path:
                    console.print(f"[dim]原配置已备份至: {bak_path}[/dim]")
                console.print(
                    f"[cyan]运行方式：[/cyan] [green]export COLAB_QWEN_API_KEY={active_sess.api_key} && codex --profile colab-qwen[/green]"
                )

            elif cmd == "u":
                with console.status("[cyan]查询 Kaggle 本周 GPU 剩余额度...[/cyan]"):
                    st = fetch_kaggle_live_status(active_sess.username)
                console.print(f"  账号: [bold]{active_sess.username}[/bold]")
                console.print(f"  额度: {_format_kaggle_quota(st)}")
                if st.quota_refresh:
                    console.print(f"  重置时间: [dim]{st.quota_refresh}[/dim]")

            elif cmd == "l":
                with console.status("[cyan]拉取 Kaggle 远端 llama-server 日志...[/cyan]"):
                    logs = fetch_kaggle_remote_logs(active_sess, lines=35)
                console.print(Panel(logs or "(空)", title="Kaggle 远端 llama-server 日志", border_style="dim"))

            elif cmd == "s":
                if Confirm.ask("[bold red]确认远程停止并释放 Kaggle GPU？[/bold red]", default=True):
                    proxy_ctrl.stop()
                    with console.status("[yellow]正在发送优雅关机指令释放 Kaggle GPU...[/yellow]"):
                        ok, msg = shutdown_kaggle_remote(active_sess)
                    if ok:
                        console.print(f"[green]✓ 已发送关机信号，Kaggle GPU 正在释放 ({msg})。[/green]")
                    else:
                        console.print(f"[yellow]远程关机请求返回 ({msg})，如仍运行可在 kaggle.com/code 手动停止。[/yellow]")
                    return

            elif cmd == "q":
                proxy_ctrl.stop()
                console.print(
                    "[yellow]已断开本地代理（Kaggle 后台继续运行）。下次运行 ./qwencolab -> Kaggle 选择该账号即可 0 秒秒连！[/yellow]"
                )
                return

            else:
                console.print("[dim]可用命令: t(测试) / c(写入Codex配置) / u(额度) / l(日志) / q(断开保留后台) / s(远程关机释放GPU)[/dim]")

    except KeyboardInterrupt:
        console.print("\n[yellow]收到中断信号 (Ctrl+C)[/yellow]")
        proxy_ctrl.stop()
        if Confirm.ask("是否同时远程停止并释放 Kaggle GPU（停止消耗每周 30h 额度）？", default=True):
            with console.status("[yellow]正在释放 Kaggle GPU...[/yellow]"):
                shutdown_kaggle_remote(active_sess)
            console.print("[green]✓ 已发送 Kaggle GPU 释放指令。[/green]")
        else:
            console.print("[yellow]已保留 Kaggle 后台运行，下次可秒连。[/yellow]")


def run_kaggle_wizard() -> int:
    account = _select_kaggle_account_interactive()
    if not account:
        return 0

    with console.status(f"[cyan]检查 Kaggle 账号 {account.username} 活跃状态...[/cyan]"):
        live = fetch_kaggle_live_status(account.username)

    reattach_sess: Optional[KaggleActiveSession] = None
    if live.active_session and live.tunnel_healthy:
        console.print(
            f"\n[bold green]检测到该 Kaggle 账号已有活跃模型服务：[/bold green]"
            f"{live.active_session.model_name} ({live.active_session.tunnel_url})"
        )
        action = Prompt.ask(
            "选择操作：[1] 直接秒连现有模型（0 秒冷启动）  [2] 停掉旧任务并重新部署  [3] 仅远程关机释放 GPU",
            choices=["1", "2", "3"],
            default="1",
        )
        if action == "3":
            with console.status("[yellow]正在释放 Kaggle GPU...[/yellow]"):
                shutdown_kaggle_remote(live.active_session)
            console.print("[green]✓ 已发送 Kaggle GPU 关机指令。[/green]")
            return 0
        if action == "1":
            reattach_sess = live.active_session
        else:
            with console.status("[yellow]正在停止旧 Kaggle 任务...[/yellow]"):
                shutdown_kaggle_remote(live.active_session)
            time.sleep(2.0)

    port = _pick_local_port(DEFAULT_LOCAL_PORT)
    api_key = os.environ.get("COLAB_QWEN_API_KEY") or DEFAULT_API_KEY
    gpu = KAGGLE_GPU_PROFILES[0]

    if reattach_sess is not None:
        active_sess = reattach_sess
    else:
        preset, ctx_size = _select_model_interactive(gpu)
        model_alias = DEFAULT_MODEL_ALIAS
        control_token = secrets.token_hex(24)

        console.print()
        console.rule("[bold cyan]开始 Kaggle 免费双卡 T4 × 2 极速部署[/bold cyan]")
        t_all = time.time()

        console.print("[bold cyan][1/3][/bold cyan] 解析最新预编译 llama.cpp (Ubuntu CUDA 12.8) 发行版...")
        assets = resolve_latest_llama_cuda_assets()
        console.print(f"  [dim]使用版本: {assets.tag} (零编译 · 双卡 T4 自动分层卸载)[/dim]")

        console.print(
            f"[bold cyan][2/3][/bold cyan] 推送私有 Kaggle GPU 内核并实时拉取 {preset.filename} ({preset.size_gb:.2f} GB)..."
        )
        deploy_cfg = KaggleDeployConfig(
            model_url=preset.download_url,
            model_filename=preset.local_filename,
            model_alias=model_alias,
            api_key=api_key,
            ctx_size=ctx_size,
            kv_cache_type=gpu.kv_cache_type,
            llama_tag=assets.tag,
            llama_bin_url=assets.bin_url,
            llama_cudart_url=assets.cudart_url,
            control_token=control_token,
            hf_token=os.environ.get("HF_TOKEN", ""),
            has_mtp=preset.has_mtp,
            is_qwen4=preset.is_qwen4,
            extra_downloads=tuple(preset.extra_downloads),
            is_muse_glimmer=preset.is_muse_glimmer,
            draft_url=preset.draft_download_url,
            draft_filename=preset.draft_local_filename,
            draft_n_max=preset.draft_n_max,
            lora_url=preset.lora_download_url,
            lora_filename=preset.lora_local_filename,
        )
        kernel_ref, tunnel_url = deploy_and_wait_kaggle_kernel(
            account.username,
            deploy_cfg,
            gpu_machine_shape=gpu.key,
            on_line=lambda line: console.print(f"  {line}", style="white", markup=False),
        )
        active_sess = KaggleActiveSession(
            username=account.username,
            kernel_ref=kernel_ref,
            tunnel_url=tunnel_url,
            control_token=control_token,
            model_alias=model_alias,
            model_name=preset.name,
            ctx_size=ctx_size,
            api_key=api_key,
            started_at=time.time(),
        )
        save_active_kaggle_session(active_sess)
        console.print(f"[green]✓ Kaggle 双卡服务已就绪 (累计耗时 {time.time() - t_all:.1f}s)[/green]")
        notify_gpu_ready(
            title="QwenColab 算力已就绪",
            message=f"账号 {active_sess.username} 的 Kaggle 双卡 T4 LLM 服务已上线！",
            speech_text=f"抢卡成功，账号 {active_sess.username} 的双卡 T4 模型服务已就绪，请回来操作",
            repeat_chime=2,
            blocking=False,
        )

    console.print(
        f"[bold cyan][3/3][/bold cyan] 启动本地 Codex 兼容代理 -> [bold]http://127.0.0.1:{port}/v1[/bold] ..."
    )
    proxy_ctrl = KaggleProxyController(local_port=port, tunnel_url=active_sess.tunnel_url)
    if not proxy_ctrl.start():
        proxy_ctrl.stop()
        console.print(f"[bold red]✗ 无法连接到 Kaggle 隧道:[/bold red] {active_sess.tunnel_url}")
        return 1

    _render_ready_dashboard(
        email=f"Kaggle: {active_sess.username}",
        gpu_label=gpu.label,
        model_name=active_sess.model_name,
        model_alias=active_sess.model_alias,
        port=port,
        api_key=active_sess.api_key,
        ctx_size=active_sess.ctx_size,
        session_name=active_sess.kernel_ref,
    )
    _run_kaggle_session_loop(proxy_ctrl=proxy_ctrl, active_sess=active_sess, port=port)
    return 0


def run_colab_wizard() -> int:
    ensure_ed25519_ssh_key()

    account = _select_account_interactive()
    if not account:
        return 0

    with console.status(f"[cyan]检查账号 {account.email} 活跃状态...[/cyan]"):
        live_status = fetch_account_live_status(account.email)

    session_name = DEFAULT_SESSION_NAME
    reattach_meta: Optional[dict] = None
    existing_gpu_label = "Colab GPU"

    # Check if this account already has a running `qwen38` session with healthy llama-server
    st_cmd = run_colab_cmd(account.email, ["status", "-s", session_name])
    if st_cmd.returncode == 0 and f"[{session_name}]" in st_cmd.stdout:
        console.print(f"\n[bold green]检测到该账号已有活跃 Colab 会话：[/bold green]{st_cmd.stdout.strip()}")
        action = Prompt.ask(
            "选择操作：[1] 直接秒连现有模型（0 秒冷启动）  [2] 在现有 VM 上重装/切换模型  [3] 销毁并新建 GPU  [4] 仅停止并释放 GPU",
            choices=["1", "2", "3", "4"],
            default="1",
        )
        if action == "4":
            with console.status("[yellow]正在释放 Colab GPU...[/yellow]"):
                out = stop_colab_session(account.email, session_name)
            console.print(f"[green]✓ {out}[/green]")
            return 0
        if action == "1":
            with console.status("[cyan]探测远端 llama-server 健康状态...[/cyan]"):
                reattach_meta = check_remote_llama_running(account.email, session_name, DEFAULT_REMOTE_PORT)
            if reattach_meta is None:
                console.print("[yellow]远端 llama-server 当前未运行，将转为部署模型。[/yellow]")
        elif action == "3":
            with console.status("[yellow]正在销毁旧会话...[/yellow]"):
                stop_colab_session(account.email, session_name)

    port = _pick_local_port(DEFAULT_LOCAL_PORT)
    api_key = os.environ.get("COLAB_QWEN_API_KEY") or DEFAULT_API_KEY

    if reattach_meta is not None:
        model_alias = reattach_meta.get("model_alias", DEFAULT_MODEL_ALIAS)
        model_name = reattach_meta.get("model_filename", model_alias)
        ctx_size = int(reattach_meta.get("ctx_size", 65536))
    else:
        gpu = _select_gpu_interactive(live_status)
        preset, ctx_size = _select_model_interactive(gpu)
        model_alias = DEFAULT_MODEL_ALIAS

        console.print()
        console.rule("[bold cyan]开始极速冷启动部署[/bold cyan]")
        t_all = time.time()

        # Step 1: Allocate GPU with 120s timeout & graceful fallback if out of stock
        alloc_timeout = 120
        while True:
            console.print(
                f"[bold cyan][1/4][/bold cyan] 申请 / 复用 Colab [bold]{gpu.key}[/bold] GPU 运行时（最长等待 {alloc_timeout}s）..."
            )
            try:
                ensure_colab_session(
                    account.email,
                    session_name,
                    gpu.key,
                    alloc_timeout_sec=alloc_timeout,
                    on_line=lambda line: console.print(f"  {line}", style="dim", markup=False),
                )
                break
            except ColabAllocError as err:
                console.print(
                    Panel(
                        f"[bold red]{err.reason}[/bold red]\n\n"
                        "[dim]说明：Colab 申请高端 GPU 冷启动有时需要 60–120 秒；若网页端该卡为黑色可选，"
                        "可按 [bold]r[/bold] 加长等待重试，或改选其他有货显卡。[/dim]",
                        title=f"申请 {err.gpu} 未成功",
                        border_style="red",
                    )
                )
                # Build quick fallback options excluding ineligible GPUs
                ineligible = set(live_status.ineligible_gpus) if (live_status and live_status.ok) else set()
                fallback_gpus = [g for g in GPU_PROFILES if g.key != gpu.key and g.key not in ineligible]
                opts_lines = [f"  [{i}] 改试 {g.label}" for i, g in enumerate(fallback_gpus, 1)]
                opts_lines.append(f"  [r] 重试当前显卡 {gpu.key}（延长等待至 180s）")
                opts_lines.append("  [q] 退出")
                console.print("\n".join(opts_lines))
                pick = Prompt.ask("请选择下一步", default="r").strip().lower()
                if pick == "q":
                    return 1
                if pick == "r":
                    alloc_timeout = 180
                    continue
                if pick.isdigit() and 1 <= int(pick) <= len(fallback_gpus):
                    gpu = fallback_gpus[int(pick) - 1]
                    alloc_timeout = 120
                    # If falling back to T4 (16GB) with a large 4-bit model, offer automatic adjustment
                    if gpu.vram_gb < preset.min_vram_gb:
                        t4_rec = get_model_preset(gpu.recommended_model_key)
                        if t4_rec and Confirm.ask(
                            f"[yellow]当前所选模型 ({preset.size_gb:.2f} GB) 超过 {gpu.key} ({gpu.vram_gb}GB) 显存，是否自动切换为推荐的 {t4_rec.name} ({t4_rec.size_gb:.2f} GB, 16K 上下文)？[/yellow]",
                            default=True,
                        ):
                            preset = t4_rec
                            ctx_size = gpu.default_ctx
                    continue
                console.print("[yellow]无效输入，将重试当前显卡。[/yellow]")

        existing_gpu_label = gpu.label
        model_name = preset.name

        console.print("[bold cyan][2/4][/bold cyan] 解析最新预编译 llama.cpp (Ubuntu CUDA 12.8) 发行版...")
        assets = resolve_latest_llama_cuda_assets()
        console.print(f"  [dim]使用版本: {assets.tag} (零编译极速启动)[/dim]")

        console.print(
            f"[bold cyan][3/4][/bold cyan] 远端并行拉取 llama-server + {preset.filename} ({preset.size_gb:.2f} GB) 并载入显存..."
        )
        deploy_cfg = RemoteDeployConfig(
            model_url=preset.download_url,
            model_filename=preset.local_filename,
            model_alias=model_alias,
            api_key=api_key,
            remote_port=DEFAULT_REMOTE_PORT,
            ctx_size=ctx_size,
            kv_cache_type=gpu.kv_cache_type,
            llama_tag=assets.tag,
            llama_bin_url=assets.bin_url,
            llama_cudart_url=assets.cudart_url,
            hf_token=os.environ.get("HF_TOKEN", ""),
            gpu_hint=gpu.key,
            has_mtp=preset.has_mtp,
            is_qwen4=preset.is_qwen4,
            extra_downloads=tuple(preset.extra_downloads),
            is_muse_glimmer=preset.is_muse_glimmer,
            draft_url=preset.draft_download_url,
            draft_filename=preset.draft_local_filename,
            draft_n_max=preset.draft_n_max,
            lora_url=preset.lora_download_url,
            lora_filename=preset.lora_local_filename,
        )
        deploy_model_on_colab(
            account.email,
            session_name,
            deploy_cfg,
            on_line=lambda line: console.print(f"  {line}", style="white", markup=False),
        )
        console.print(f"[green]✓ 远端服务已就绪 (累计耗时 {time.time() - t_all:.1f}s)[/green]")

    console.print(f"[bold cyan][4/4][/bold cyan] 建立加密 SSH 本地隧道 -> [bold]http://127.0.0.1:{port}/v1[/bold] ...")
    supervisor = SshTunnelSupervisor(
        email=account.email,
        session_name=session_name,
        local_port=port,
        remote_port=DEFAULT_REMOTE_PORT,
        on_event=lambda msg: console.print(f"\n[yellow][隧道] {msg}[/yellow]"),
    )
    if not supervisor.start(wait_ready_seconds=30.0):
        err = supervisor.last_error or "健康检查超时"
        supervisor.stop()
        console.print(f"[bold red]✗ 本地隧道建立失败:[/bold red] {err}")
        return 1

    _render_ready_dashboard(
        email=account.email,
        gpu_label=existing_gpu_label,
        model_name=model_name,
        model_alias=model_alias,
        port=port,
        api_key=api_key,
        ctx_size=ctx_size,
        session_name=session_name,
    )

    _run_interactive_session_loop(
        supervisor=supervisor,
        email=account.email,
        session_name=session_name,
        port=port,
        model_alias=model_alias,
        api_key=api_key,
        ctx_size=ctx_size,
    )
    return 0


def _select_image_preset_interactive(default_kind: Optional[str] = None) -> ImageModelPreset:
    table = Table(
        title="选择 ComfyUI 多模态预设（原生 4K 生图 · Sulphur 3 无审查视频+配音）",
        box=box.ROUNDED,
        header_style="bold cyan",
        show_lines=True,
    )
    table.add_column("#", style="bold yellow", width=4, justify="right")
    table.add_column("类型", justify="center", no_wrap=True)
    table.add_column("模型组合", style="bold white")
    table.add_column("总下载", justify="right", style="cyan", no_wrap=True)
    table.add_column("标签", style="green", no_wrap=True)
    table.add_column("傻瓜说明", style="dim")

    default_idx = "1"
    for idx, p in enumerate(IMAGE_MODEL_PRESETS, 1):
        kind_tag = "[magenta]🎬 视频+配音[/magenta]" if p.kind == "video" else "[cyan]🖼️ 4K 生图[/cyan]"
        if default_kind == "video" and p.kind == "video" and default_idx == "1":
            default_idx = str(idx)
        table.add_row(str(idx), kind_tag, p.name, f"{p.total_gb:.1f} GB", p.badge, p.notes)

    console.print()
    console.print(table)
    console.print(
        "[dim]提示：选 [bold]#1[/bold] 跑原生 4K 生图/修图；选 [bold]#4[/bold] 跑 Sulphur 3 无审查视频 + 32kHz 立体声配音（已含 8 步 Turbo 加速）。[/dim]"
    )
    while True:
        raw = Prompt.ask("选择预设编号", default=default_idx).strip()
        if raw.isdigit() and 1 <= int(raw) <= len(IMAGE_MODEL_PRESETS):
            return IMAGE_MODEL_PRESETS[int(raw) - 1]
        console.print("[red]请输入有效编号。[/red]")


def _render_comfyui_ready_panel(
    *,
    platform_label: str,
    account_label: str,
    url: str,
    model_name: str,
    kind: str = "image",
) -> None:
    is_video = (kind == "video") or ("sulphur" in model_name.lower()) or ("视频" in model_name)
    if is_video:
        wf_lines = (
            "[bold yellow]开箱即用 Sulphur 3 视频工作流（在 ComfyUI 左侧 Workflows 面板直接点开）：[/bold yellow]\n"
            "  1. [bold]Sulphur3-T2V-Turbo8Step-Ready.json[/bold]  [dim](无审查文生视频 + 32kHz 立体声配音 · 8 步 Turbo · 已适配双 T4 默认 832×480 / 3s)[/dim]\n"
            "  2. [bold]Sulphur3-I2V-Turbo8Step-Ready.json[/bold]  [dim](无审查图生视频 + 立体声配音 · 8 步 Turbo · 传首帧图直接动起来)[/dim]\n"
            "[dim]提示：双卡 T4 上想把 32B 文本编码器放到第 2 张卡，可在工作流里把 CLIPLoaderGGUF 换成 CLIPLoaderGGUFMultiGPU 选 cuda:1；若要更长/720p 建议用 Q3_K_M 或 Colab G4。[/dim]"
        )
        title = "[bold green]ComfyUI + Sulphur 3 无审查视频已就绪[/bold green]"
    else:
        wf_lines = (
            "[bold yellow]开箱即用工作流（在 ComfyUI 左侧 Workflows 面板直接点开）：[/bold yellow]\n"
            "  1. [bold]MiniMax-H3-Image-T2I-Ready.json[/bold]  [dim](精简 8 节点 · 6 步采样 · 默认 2048×2048，可改最高 4096×4096 · 已开启 Tiled VAE 防爆显存)[/dim]\n"
            "  2. [bold]image_minimax_h3_image_edit_GGUF.json[/bold]  [dim](官方多图参考编辑 / 换人工作流，已自动替换 GGUF 加载器)[/dim]\n"
            "[dim]提示：在双卡 T4 上若想把 Text Encoder 放到第 2 张卡，可在节点搜索 `CLIPLoaderGGUFMultiGPU` 选 cuda:1。[/dim]"
        )
        title = "[bold green]ComfyUI + MiniMax-H3-Image 已就绪[/bold green]"

    info = (
        f"[bold green]● ComfyUI WebUI 运行中[/bold green]   "
        f"[dim]平台:[/dim] [magenta]{platform_label}[/magenta]   "
        f"[dim]账号:[/dim] [white]{account_label}[/white]\n"
        f"[dim]模型:[/dim] [white]{model_name}[/white]\n\n"
        f"[bold cyan]浏览器打开地址:[/bold cyan]  [bold white][link={url}]{url}[/link][/bold white]\n\n"
        f"{wf_lines}"
    )
    console.print()
    console.print(Panel(info, title=title, border_style="green", padding=(1, 2)))


def run_comfyui_wizard(default_kind: Optional[str] = None) -> int:
    table = Table(title="ComfyUI (MiniMax-H3 4K 生图 / Sulphur 3 无审查视频) — 选择算力平台", box=box.ROUNDED, header_style="bold cyan")
    table.add_column("#", style="bold yellow", width=4, justify="right")
    table.add_column("平台", style="bold white")
    table.add_column("说明", style="dim")
    table.add_row("1", "Kaggle [green](免费双卡 T4 × 2 = 32 GB)[/green]", "每周 30h 免费 · 跑 4K 生图或 Sulphur 3 (8步Turbo) 视频+配音 · 浏览器直连加密地址")
    table.add_row("2", "Google Colab (L4 / G4 96GB / A100 / T4)", "G4 96GB / A100 跑原生 4K 生图 & Sulphur 3 视频极速 · 本地映射 http://127.0.0.1:8188")
    console.print()
    console.print(table)
    pick = Prompt.ask("请选择平台", choices=["1", "2", "q"], default="1").strip().lower()
    if pick == "q":
        return 0

    if pick == "1":
        # Kaggle ComfyUI flow
        account = _select_kaggle_account_interactive()
        if not account:
            return 0
        existing = load_active_kaggle_comfy_session(account.username)
        reattach = None
        if existing and existing.tunnel_url and check_comfy_health(existing.tunnel_url, timeout=4.0):
            console.print(f"\n[bold green]检测到该 Kaggle 账号已有运行中的 ComfyUI：[/bold green]{existing.tunnel_url}")
            act = Prompt.ask(
                "选择操作：[1] 直接打开现有 ComfyUI（0 秒）  [2] 关掉旧任务重新部署  [3] 仅远程关机释放 GPU",
                choices=["1", "2", "3"],
                default="1",
            )
            if act == "3":
                with console.status("[yellow]正在远程关闭 Kaggle ComfyUI...[/yellow]"):
                    shutdown_kaggle_comfy_remote(existing)
                console.print("[green]✓ 已发送关机指令。[/green]")
                return 0
            if act == "1":
                reattach = existing
            else:
                with console.status("[yellow]正在停止旧任务...[/yellow]"):
                    shutdown_kaggle_comfy_remote(existing)
                time.sleep(2.0)

        preset_kind = "image"
        if reattach is not None:
            active_sess = reattach
            preset_kind = "video" if ("sulphur" in (active_sess.model_alias + active_sess.model_name).lower()) else "image"
        else:
            preset = _select_image_preset_interactive(default_kind=default_kind)
            preset_kind = preset.kind
            ctrl_tok = secrets.token_hex(24)
            console.print()
            console.rule(f"[bold cyan]开始在 Kaggle 双卡 T4 部署 ComfyUI + {preset.name}[/bold cyan]")
            t_all = time.time()
            cfg = ComfyDeployConfig(
                mode="kaggle",
                preset=preset,
                control_token=ctrl_tok,
                hf_token=os.environ.get("HF_TOKEN", ""),
            )
            kernel_ref, ui_url, ctrl_url = deploy_comfyui_on_kaggle(
                account.username,
                cfg,
                on_line=lambda line: console.print(f"  {line}", style="white", markup=False),
            )
            active_sess = KaggleActiveSession(
                username=account.username,
                kernel_ref=kernel_ref,
                tunnel_url=ui_url,
                control_token=f"{ctrl_url}|{ctrl_tok}",
                model_alias=preset.key,
                model_name=preset.name,
                ctx_size=2048,
                api_key="",
                started_at=time.time(),
            )
            console.print(f"[green]✓ ComfyUI 已就绪 (耗时 {time.time() - t_all:.1f}s)[/green]")

        _render_comfyui_ready_panel(
            platform_label="Kaggle 免费双卡 T4 × 2 (32 GB)",
            account_label=active_sess.username,
            url=active_sess.tunnel_url,
            model_name=active_sess.model_name,
            kind=preset_kind,
        )
        if Confirm.ask("立即在默认浏览器中打开 ComfyUI？", default=True):
            webbrowser.open(active_sess.tunnel_url)

        console.print(
            "[bold]控制命令：[/bold] "
            "[cyan]o[/cyan] 打开浏览器  |  "
            "[cyan]u[/cyan] 查本周额度  |  "
            "[cyan]l[/cyan] 远端日志  |  "
            "[yellow]q[/yellow] 退出(保留后台)  |  "
            "[red]s[/red] 远程关机释放 Kaggle GPU"
        )
        try:
            while True:
                cmd = Prompt.ask("\n[bold cyan]comfyui(kaggle)>[/bold cyan]", default="").strip().lower()
                if cmd == "o":
                    webbrowser.open(active_sess.tunnel_url)
                elif cmd == "u":
                    st = fetch_kaggle_live_status(active_sess.username)
                    console.print(f"  额度: {_format_kaggle_quota(st)}")
                elif cmd == "l":
                    console.print(Panel(fetch_kaggle_comfy_logs(active_sess), title="ComfyUI 远端日志", border_style="dim"))
                elif cmd == "s":
                    if Confirm.ask("[bold red]确认远程停止并释放 Kaggle GPU？[/bold red]", default=True):
                        ok, msg = shutdown_kaggle_comfy_remote(active_sess)
                        console.print(f"[green]✓ 已发送关机信号 ({msg})[/green]" if ok else f"[yellow]{msg}[/yellow]")
                        return 0
                elif cmd == "q":
                    console.print("[yellow]已退出本地控制台（Kaggle ComfyUI 后台继续运行，下次可 0 秒秒连）。[/yellow]")
                    return 0
                else:
                    ok = check_comfy_health(active_sess.tunnel_url, timeout=4.0)
                    console.print(f"状态: {'[green]在线[/green]' if ok else '[yellow]检查异常[/yellow]'} | 地址: {active_sess.tunnel_url}")
        except KeyboardInterrupt:
            if Confirm.ask("\n是否同时远程停止并释放 Kaggle GPU？", default=True):
                shutdown_kaggle_comfy_remote(active_sess)
                console.print("[green]✓ 已释放 Kaggle GPU。[/green]")
            return 0

    else:
        # Colab ComfyUI flow
        ensure_ed25519_ssh_key()
        account = _select_account_interactive()
        if not account:
            return 0
        with console.status(f"[cyan]检查账号 {account.email} 活跃状态...[/cyan]"):
            live_status = fetch_account_live_status(account.email)

        reattach_ok = False
        st_cmd = run_colab_cmd(account.email, ["status", "-s", COMFY_COLAB_SESSION])
        if st_cmd.returncode == 0 and f"[{COMFY_COLAB_SESSION}]" in st_cmd.stdout:
            console.print(f"\n[bold green]检测到已有 ComfyUI 会话：[/bold green]{st_cmd.stdout.strip()}")
            act = Prompt.ask(
                "选择操作：[1] 直接秒连现有 ComfyUI（0 秒）  [2] 在现有 VM 重装  [3] 销毁新建 GPU  [4] 仅停止释放 GPU",
                choices=["1", "2", "3", "4"],
                default="1",
            )
            if act == "4":
                stop_colab_session(account.email, COMFY_COLAB_SESSION)
                console.print("[green]✓ 已释放 Colab ComfyUI GPU。[/green]")
                return 0
            if act == "1":
                with console.status("[cyan]探测远端 ComfyUI 状态...[/cyan]"):
                    reattach_ok = check_colab_comfy_running(account.email)
            elif act == "3":
                stop_colab_session(account.email, COMFY_COLAB_SESSION)

        port = _pick_local_port(COMFY_DEFAULT_LOCAL_PORT)
        model_label = "ComfyUI 多模态模型 (GGUF)"
        gpu_label = "Colab GPU"
        preset_kind = default_kind or "image"

        if not reattach_ok:
            gpu = _select_gpu_interactive(live_status)
            gpu_label = gpu.label
            preset = _select_image_preset_interactive(default_kind=default_kind)
            model_label = preset.name
            preset_kind = preset.kind
            console.print()
            console.rule(f"[bold cyan]开始在 Google Colab 部署 ComfyUI + {preset.name}[/bold cyan]")
            t_all = time.time()
            cfg = ComfyDeployConfig(
                mode="colab",
                preset=preset,
                hf_token=os.environ.get("HF_TOKEN", ""),
            )
            deploy_comfyui_on_colab(
                account.email,
                gpu.key,
                cfg,
                on_line=lambda line: console.print(f"  {line}", style="white", markup=False),
            )
            console.print(f"[green]✓ 远端 ComfyUI 已就绪 (耗时 {time.time() - t_all:.1f}s)[/green]")

        console.print(f"[bold cyan]建立加密 SSH 本地隧道 -> http://127.0.0.1:{port} ...[/bold cyan]")
        sup = ColabComfyTunnelSupervisor(
            email=account.email,
            local_port=port,
            on_event=lambda m: console.print(f"\n[yellow][隧道] {m}[/yellow]"),
        )
        if not sup.start(wait_ready_seconds=30.0):
            sup.stop()
            console.print("[bold red]✗ ComfyUI 本地隧道建立失败。[/bold red]")
            return 1

        ui_url = f"http://127.0.0.1:{port}"
        _render_comfyui_ready_panel(
            platform_label=f"Google Colab ({gpu_label})",
            account_label=account.email,
            url=ui_url,
            model_name=model_label,
            kind=preset_kind,
        )
        if Confirm.ask("立即在默认浏览器中打开 ComfyUI？", default=True):
            webbrowser.open(ui_url)

        console.print(
            "[bold]控制命令：[/bold] "
            "[cyan]o[/cyan] 打开浏览器  |  "
            "[cyan]u[/cyan] 查额度  |  "
            "[cyan]l[/cyan] 远端日志  |  "
            "[yellow]q[/yellow] 断开隧道(保留后台)  |  "
            "[red]s[/red] 停止释放 Colab GPU"
        )
        try:
            while True:
                cmd = Prompt.ask("\n[bold cyan]comfyui(colab)>[/bold cyan]", default="").strip().lower()
                if cmd == "o":
                    webbrowser.open(ui_url)
                elif cmd == "u":
                    st = fetch_account_live_status(account.email)
                    console.print(f"  额度: {_format_ccu(st)}")
                elif cmd == "l":
                    console.print(Panel(fetch_colab_comfy_logs(account.email), title="ComfyUI 远端日志", border_style="dim"))
                elif cmd == "s":
                    if Confirm.ask("[bold red]确认停止并释放 Colab ComfyUI GPU？[/bold red]", default=True):
                        sup.stop()
                        stop_colab_session(account.email, COMFY_COLAB_SESSION)
                        console.print("[green]✓ 已释放 Colab GPU。[/green]")
                        return 0
                elif cmd == "q":
                    sup.stop()
                    console.print("[yellow]已断开隧道（Colab 后台继续运行，下次可 0 秒秒连）。[/yellow]")
                    return 0
                else:
                    console.print(f"隧道状态: {'[green]已连接[/green]' if sup.connected else '[yellow]重连中[/yellow]'} | 地址: {ui_url}")
        except KeyboardInterrupt:
            sup.stop()
            if Confirm.ask("\n是否同时停止并释放 Colab ComfyUI GPU？", default=True):
                stop_colab_session(account.email, COMFY_COLAB_SESSION)
                console.print("[green]✓ 已释放 Colab GPU。[/green]")
            return 0


def _select_voxcpm_preset_interactive() -> VoxCpmModelPreset:
    table = Table(
        title=f"选择 VoxCPM 语音合成 / 克隆模型 (仓库: {VOXCPM_REPO_URL})",
        box=box.ROUNDED,
        header_style="bold cyan",
        show_lines=True,
    )
    table.add_column("#", style="bold yellow", width=4, justify="right")
    table.add_column("模型", style="bold white")
    table.add_column("体积", justify="right", style="cyan", no_wrap=True)
    table.add_column("标签", style="green", no_wrap=True)
    table.add_column("傻瓜说明", style="dim")

    for idx, p in enumerate(VOXCPM_PRESETS, 1):
        table.add_row(str(idx), p.name, f"{p.size_gb:.2f} GB", p.badge, p.notes)

    console.print()
    console.print(table)
    while True:
        raw = Prompt.ask("选择模型编号（直接回车选 #1）", default="1").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(VOXCPM_PRESETS):
            return VOXCPM_PRESETS[int(raw) - 1]
        console.print("[red]请输入有效编号。[/red]")


def _render_voxcpm_ready_panel(*, platform_label: str, account_label: str, url: str, model_name: str) -> None:
    info = (
        f"[bold green]● VoxCPM2 Gradio WebUI 运行中[/bold green]   "
        f"[dim]平台:[/dim] [magenta]{platform_label}[/magenta]   "
        f"[dim]账号:[/dim] [white]{account_label}[/white]\n"
        f"[dim]项目:[/dim] [white]{VOXCPM_REPO_URL}[/white]\n"
        f"[dim]模型:[/dim] [white]{model_name}[/white]\n\n"
        f"[bold cyan]浏览器打开地址:[/bold cyan]  [bold white][link={url}]{url}[/link][/bold white]\n\n"
        "[bold yellow]三大核心玩法（打开网页即可直接体验）：[/bold yellow]\n"
        "  1. [bold]🎨 音色设计 (Voice Design)[/bold]  [dim]无需参考音频，直接用文字描述性别/年龄/语气/情感凭空捏声线[/dim]\n"
        "  2. [bold]🎛️ 可控克隆 (Controllable Cloning)[/bold]  [dim]上传几秒参考音频 + 风格指令，保音色同时调情绪和语速[/dim]\n"
        "  3. [bold]🎙️ 极致克隆 (Ultimate Cloning)[/bold]  [dim]开启极致克隆 + 内置 SenseVoice 自动识别参考文本，1:1 复刻细节[/dim]"
    )
    console.print()
    console.print(Panel(info, title="[bold green]VoxCPM2 语音合成 & 声音克隆已就绪[/bold green]", border_style="green", padding=(1, 2)))


def run_voxcpm_wizard() -> int:
    table = Table(title="VoxCPM2 (BDruby/VoxCPM 语音合成 & 声音克隆) — 选择算力平台", box=box.ROUNDED, header_style="bold cyan")
    table.add_column("#", style="bold yellow", width=4, justify="right")
    table.add_column("平台", style="bold white")
    table.add_column("说明", style="dim")
    table.add_row("1", "Kaggle [green](免费 GPU · 每周 30h)[/green]", "仅 4.6 GB 权重，冷启动约 1–2 分钟 · 浏览器直连 Cloudflare 加密地址")
    table.add_row("2", "Google Colab (T4 免费 / L4 / G4 / A100)", "免费 T4 就能满速跑 · 本地加密映射 http://127.0.0.1:8808")
    console.print()
    console.print(table)
    pick = Prompt.ask("请选择平台", choices=["1", "2", "q"], default="1").strip().lower()
    if pick == "q":
        return 0

    if pick == "1":
        account = _select_kaggle_account_interactive()
        if not account:
            return 0
        existing = load_active_kaggle_voxcpm_session(account.username)
        reattach = None
        if existing and existing.tunnel_url and check_voxcpm_health(existing.tunnel_url, timeout=4.0):
            console.print(f"\n[bold green]检测到该 Kaggle 账号已有运行中的 VoxCPM2：[/bold green]{existing.tunnel_url}")
            act = Prompt.ask(
                "选择操作：[1] 直接打开现有 VoxCPM2（0 秒）  [2] 关掉旧任务重新部署  [3] 仅远程关机释放 GPU",
                choices=["1", "2", "3"],
                default="1",
            )
            if act == "3":
                with console.status("[yellow]正在远程关闭 Kaggle VoxCPM2...[/yellow]"):
                    shutdown_kaggle_voxcpm_remote(existing)
                console.print("[green]✓ 已发送关机指令。[/green]")
                return 0
            if act == "1":
                reattach = existing
            else:
                with console.status("[yellow]正在停止旧任务...[/yellow]"):
                    shutdown_kaggle_voxcpm_remote(existing)
                time.sleep(2.0)

        if reattach is not None:
            active_sess = reattach
        else:
            preset = _select_voxcpm_preset_interactive()
            ctrl_tok = secrets.token_hex(24)
            console.print()
            console.rule(f"[bold cyan]开始在 Kaggle 部署 BDruby/VoxCPM ({preset.model_id})[/bold cyan]")
            t_all = time.time()
            cfg = VoxCpmDeployConfig(
                mode="kaggle",
                preset=preset,
                control_token=ctrl_tok,
                hf_token=os.environ.get("HF_TOKEN", ""),
            )
            kernel_ref, ui_url, ctrl_url = deploy_voxcpm_on_kaggle(
                account.username,
                cfg,
                on_line=lambda line: console.print(f"  {line}", style="white", markup=False),
            )
            active_sess = KaggleActiveSession(
                username=account.username,
                kernel_ref=kernel_ref,
                tunnel_url=ui_url,
                control_token=f"{ctrl_url}|{ctrl_tok}",
                model_alias=preset.key,
                model_name=preset.name,
                ctx_size=0,
                api_key="",
                started_at=time.time(),
            )
            console.print(f"[green]✓ VoxCPM2 已就绪 (耗时 {time.time() - t_all:.1f}s)[/green]")

        _render_voxcpm_ready_panel(
            platform_label="Kaggle 免费 GPU (T4 × 2)",
            account_label=active_sess.username,
            url=active_sess.tunnel_url,
            model_name=active_sess.model_name,
        )
        if Confirm.ask("立即在默认浏览器中打开 VoxCPM2 WebUI？", default=True):
            webbrowser.open(active_sess.tunnel_url)

        console.print(
            "[bold]控制命令：[/bold] "
            "[cyan]o[/cyan] 打开浏览器  |  "
            "[cyan]u[/cyan] 查本周额度  |  "
            "[cyan]l[/cyan] 远端日志  |  "
            "[yellow]q[/yellow] 退出(保留后台)  |  "
            "[red]s[/red] 远程关机释放 Kaggle GPU"
        )
        try:
            while True:
                cmd = Prompt.ask("\n[bold cyan]voxcpm(kaggle)>[/bold cyan]", default="").strip().lower()
                if cmd == "o":
                    webbrowser.open(active_sess.tunnel_url)
                elif cmd == "u":
                    st = fetch_kaggle_live_status(active_sess.username)
                    console.print(f"  额度: {_format_kaggle_quota(st)}")
                elif cmd == "l":
                    console.print(Panel(fetch_kaggle_voxcpm_logs(active_sess), title="VoxCPM2 远端日志", border_style="dim"))
                elif cmd == "s":
                    if Confirm.ask("[bold red]确认远程停止并释放 Kaggle GPU？[/bold red]", default=True):
                        ok, msg = shutdown_kaggle_voxcpm_remote(active_sess)
                        console.print(f"[green]✓ 已发送关机信号 ({msg})[/green]" if ok else f"[yellow]{msg}[/yellow]")
                        return 0
                elif cmd == "q":
                    console.print("[yellow]已退出本地控制台（Kaggle VoxCPM2 后台继续运行，下次可 0 秒秒连）。[/yellow]")
                    return 0
                else:
                    ok = check_voxcpm_health(active_sess.tunnel_url, timeout=4.0)
                    console.print(f"状态: {'[green]在线[/green]' if ok else '[yellow]检查异常[/yellow]'} | 地址: {active_sess.tunnel_url}")
        except KeyboardInterrupt:
            if Confirm.ask("\n是否同时远程停止并释放 Kaggle GPU？", default=True):
                shutdown_kaggle_voxcpm_remote(active_sess)
                console.print("[green]✓ 已释放 Kaggle GPU。[/green]")
            return 0

    else:
        ensure_ed25519_ssh_key()
        account = _select_account_interactive()
        if not account:
            return 0
        with console.status(f"[cyan]检查账号 {account.email} 活跃状态...[/cyan]"):
            live_status = fetch_account_live_status(account.email)

        reattach_ok = False
        st_cmd = run_colab_cmd(account.email, ["status", "-s", VOXCPM_COLAB_SESSION])
        if st_cmd.returncode == 0 and f"[{VOXCPM_COLAB_SESSION}]" in st_cmd.stdout:
            console.print(f"\n[bold green]检测到已有 VoxCPM2 会话：[/bold green]{st_cmd.stdout.strip()}")
            act = Prompt.ask(
                "选择操作：[1] 直接秒连现有 VoxCPM2（0 秒）  [2] 在现有 VM 重装  [3] 销毁新建 GPU  [4] 仅停止释放 GPU",
                choices=["1", "2", "3", "4"],
                default="1",
            )
            if act == "4":
                stop_colab_session(account.email, VOXCPM_COLAB_SESSION)
                console.print("[green]✓ 已释放 Colab VoxCPM2 GPU。[/green]")
                return 0
            if act == "1":
                with console.status("[cyan]探测远端 VoxCPM2 状态...[/cyan]"):
                    reattach_ok = check_colab_voxcpm_running(account.email)
            elif act == "3":
                stop_colab_session(account.email, VOXCPM_COLAB_SESSION)

        port = _pick_local_port(VOXCPM_DEFAULT_LOCAL_PORT)
        model_label = "VoxCPM2 (openbmb/VoxCPM2)"
        gpu_label = "Colab GPU"

        if not reattach_ok:
            gpu = _select_gpu_interactive(live_status)
            gpu_label = gpu.label
            preset = _select_voxcpm_preset_interactive()
            model_label = preset.name
            console.print()
            console.rule(f"[bold cyan]开始在 Google Colab 部署 BDruby/VoxCPM ({preset.model_id})[/bold cyan]")
            t_all = time.time()
            cfg = VoxCpmDeployConfig(
                mode="colab",
                preset=preset,
                hf_token=os.environ.get("HF_TOKEN", ""),
            )
            deploy_voxcpm_on_colab(
                account.email,
                gpu.key,
                cfg,
                on_line=lambda line: console.print(f"  {line}", style="white", markup=False),
            )
            console.print(f"[green]✓ 远端 VoxCPM2 已就绪 (耗时 {time.time() - t_all:.1f}s)[/green]")

        console.print(f"[bold cyan]建立加密 SSH 本地隧道 -> http://127.0.0.1:{port} ...[/bold cyan]")
        sup = ColabVoxCpmTunnelSupervisor(
            email=account.email,
            local_port=port,
            on_event=lambda m: console.print(f"\n[yellow][隧道] {m}[/yellow]"),
        )
        if not sup.start(wait_ready_seconds=30.0):
            sup.stop()
            console.print("[bold red]✗ VoxCPM2 本地隧道建立失败。[/bold red]")
            return 1

        ui_url = f"http://127.0.0.1:{port}"
        _render_voxcpm_ready_panel(
            platform_label=f"Google Colab ({gpu_label})",
            account_label=account.email,
            url=ui_url,
            model_name=model_label,
        )
        if Confirm.ask("立即在默认浏览器中打开 VoxCPM2 WebUI？", default=True):
            webbrowser.open(ui_url)

        console.print(
            "[bold]控制命令：[/bold] "
            "[cyan]o[/cyan] 打开浏览器  |  "
            "[cyan]u[/cyan] 查额度  |  "
            "[cyan]l[/cyan] 远端日志  |  "
            "[yellow]q[/yellow] 断开隧道(保留后台)  |  "
            "[red]s[/red] 停止释放 Colab GPU"
        )
        try:
            while True:
                cmd = Prompt.ask("\n[bold cyan]voxcpm(colab)>[/bold cyan]", default="").strip().lower()
                if cmd == "o":
                    webbrowser.open(ui_url)
                elif cmd == "u":
                    st = fetch_account_live_status(account.email)
                    console.print(f"  额度: {_format_ccu(st)}")
                elif cmd == "l":
                    console.print(Panel(fetch_colab_voxcpm_logs(account.email), title="VoxCPM2 远端日志", border_style="dim"))
                elif cmd == "s":
                    if Confirm.ask("[bold red]确认停止并释放 Colab VoxCPM2 GPU？[/bold red]", default=True):
                        sup.stop()
                        stop_colab_session(account.email, VOXCPM_COLAB_SESSION)
                        console.print("[green]✓ 已释放 Colab GPU。[/green]")
                        return 0
                elif cmd == "q":
                    sup.stop()
                    console.print("[yellow]已断开隧道（Colab 后台继续运行，下次可 0 秒秒连）。[/yellow]")
                    return 0
                else:
                    console.print(f"隧道状态: {'[green]已连接[/green]' if sup.connected else '[yellow]重连中[/yellow]'} | 地址: {ui_url}")
        except KeyboardInterrupt:
            sup.stop()
            if Confirm.ask("\n是否同时停止并释放 Colab VoxCPM2 GPU？", default=True):
                stop_colab_session(account.email, VOXCPM_COLAB_SESSION)
                console.print("[green]✓ 已释放 Colab GPU。[/green]")
            return 0


def _render_hub_dashboard(
    *,
    platform_label: str,
    account_label: str,
    status: dict,
    local_llm_port: int,
    local_comfy_port: int,
    local_voxcpm_port: int,
    is_colab: bool,
    llm_speed_mode: str = "fast",
) -> None:
    gpus = status.get("gpus") or []
    gpu_str = " | ".join(
        f"GPU{g['index']}: {g['used_mb']}/{g['total_mb']} MiB" for g in gpus
    ) or "探测中"
    free_gb = status.get("disk_free_gb", 0.0)
    total_gb = status.get("disk_total_gb", 0.0)
    up_min = int(status.get("uptime_sec", 0)) // 60
    active_app = status.get("active_app", "idle")
    active_label = status.get("active_label", "")
    active_kind = status.get("active_kind", "")
    state = status.get("state", "idle")

    if active_app == "idle" or state == "idle":
        app_line = "[dim]空闲待命（显存已释放，随时按 1/2/3/4 秒切应用，0 秒排队）[/dim]"
        addr_line = ""
    elif active_app == "llm":
        mode_tag = {"fast": "极速直出", "balanced": "适度思考", "deep": "深度思考"}.get(llm_speed_mode, llm_speed_mode)
        app_line = f"[bold green]● LLM API 运行中[/bold green] — {active_label}  [cyan](模式: {mode_tag})[/cyan]"
        addr_line = (
            f"\n[bold cyan]Codex 本地固定入口:[/bold cyan]  [bold white]http://127.0.0.1:{local_llm_port}/v1[/bold white]"
            f"  [dim](codex --profile colab-qwen)[/dim]"
        )
    elif active_app == "comfyui":
        url = f"http://127.0.0.1:{local_comfy_port}" if is_colab else (status.get("app_url") or "")
        tag = "无审查视频+配音" if active_kind == "video" else "原生 4K 生图"
        app_line = f"[bold magenta]● ComfyUI ({tag}) 运行中[/bold magenta] — {active_label}"
        addr_line = f"\n[bold cyan]浏览器打开地址:[/bold cyan]  [bold white][link={url}]{url}[/link][/bold white]" if url else ""
    elif active_app == "voxcpm":
        url = f"http://127.0.0.1:{local_voxcpm_port}" if is_colab else (status.get("app_url") or "")
        app_line = f"[bold cyan]● VoxCPM2 语音克隆运行中[/bold cyan] — {active_label}"
        addr_line = f"\n[bold cyan]浏览器打开地址:[/bold cyan]  [bold white][link={url}]{url}[/link][/bold white]" if url else ""
    else:
        app_line = f"[yellow]{active_app} ({state})[/yellow]"
        addr_line = ""

    cached = status.get("cached_weights") or []
    if cached:
        cache_summary = ", ".join(f"{w['name']}({w['size_gb']:.1f}G)" for w in cached[-4:])
        if len(cached) > 4:
            cache_summary += f" 等共 {len(cached)} 个文件"
    else:
        cache_summary = "暂无（首次切换后自动保留缓存，切回时免重下）"

    is_offline = (state == "offline")
    header_status = (
        "[bold red]● 云端 GPU 底座已离线（请按 q 退出后重开底座）[/bold red]"
        if is_offline
        else "[bold green]● 常驻 GPU 算力底座在线[/bold green]"
    )
    info = (
        f"{header_status}   "
        f"[dim]平台:[/dim] [magenta]{platform_label}[/magenta]   "
        f"[dim]账号:[/dim] [white]{account_label}[/white]   "
        f"[dim]已存活:[/dim] [cyan]{up_min} 分钟[/cyan]\n"
        f"[dim]显存:[/dim] [white]{gpu_str}[/white]   "
        f"[dim]剩余磁盘:[/dim] [cyan]{free_gb:.1f} / {total_gb:.1f} GB[/cyan]\n"
        f"[dim]已缓存权重:[/dim] [dim]{cache_summary}[/dim]\n\n"
        f"[bold]当前应用:[/bold] {app_line}{addr_line}"
    )
    console.print()
    console.print(Panel(info, title="[bold cyan]GPU Hub 一机多用热切换控制台 (0 秒重排队)[/bold cyan]", border_style=("red" if is_offline else "cyan"), padding=(1, 2)))


def _run_hub_console_loop(
    *,
    platform_label: str,
    account_label: str,
    is_colab: bool,
    client: HubClient,
    gpu_profile: GpuProfile,
    kaggle_sess: Optional[KaggleHubSession] = None,
    modal_sess: Optional[ModalHubSession] = None,
    colab_tunnel: Optional[ColabHubMultiTunnel] = None,
    colab_email: str = "",
    local_llm_port: int = DEFAULT_LOCAL_PORT,
    local_comfy_port: int = COMFY_DEFAULT_LOCAL_PORT,
    local_voxcpm_port: int = VOXCPM_DEFAULT_LOCAL_PORT,
) -> int:
    is_modal = modal_sess is not None
    kaggle_llm_proxy: Optional[KaggleProxyController] = None
    api_key = os.environ.get("COLAB_QWEN_API_KEY") or DEFAULT_API_KEY
    hf_token = os.environ.get("HF_TOKEN", "")
    llm_speed_mode = "fast"

    def _stop_local_llm_proxy() -> None:
        nonlocal kaggle_llm_proxy
        if kaggle_llm_proxy is not None:
            try:
                kaggle_llm_proxy.stop()
            except Exception:
                pass
            kaggle_llm_proxy = None
        if colab_tunnel is not None:
            colab_tunnel.disable_codex_proxy()

    def _ensure_local_llm_proxy(st: dict) -> bool:
        nonlocal kaggle_llm_proxy, llm_speed_mode
        if is_colab and colab_tunnel is not None:
            colab_tunnel.enable_codex_proxy()
            if colab_tunnel.codex_proxy:
                colab_tunnel.codex_proxy.set_speed_mode(llm_speed_mode)
            return True
        app_url = st.get("app_url") or ""
        if not app_url:
            return False
        if kaggle_llm_proxy is not None and kaggle_llm_proxy.tunnel_url == app_url:
            return True
        _stop_local_llm_proxy()
        if is_modal:
            console.print(f"  [dim]连接 Modal 加密隧道并启动本地 Codex 代理 -> http://127.0.0.1:{local_llm_port}/v1 ...[/dim]")
        else:
            console.print(f"  [dim]等待 Cloudflare TLS 生效并启动本地 Codex 代理 -> http://127.0.0.1:{local_llm_port}/v1 ...[/dim]")
            time.sleep(5.0)
        ctrl = KaggleProxyController(local_port=local_llm_port, tunnel_url=app_url, speed_mode=llm_speed_mode)
        deadline = time.time() + (45.0 if is_modal else 75.0)
        while time.time() < deadline:
            if ctrl.start():
                ctrl.set_speed_mode(llm_speed_mode)
                kaggle_llm_proxy = ctrl
                return True
            ctrl.stop()
            time.sleep(1.5 if is_modal else 3.0)
        return False

    def _wait_web_ready(url: str, is_comfy: bool) -> bool:
        if is_colab:
            return True
        if is_modal:
            console.print(f"  [dim]校验 Modal 加密隧道 {url} ...[/dim]")
        else:
            console.print(f"  [dim]等待 Cloudflare 地址生效 {url}（约 5–15s）...[/dim]")
            time.sleep(5.0)
        checker = check_comfy_health if is_comfy else check_voxcpm_health
        deadline = time.time() + (40.0 if is_modal else 75.0)
        while time.time() < deadline:
            if checker(url, timeout=5.0):
                return True
            time.sleep(1.5 if is_modal else 3.0)
        return False

    try:
        st = client.get_status()
    except Exception:
        st = {"active_app": "idle", "state": "idle"}

    # Auto-attach local Codex proxy if reattaching to a Hub already running LLM
    if st.get("active_app") == "llm" and st.get("state") == "ready":
        _ensure_local_llm_proxy(st)

    try:
        while True:
            try:
                st = client.get_status()
            except Exception as exc:
                console.print(f"[red]无法读取 Hub 状态: {exc}[/red]")
                st = {"active_app": "idle", "state": "offline"}

            _render_hub_dashboard(
                platform_label=platform_label,
                account_label=account_label,
                status=st,
                local_llm_port=local_llm_port,
                local_comfy_port=local_comfy_port,
                local_voxcpm_port=local_voxcpm_port,
                is_colab=is_colab,
                llm_speed_mode=llm_speed_mode,
            )
            console.print(
                "[bold]热切换应用（0 秒重排队）：[/bold]\n"
                "  [bold yellow]1[/bold yellow] 切到 LLM API (Muse-Glimmer 1.5 / Qwen4 · 自动接 Codex)    "
                "[bold yellow]2[/bold yellow] 切到 ComfyUI · 4K 生图 (MiniMax-H3)\n"
                "  [bold yellow]3[/bold yellow] 切到 ComfyUI · 无审查视频+配音 (Sulphur 3)                 "
                "[bold yellow]4[/bold yellow] 切到 VoxCPM2 · 语音克隆 (BDruby/VoxCPM)\n"
                "[bold]控制台命令：[/bold] "
                "[cyan]o[/cyan] 打开浏览器 | [cyan]m[/cyan] 切LLM速度 | [cyan]p[/cyan] LLM槽位 | [cyan]t[/cyan] 测LLM | [cyan]c[/cyan] 写Codex | "
                "[cyan]l[/cyan] 日志 | [cyan]r[/cyan] 刷新 | [yellow]x[/yellow] 停当前应用(留底座) | [yellow]q[/yellow] 退出(保留后台) | [red]s[/red] 彻底关机释放GPU"
            )

            cmd = Prompt.ask("\n[bold cyan]gpu-hub>[/bold cyan]", default="r").strip().lower()

            if cmd == "1":
                preset, ctx_size = _select_model_interactive(gpu_profile)
                if preset.is_muse_glimmer and llm_speed_mode == "fast":
                    llm_speed_mode = "balanced"
                    console.print(
                        "  [dim]提示：已自动将 Codex 代理模式切至 balanced（避开 Qwen 专用惩罚参数，保留 Muse-Glimmer 原生 temp=1.0 / top_k=64）。[/dim]"
                    )
                _stop_local_llm_proxy()
                console.print(f"\n[bold cyan]正在底座内热切换到 LLM：{preset.name}（无需重新排队）...[/bold cyan]")
                assets = resolve_latest_llama_cuda_assets()
                llm_cfg = {
                    "model_url": preset.download_url,
                    "model_filename": preset.local_filename,
                    "model_name": preset.name,
                    "model_alias": DEFAULT_MODEL_ALIAS,
                    "api_key": api_key,
                    "ctx_size": ctx_size,
                    "kv_cache_type": gpu_profile.kv_cache_type,
                    "llama_tag": assets.tag,
                    "llama_bin_url": assets.bin_url,
                    "llama_cudart_url": assets.cudart_url,
                    "hf_token": hf_token,
                    "has_mtp": preset.has_mtp,
                    "is_qwen4": preset.is_qwen4,
                    "extra_downloads": [list(pair) for pair in preset.extra_downloads],
                    "size_gb": preset.total_download_gb,
                    "is_muse_glimmer": preset.is_muse_glimmer,
                    "draft_url": preset.draft_download_url,
                    "draft_filename": preset.draft_local_filename,
                    "draft_n_max": preset.draft_n_max,
                    "lora_url": preset.lora_download_url,
                    "lora_filename": preset.lora_local_filename,
                }
                try:
                    resp = client.start_app("llm", llm_cfg)
                    st = client.wait_app_ready(
                        int(resp["op_id"]),
                        on_line=lambda ln: console.print(f"  {ln}", style="white", markup=False),
                    )
                    if _ensure_local_llm_proxy(st):
                        console.print(
                            f"[bold green]✓ LLM 已热切换就绪！[/bold green] "
                            f"Codex 直接跑 [cyan]codex --profile colab-qwen[/cyan]（本地入口 http://127.0.0.1:{local_llm_port}/v1）"
                        )
                    else:
                        console.print("[yellow]远端 LLM 已就绪，但本地代理连接超时，可按 r 刷新后重试。[/yellow]")
                except Exception as exc:
                    console.print(Panel(f"[bold red]{exc}[/bold red]", title="热切换 LLM 失败", border_style="red"))

            elif cmd in ("2", "3"):
                default_kind = "video" if cmd == "3" else "image"
                preset = _select_image_preset_interactive(default_kind=default_kind)
                _stop_local_llm_proxy()
                console.print(f"\n[bold cyan]正在底座内热切换到 ComfyUI：{preset.name}（无需重新排队）...[/bold cyan]")
                try:
                    resp = client.start_app("comfyui", build_comfyui_start_config(preset, hf_token=hf_token))
                    st = client.wait_app_ready(
                        int(resp["op_id"]),
                        on_line=lambda ln: console.print(f"  {ln}", style="white", markup=False),
                    )
                    ui_url = f"http://127.0.0.1:{local_comfy_port}" if is_colab else (st.get("app_url") or "")
                    _wait_web_ready(ui_url, is_comfy=True)
                    _render_comfyui_ready_panel(
                        platform_label=platform_label,
                        account_label=account_label,
                        url=ui_url,
                        model_name=preset.name,
                        kind=preset.kind,
                    )
                    if ui_url and Confirm.ask("立即在默认浏览器中打开 ComfyUI？", default=True):
                        webbrowser.open(ui_url)
                except Exception as exc:
                    console.print(Panel(f"[bold red]{exc}[/bold red]", title="热切换 ComfyUI 失败", border_style="red"))

            elif cmd == "4":
                preset = _select_voxcpm_preset_interactive()
                _stop_local_llm_proxy()
                console.print(f"\n[bold cyan]正在底座内热切换到 VoxCPM2：{preset.name}（无需重新排队）...[/bold cyan]")
                vox_cfg = {
                    "model_id": preset.model_id,
                    "preset_name": preset.name,
                    "repo_url": VOXCPM_REPO_URL,
                    "size_gb": preset.size_gb,
                    "hf_token": hf_token,
                }
                try:
                    resp = client.start_app("voxcpm", vox_cfg)
                    st = client.wait_app_ready(
                        int(resp["op_id"]),
                        on_line=lambda ln: console.print(f"  {ln}", style="white", markup=False),
                    )
                    ui_url = f"http://127.0.0.1:{local_voxcpm_port}" if is_colab else (st.get("app_url") or "")
                    _wait_web_ready(ui_url, is_comfy=False)
                    _render_voxcpm_ready_panel(
                        platform_label=platform_label,
                        account_label=account_label,
                        url=ui_url,
                        model_name=preset.name,
                    )
                    if ui_url and Confirm.ask("立即在默认浏览器中打开 VoxCPM2 WebUI？", default=True):
                        webbrowser.open(ui_url)
                except Exception as exc:
                    console.print(Panel(f"[bold red]{exc}[/bold red]", title="热切换 VoxCPM2 失败", border_style="red"))

            elif cmd == "o":
                app = st.get("active_app")
                if app == "comfyui":
                    url = f"http://127.0.0.1:{local_comfy_port}" if is_colab else (st.get("app_url") or "")
                    if url:
                        webbrowser.open(url)
                elif app == "voxcpm":
                    url = f"http://127.0.0.1:{local_voxcpm_port}" if is_colab else (st.get("app_url") or "")
                    if url:
                        webbrowser.open(url)
                else:
                    console.print("[yellow]当前没有运行网页类应用（ComfyUI / VoxCPM2）。[/yellow]")

            elif cmd == "m":
                order = ("fast", "balanced", "deep")
                llm_speed_mode = order[(order.index(llm_speed_mode) + 1) % len(order)]
                if kaggle_llm_proxy is not None:
                    kaggle_llm_proxy.set_speed_mode(llm_speed_mode)
                if colab_tunnel is not None and colab_tunnel.codex_proxy is not None:
                    colab_tunnel.codex_proxy.set_speed_mode(llm_speed_mode)
                console.print(f"[bold green]✓ 已切换 LLM Codex 模式 -> {llm_speed_mode}[/bold green]")

            elif cmd == "p":
                if st.get("active_app") == "llm":
                    _print_live_slot_progress(local_llm_port, api_key)
                else:
                    console.print("[dim]当前未运行 LLM 服务。[/dim]")

            elif cmd == "t":
                if st.get("active_app") == "llm":
                    with console.status("[cyan]正在测试 LLM API...[/cyan]"):
                        results = probe_openai_endpoints(local_llm_port, DEFAULT_MODEL_ALIAS, api_key)
                    for name, ok, detail in results:
                        icon = "[green]✓[/green]" if ok else "[red]✗[/red]"
                        console.print(f"  {icon} [bold]{name:18s}[/bold] {detail}")
                else:
                    console.print("[dim]当前未运行 LLM 服务，请先按 1 启动。[/dim]")

            elif cmd == "c":
                ctx = int(st.get("ctx_size") or gpu_profile.default_ctx)
                path, backup = install_codex_profile(local_llm_port, DEFAULT_MODEL_ALIAS, api_key, ctx)
                console.print(f"[green]✓ 已写入 Codex profile [colab-qwen] 到 {path}[/green]")
                if backup:
                    console.print(f"  [dim]已备份原配置: {backup}[/dim]")

            elif cmd == "l":
                src = Prompt.ask("查看日志源 [hub=调度日志 / app=当前应用日志]", choices=["hub", "app"], default="app")
                try:
                    logs = client.get_logs(source=src, lines=50)
                    console.print(Panel(logs or "(暂无日志)", title=f"GPU Hub 远端日志 ({src})", border_style="dim"))
                except Exception as exc:
                    console.print(f"[red]拉取日志失败: {exc}[/red]")

            elif cmd == "x":
                _stop_local_llm_proxy()
                with console.status("[yellow]正在停止当前应用并清空显存（保留 GPU 底座）...[/yellow]"):
                    client.stop_app()
                    time.sleep(1.5)
                console.print("[green]✓ 当前应用已停止，显存已归零，GPU 底座仍在线可随时 0 秒热切。[/green]")

            elif cmd == "q":
                _stop_local_llm_proxy()
                if colab_tunnel is not None:
                    colab_tunnel.stop()
                if is_modal:
                    console.print(
                        "[yellow]已退出本地控制台（Modal 沙盒后台保活，按秒计费；空闲 1h 自动停机；下次运行 ./qwencolab modal 可 0 秒秒连，不用了记得按 s 立刻停机省额度）。[/yellow]"
                    )
                else:
                    console.print("[yellow]已退出本地控制台（云端 GPU Hub 底座仍在后台保活，下次进入 ./qwencolab hub 可 0 秒秒连）。[/yellow]")
                return 0

            elif cmd == "s":
                if Confirm.ask("[bold red]确认彻底关闭整个云端 GPU 底座并停止计费/额度消耗？[/bold red]", default=True):
                    _stop_local_llm_proxy()
                    with console.status("[yellow]正在关闭 GPU 底座并释放显卡...[/yellow]"):
                        client.shutdown_hub()
                        if is_modal and modal_sess is not None:
                            terminate_modal_hub(modal_sess)
                        elif is_colab:
                            if colab_tunnel is not None:
                                colab_tunnel.stop()
                            stop_colab_session(colab_email, HUB_COLAB_SESSION)
                        elif kaggle_sess is not None:
                            clear_active_kaggle_hub_session(kaggle_sess.username)
                    console.print("[green]✓ GPU 底座已安全关闭并释放显卡（计费已停止）。[/green]")
                    return 0

            elif cmd == "r" or cmd == "":
                continue
            else:
                console.print("[dim]请输入 1/2/3/4 切换应用，或 o/m/p/t/c/l/r/x/q/s。[/dim]")

    except KeyboardInterrupt:
        console.print("\n[yellow]收到中断信号 (Ctrl+C)[/yellow]")
        _stop_local_llm_proxy()
        if Confirm.ask("是否彻底关闭云端 GPU 底座并释放显卡（选 n 则后台保活、下次 0 秒秒连）？", default=is_modal):
            client.shutdown_hub()
            if is_modal and modal_sess is not None:
                terminate_modal_hub(modal_sess)
            elif is_colab:
                if colab_tunnel is not None:
                    colab_tunnel.stop()
                stop_colab_session(colab_email, HUB_COLAB_SESSION)
            elif kaggle_sess is not None:
                clear_active_kaggle_hub_session(kaggle_sess.username)
            console.print("[green]✓ GPU 底座已关闭并释放显卡。[/green]")
        else:
            if colab_tunnel is not None:
                colab_tunnel.stop()
            console.print("[yellow]已保留云端 GPU 底座后台运行，下次进入可直接 0 秒秒连。[/yellow]")
        return 0


def _trigger_hub_ready_alert(account_label: str, platform_short: str = "Kaggle 双卡 T4") -> None:
    notify_gpu_ready(
        title="QwenColab 抢卡成功！",
        message=f"账号 {account_label} 已拿到 {platform_short}，GPU Hub 底座已就绪！",
        speech_text=f"抢卡成功！账号 {account_label} 已拿到{platform_short}算力，GPU 底座已就绪，请回来操作。重复一遍，算力已就绪。",
        repeat_chime=2,
        blocking=False,
    )


def run_kaggle_queue_wizard() -> int:
    """Smart persistent Kaggle Dual-T4 Queue Mode:
    - Reattach existing online Hub in 0s
    - Multi-account parallel racing (higher probability) with auto-cleanup of losing accounts
    - FIFO queue-position resume (Ctrl+C safe) + 4h unattended watch + backoff auto-retry
    - Crisp chime + Chinese voice announcement + macOS notification on GPU acquisition
    """
    while True:
        records = list_kaggle_accounts()
        if not records:
            console.print("\n[yellow]当前还没有保存任何 Kaggle 账号，先登录至少 1 个账号吧：[/yellow]")
            rec = _add_kaggle_account_interactive()
            if not rec:
                return 0
            records = list_kaggle_accounts()

        with console.status("[cyan]正在并行查询各 Kaggle 账号本周 GPU 额度、在线底座与排队记录...[/cyan]"):
            statuses = fetch_all_kaggle_live_status(records)
            online_hubs: dict[str, tuple[KaggleHubSession, HubClient]] = {}
            for rec in records:
                hs = load_active_kaggle_hub_session(rec.username)
                if hs and hs.ctrl_url:
                    hc = HubClient(hs.ctrl_url, hs.control_token)
                    if hc.check_health(timeout=3.5):
                        online_hubs[rec.username] = (hs, hc)

        table = Table(
            title="Kaggle 智能抢卡排队中心 (免费双卡 T4 × 2 = 32 GB)",
            box=box.ROUNDED,
            header_style="bold cyan",
        )
        table.add_column("#", style="bold yellow", width=4, justify="right")
        table.add_column("Kaggle 账号", style="bold white")
        table.add_column("备注", style="dim")
        table.add_column("本周剩余 GPU 额度")
        table.add_column("底座 / 排队状态")

        eligible_records: list[KaggleAccountRecord] = []
        now_ts = time.time()
        for idx, rec in enumerate(records, 1):
            st = statuses.get(rec.username)
            is_healthy = bool(st and st.ok)
            has_quota = (
                is_healthy
                and (st.gpu_remaining_hours is None or st.gpu_remaining_hours > 0.1)  # type: ignore[union-attr]
            )
            if has_quota:
                eligible_records.append(rec)

            if rec.username in online_hubs:
                state_cell = "[bold green]● Hub 在线（0 秒秒连）[/bold green]"
            else:
                pend = load_pending_kaggle_queue(rec.username)
                if pend and (now_ts - float(pend.get("pushed_at", 0.0)) < 12 * 3600):
                    el = int(max(0.0, now_ts - float(pend.get("pushed_at", now_ts))))
                    state_cell = f"[bold yellow]⏳ 排队记录 ({el // 60}m{el % 60:02d}s · 可保顺位续排)[/bold yellow]"
                elif has_quota:
                    state_cell = "[green]✓ 空闲可排队[/green]"
                elif not is_healthy:
                    state_cell = "[red]凭证需重新登录[/red]"
                else:
                    state_cell = "[red]本周额度不足[/red]"

            table.add_row(str(idx), rec.username, rec.alias or "-", _format_kaggle_quota(st), state_cell)

        console.print()
        console.print(table)

        # If any account already has a healthy live GPU Hub, offer 0s instant attach first!
        if online_hubs:
            first_user, (hs, hc) = next(iter(online_hubs.items()))
            console.print(
                f"\n[bold green]✓ 检测到账号 {first_user} 已有在线 GPU Hub 底座（0 秒秒连）：[/bold green]{hs.kernel_ref}"
            )
            act = Prompt.ask(
                "选择操作：[1] 直接 0 秒进入热切换控制台（推荐）  [2] 继续进入抢卡/排队菜单  [3] 关机释放该底座",
                choices=["1", "2", "3"],
                default="1",
            )
            if act == "1":
                touch_kaggle_account_used(first_user)
                return _run_hub_console_loop(
                    platform_label="Kaggle 免费双卡 T4 × 2 (32 GB)",
                    account_label=first_user,
                    is_colab=False,
                    client=hc,
                    gpu_profile=KAGGLE_GPU_PROFILES[0],
                    kaggle_sess=hs,
                    local_llm_port=DEFAULT_LOCAL_PORT,
                    local_comfy_port=COMFY_DEFAULT_LOCAL_PORT,
                    local_voxcpm_port=VOXCPM_DEFAULT_LOCAL_PORT,
                )
            if act == "3":
                with console.status(f"[yellow]正在远程关闭 {first_user} 的 GPU Hub 底座...[/yellow]"):
                    hc.shutdown_hub()
                    clear_active_kaggle_hub_session(first_user)
                console.print(f"[green]✓ 已发送关机信号释放 {first_user} 的 Kaggle GPU。[/green]")
                time.sleep(1.5)
                continue

        if not eligible_records:
            console.print(
                "[yellow]当前没有可用额度的健康 Kaggle 账号。请按 [bold]a[/bold] 添加/重登账号，或按 [bold]q[/bold] 返回。[/yellow]"
            )
            act = Prompt.ask("请选择", choices=["a", "r", "q"], default="a").strip().lower()
            if act == "a":
                _add_kaggle_account_interactive()
                continue
            if act == "r":
                continue
            return 0

        multi_available = len(eligible_records) >= 2
        has_pending_any = any(
            load_pending_kaggle_queue(r.username) is not None for r in eligible_records
        )
        elig_names = ", ".join(r.username for r in eligible_records)
        mode_tbl = Table(title="选择排队抢卡策略", box=box.ROUNDED, header_style="bold cyan")
        mode_tbl.add_column("#", style="bold yellow", width=4, justify="right")
        mode_tbl.add_column("排队模式", style="bold white")
        mode_tbl.add_column("机制与优势", style="dim")

        if multi_available:
            mode_tbl.add_row(
                "★ 1",
                f"[bold green]多账号并行协同抢卡 ({len(eligible_records)} 个账号同时排)[/bold green]",
                f"同时调度 ({elig_names}) 抢双T4，谁先拿到立刻锁定并语音喊你；其余账号自动撤单+3分钟未认领自毁，绝不浪费额度",
            )
            mode_tbl.add_row(
                "2",
                "单账号持久挂机排队（保顺位不断线）",
                "任选 1 个账号挂机守候（最长 4h），支持断线续排原顺位、异常退避重排与到卡语音提醒",
            )
            choices_hint = "[bold]1[/bold] 多号并行(推荐)  |  [bold]2[/bold] 单号排队  |  [bold]a[/bold] 加号提升命中率  |  [bold]t[/bold] 试听语音提醒  |  [bold]r[/bold] 刷新  |  [bold]q[/bold] 返回"
            valid_choices = ["1", "2", "a", "t", "r", "q"]
        else:
            mode_tbl.add_row(
                "★ 1",
                f"[bold green]单账号持久挂机排队 ({eligible_records[0].username})[/bold green]",
                "最长 4h 无人值守守候 · 保顺位续排 · 异常自动退避重排 · 抢到后提示音+中文语音+桌面通知喊你",
            )
            choices_hint = "[bold]1[/bold] 开始排队  |  [bold]a[/bold] 再加 1 个账号解锁并行抢卡  |  [bold]t[/bold] 试听语音提醒  |  [bold]r[/bold] 刷新  |  [bold]q[/bold] 返回"
            valid_choices = ["1", "a", "t", "r", "q"]

        if has_pending_any:
            choices_hint = "[bold]f[/bold] 强制重排(重置卡死队列)  |  " + choices_hint
            valid_choices.append("f")

        console.print(mode_tbl)
        console.print(f"[dim]{choices_hint}[/dim]")
        pick = Prompt.ask("请选择", choices=valid_choices, default="1").strip().lower()

        if pick == "q":
            return 0
        if pick == "r":
            continue
        if pick == "a":
            _add_kaggle_account_interactive()
            continue
        if pick == "t":
            console.print("[cyan]正在播放提示音 + 中文语音播报 + macOS 系统通知（请确认电脑未静音）...[/cyan]")
            notify_gpu_ready(
                title="QwenColab 提醒测试",
                message="提示音与中文语音播报正常！抢到双卡 T4 后会自动这样提醒您。",
                speech_text="提示音测试成功！抢到 Kaggle 双卡 T4 算力后，我会像这样语音叫您回来操作。",
                repeat_chime=2,
                blocking=True,
            )
            console.print("[green]✓ 测试播报完成。[/green]")
            continue

        force_new_queue = False
        target_usernames: list[str]
        if pick == "f":
            force_new_queue = True
            if multi_available:
                console.print("  [0] 全部账号一起强制重排")
                for idx, r in enumerate(eligible_records, 1):
                    alias_txt = f" ({r.alias})" if r.alias else ""
                    console.print(f"  [{idx}] 仅重排 {r.username}{alias_txt}")
                sub_choices = ["0"] + [str(i) for i in range(1, len(eligible_records) + 1)]
                sub_pick = Prompt.ask("选择要强制重提新队列的账号", choices=sub_choices, default="0").strip()
                target_usernames = (
                    [r.username for r in eligible_records]
                    if sub_pick == "0"
                    else [eligible_records[int(sub_pick) - 1].username]
                )
            else:
                target_usernames = [eligible_records[0].username]
            for u_clr in target_usernames:
                clear_pending_kaggle_queue(u_clr)
        elif multi_available and pick == "1":
            target_usernames = [r.username for r in eligible_records]
        elif multi_available and pick == "2":
            sub_default = "1"
            num_choices = [str(i) for i in range(1, len(eligible_records) + 1)]
            for idx, r in enumerate(eligible_records, 1):
                alias_txt = f" ({r.alias})" if r.alias else ""
                console.print(f"  [{idx}] {r.username}{alias_txt}")
            sub_pick = Prompt.ask("选择要排队的账号编号", choices=num_choices, default=sub_default).strip()
            target_usernames = [eligible_records[int(sub_pick) - 1].username]
        else:
            target_usernames = [eligible_records[0].username]

        names_str = " + ".join(target_usernames)
        console.print()
        console.print(
            Panel(
                f"[bold cyan]参与排队账号：[/bold cyan][bold white]{names_str}[/bold white]\n"
                "[bold cyan]排队保障机制：[/bold cyan]最长挂机 [bold]4 小时[/bold] · 自动接续已有队列顺位（不重排掉队尾） · 异常退避自动重排\n"
                "[bold cyan]防扣额度保护：[/bold cyan]"
                + (
                    "任一账号胜出后立即锁卡，其余账号启用[bold]后台自动关机 + 远端 3 分钟未认领自毁[/bold]\n"
                    if len(target_usernames) > 1
                    else "本机离席未认领 [bold]1 小时[/bold]后远端自动关机（既保留充足回连窗口，又不空烧每周 30h 额度）\n"
                )
                + "[bold cyan]抢到算力提醒：[/bold cyan]系统清脆提示音 (×2) + [bold green]中文语音播报[/bold green] + macOS 通知中心弹窗\n"
                "[dim]小贴士：北京时间上午/白天 Kaggle 双卡 T4 队列通常较快；你现在可以切去做别的事，抢到卡会自动喊你！[/dim]",
                title="Kaggle 智能抢卡排队守护已启动",
                border_style="cyan",
            )
        )

        try:
            sess = queue_kaggle_hub_multi(
                target_usernames,
                hf_token=os.environ.get("HF_TOKEN", ""),
                max_wait_sec=14400.0,
                auto_retry_on_error=True,
                force_new=force_new_queue,
                on_line=lambda ln: console.print(f"  {ln}", style="white", markup=False),
            )
        except KeyboardInterrupt:
            idle_label = "3 分钟" if len(target_usernames) > 1 else "1 小时"
            console.print(
                Panel(
                    "[yellow]已暂停本机排队守候。[/yellow]\n\n"
                    "• 刚才提交的队列顺位已保存在本地，稍后重新运行 [bold]./qwencolab queue[/bold] 会自动接续原顺位（不掉队尾）。\n"
                    f"• 若您今天不再使用，请放心：远端底座若开机后 {idle_label} 无人认领，会自动优雅关机，不会空烧每周 30h 额度。",
                    title="已退出本机排队监控",
                    border_style="yellow",
                )
            )
            return 0

        touch_kaggle_account_used(sess.username)
        _trigger_hub_ready_alert(sess.username, "Kaggle 双卡 T4")
        console.print(
            Panel(
                f"[bold green]🎉 抢卡成功！账号 {sess.username} 已锁定 Kaggle 免费双卡 T4 × 2 (32 GB) 常驻底座！[/bold green]\n"
                "[dim]已发出提示音 + 中文语音播报 + 系统通知。接下来 12 小时内可 0 秒热切 Qwen4 / 4K 生图 / Sulphur 3 视频 / VoxCPM2，无需再排队！[/dim]",
                border_style="green",
            )
        )
        client = HubClient(sess.ctrl_url, sess.control_token)
        return _run_hub_console_loop(
            platform_label="Kaggle 免费双卡 T4 × 2 (32 GB)",
            account_label=sess.username,
            is_colab=False,
            client=client,
            gpu_profile=KAGGLE_GPU_PROFILES[0],
            kaggle_sess=sess,
            local_llm_port=DEFAULT_LOCAL_PORT,
            local_comfy_port=COMFY_DEFAULT_LOCAL_PORT,
            local_voxcpm_port=VOXCPM_DEFAULT_LOCAL_PORT,
        )


def _add_modal_account_interactive() -> bool:
    if not is_modal_installed():
        console.print("[bold red]✗ 本机尚未安装 modal SDK，请先运行: pip install modal[/bold red]")
        return False
    console.print(
        Panel(
            "[bold]配置 Modal.com 账号（第一优先级主力算力）[/bold]\n\n"
            "  [cyan][1][/cyan] 浏览器一键授权 [bold green](modal setup · 最简单 · 推荐)[/bold green]\n"
            "  [cyan][2][/cyan] 粘贴 API Token (`Token ID` + `Token Secret`)\n"
            "      [dim]获取地址: https://modal.com/settings/tokens -> Create new token[/dim]\n\n"
            "[dim]提示：Starter 免费计划每月赠送 $30 算力额度（按秒计费），首次用 GPU 需在 modal.com/settings/billing 绑定支付方式解锁完整额度。[/dim]",
            border_style="green",
            title="Modal 登录授权",
        )
    )
    mode = Prompt.ask("选择登录方式", choices=["1", "2", "q"], default="1").strip().lower()
    if mode == "q":
        return False
    profile = Prompt.ask("Profile 名称（可选，多工作区切换用，直接回车用默认）", default="").strip()
    if mode == "1":
        console.print("[cyan]正在启动 Modal 官方浏览器授权流程...[/cyan]")
        ok, info = setup_modal_oauth(profile=profile)
        if ok:
            console.print(f"[bold green]✓ Modal 授权成功！当前 Profile:[/bold green] {info}")
            return True
        console.print(f"[bold red]✗ Modal 授权未完成:[/bold red] {info}")
        return False
    tid = Prompt.ask("[bold yellow]请粘贴 MODAL_TOKEN_ID[/bold yellow]").strip()
    tsec = Prompt.ask("[bold yellow]请粘贴 MODAL_TOKEN_SECRET[/bold yellow]", password=True).strip()
    if not tid or not tsec:
        console.print("[yellow]Token 不能为空。[/yellow]")
        return False
    with console.status("[cyan]正在验证并保存 Modal Token...[/cyan]"):
        ok, info = setup_modal_token(tid, tsec, profile=profile)
    if ok:
        console.print(f"[bold green]✓ Modal Token 验证并保存成功！当前 Profile:[/bold green] {info}")
        return True
    console.print(f"[bold red]✗ Modal Token 验证失败:[/bold red] {info}")
    return False


def _select_modal_gpu_interactive() -> GpuProfile:
    table = Table(
        title="选择 Modal GPU 算力（零排队秒开 · 按秒计费 · 享每月 $30 免费额度）",
        box=box.ROUNDED,
        header_style="bold green",
    )
    table.add_column("#", style="bold yellow", width=4, justify="right")
    table.add_column("GPU 规格", style="bold white")
    table.add_column("参考单价", justify="right", style="cyan", no_wrap=True)
    table.add_column("$30 额度可用", justify="right", style="green", no_wrap=True)
    table.add_column("默认上下文", justify="right", no_wrap=True)
    table.add_column("推荐定位", style="dim")

    for idx, gp in enumerate(MODAL_GPU_PROFILES, 1):
        price = MODAL_GPU_PRICES_USD_HR.get(gp.key, 0.0)
        price_str = f"~${price:.2f}/h" if price > 0 else "-"
        hrs_str = f"~{MODAL_MONTHLY_FREE_USD / price:.0f}h" if price > 0 else "-"
        prefix = "[bold yellow]★ 1[/bold yellow]" if idx == 1 else str(idx)
        table.add_row(prefix, gp.label, price_str, hrs_str, f"{gp.default_ctx // 1024}K", gp.tier_note)

    console.print()
    console.print(table)
    console.print(
        f"[dim]提示：模型权重自动缓存在持久化 Volume ({MODAL_VOLUME_NAME})，下次重启免重下！按 s 停机立刻停止按秒计费。[/dim]"
    )
    while True:
        raw = Prompt.ask("选择 Modal GPU 编号（直接回车 = ★ 1 A10 日常主力）", default="1").strip()
        if raw.isdigit() and 1 <= int(raw) <= len(MODAL_GPU_PROFILES):
            return MODAL_GPU_PROFILES[int(raw) - 1]
        console.print("[red]请输入有效编号。[/red]")


def run_modal_hub_wizard() -> int:
    """#1 priority platform: zero-queue Modal GPU Hub with persistent Volume & native TLS tunnels."""
    if not is_modal_installed():
        console.print("[bold red]✗ 本机未安装 modal SDK，请先运行: pip install modal[/bold red]")
        return 1

    if not is_modal_authenticated():
        console.print("\n[yellow]尚未检测到 Modal 登录凭证，先花 10 秒完成一次授权即可永久免排队使用：[/yellow]")
        if not _add_modal_account_interactive():
            return 0

    profiles = list_modal_profiles()
    active_profile = get_active_modal_profile() or "default"
    if len(profiles) >= 2:
        console.print(f"\n[cyan]当前 Modal Profile:[/cyan] [bold]{active_profile}[/bold]")
        if Confirm.ask("是否切换其他 Modal Profile？", default=False):
            for idx, p in enumerate(profiles, 1):
                mark = " (当前)" if p.name == active_profile else ""
                console.print(f"  [{idx}] {p.name}{mark}")
            raw_p = Prompt.ask("选择编号", default="1").strip()
            if raw_p.isdigit() and 1 <= int(raw_p) <= len(profiles):
                target_p = profiles[int(raw_p) - 1].name
                ok, _ = activate_modal_profile(target_p)
                if ok:
                    active_profile = target_p

    sess = load_active_modal_hub_session()
    client: Optional[HubClient] = None
    gpu_profile: GpuProfile = MODAL_GPU_PROFILES[0]
    if sess:
        with console.status("[cyan]探测现有 Modal GPU Hub 底座状态...[/cyan]"):
            alive = probe_modal_hub_session(sess, timeout=4.0)
        if alive:
            console.print(
                f"\n[bold green]✓ 检测到已有在线 Modal GPU Hub 底座（0 秒秒连）：[/bold green]"
                f"{sess.gpu_label} ({sess.sandbox_id})"
            )
            if sess.dashboard_url:
                console.print(f"  [dim]控制台监控: {sess.dashboard_url}[/dim]")
            act = Prompt.ask(
                "选择操作：[1] 直接 0 秒进入热切换控制台（推荐）  [2] 销毁并切换新 GPU  [3] 立即停止并释放沙盒（停止计费）",
                choices=["1", "2", "3"],
                default="1",
            )
            if act == "3":
                with console.status("[yellow]正在终止 Modal 沙盒并停止计费...[/yellow]"):
                    terminate_modal_hub(sess)
                console.print("[green]✓ Modal 沙盒已终止，计费已立即停止。[/green]")
                return 0
            if act == "1":
                client = HubClient(sess.ctrl_url, sess.control_token)
                gpu_profile = get_modal_gpu_profile(sess.gpu_key)
            else:
                with console.status("[yellow]正在终止旧 Modal 沙盒...[/yellow]"):
                    terminate_modal_hub(sess)
                sess = None
        else:
            clear_active_modal_hub_session()
            sess = None

    if client is None or sess is None:
        gpu_profile = _select_modal_gpu_interactive()
        hours_raw = Prompt.ask("本次沙盒最长存活上限（小时，超时自动关机防忘关；空闲 1h 也会自动停机）", default="4").strip()
        try:
            max_hours = max(0.5, min(24.0, float(hours_raw)))
        except ValueError:
            max_hours = 4.0

        console.print()
        console.rule(f"[bold green]启动 Modal ({gpu_profile.label}) 常驻 GPU Hub 底座 · 第一顺位[/bold green]")
        sess = boot_modal_hub(
            gpu_profile.key,
            profile=active_profile if active_profile != "default" else "",
            hf_token=os.environ.get("HF_TOKEN", ""),
            max_hours=max_hours,
            idle_timeout_sec=3600,
            on_line=lambda ln: console.print(f"  {ln}", style="white", markup=False),
        )
        _trigger_hub_ready_alert(sess.profile, f"Modal {sess.gpu_key}")
        if sess.dashboard_url:
            console.print(f"  [dim]Modal 实时监控面板: {sess.dashboard_url}[/dim]")
        client = HubClient(sess.ctrl_url, sess.control_token)

    return _run_hub_console_loop(
        platform_label=f"Modal ({gpu_profile.label})",
        account_label=sess.profile,
        is_colab=False,
        client=client,
        gpu_profile=gpu_profile,
        modal_sess=sess,
        local_llm_port=DEFAULT_LOCAL_PORT,
        local_comfy_port=COMFY_DEFAULT_LOCAL_PORT,
        local_voxcpm_port=VOXCPM_DEFAULT_LOCAL_PORT,
    )


def run_hub_wizard() -> int:
    table = Table(title="常驻 GPU 算力底座 (GPU Hub · 一机多用 0 秒热切换) — 选择平台", box=box.ROUNDED, header_style="bold cyan")
    table.add_column("#", style="bold yellow", width=4, justify="right")
    table.add_column("平台", style="bold white")
    table.add_column("说明", style="dim")
    table.add_row(
        "★ 1",
        "[bold green]Modal.com（最高优先级 · 零排队秒开 · 推荐默认）[/bold green]",
        "$30/月免费额度（按秒计费）· A10 / L40S / L4 / A100 / RTX PRO 6000 / H100 · Volume 持久化缓存免重下",
    )
    table.add_row(
        "2",
        "Kaggle (免费双卡 T4 × 2 = 32 GB · 备选)",
        "内置智能多号并行抢卡 + 保顺位挂机 + 到卡语音提醒；排到 1 次后 12h 内自由热切 4 大应用",
    )
    table.add_row(
        "3",
        "Google Colab (L4 / G4 96GB / A100 / T4 · 备选)",
        "只抢 1 次卡 + 单条 SSH 同时映射所有端口，随时秒切 4 大应用，不用销毁重抢高端卡",
    )
    console.print()
    console.print(table)
    pick = Prompt.ask("请选择平台（直接回车选 ★ 1 Modal）", choices=["1", "2", "3", "q"], default="1").strip().lower()
    if pick == "q":
        return 0

    if pick == "1":
        return run_modal_hub_wizard()
    if pick == "2":
        return run_kaggle_queue_wizard()

    else:
        ensure_ed25519_ssh_key()
        account = _select_account_interactive()
        if not account:
            return 0
        with console.status(f"[cyan]检查账号 {account.email} 活跃状态...[/cyan]"):
            live_status = fetch_account_live_status(account.email)

        control_token: Optional[str] = None
        gpu_profile: GpuProfile = GPU_PROFILES[0]
        st_cmd = run_colab_cmd(account.email, ["status", "-s", HUB_COLAB_SESSION])
        if st_cmd.returncode == 0 and f"[{HUB_COLAB_SESSION}]" in st_cmd.stdout:
            console.print(f"\n[bold green]检测到已有 Colab GPU Hub 会话：[/bold green]{st_cmd.stdout.strip()}")
            act = Prompt.ask(
                "选择操作：[1] 直接秒连现有底座（0 秒）  [2] 重启底座守护进程  [3] 销毁重建 GPU  [4] 仅停止释放 GPU",
                choices=["1", "2", "3", "4"],
                default="1",
            )
            if act == "4":
                stop_colab_session(account.email, HUB_COLAB_SESSION)
                console.print("[green]✓ 已释放 Colab GPU Hub。[/green]")
                return 0
            if act == "1":
                with console.status("[cyan]探测远端 Hub 守护进程...[/cyan]"):
                    meta = probe_colab_hub_meta(account.email)
                if meta and meta.get("control_token"):
                    control_token = str(meta["control_token"])
                else:
                    console.print("[yellow]远端守护进程未运行，将原地重启守护进程（保留 GPU）。[/yellow]")
            elif act == "3":
                stop_colab_session(account.email, HUB_COLAB_SESSION)

        newly_booted_colab = False
        if control_token is None:
            gpu_profile = _select_gpu_interactive(live_status)
            console.print()
            console.rule(f"[bold cyan]启动 Google Colab ({gpu_profile.label}) 常驻 GPU Hub 底座[/bold cyan]")
            control_token = boot_colab_hub(
                account.email,
                gpu_profile.key,
                hf_token=os.environ.get("HF_TOKEN", ""),
                on_line=lambda ln: console.print(f"  {ln}", style="white", markup=False),
            )
            newly_booted_colab = True

        llm_port = DEFAULT_LOCAL_PORT if is_local_port_free(DEFAULT_LOCAL_PORT) else _pick_local_port(DEFAULT_LOCAL_PORT)
        comfy_port = COMFY_DEFAULT_LOCAL_PORT if is_local_port_free(COMFY_DEFAULT_LOCAL_PORT) else _pick_local_port(COMFY_DEFAULT_LOCAL_PORT)
        vox_port = VOXCPM_DEFAULT_LOCAL_PORT if is_local_port_free(VOXCPM_DEFAULT_LOCAL_PORT) else _pick_local_port(VOXCPM_DEFAULT_LOCAL_PORT)

        console.print(
            f"[bold cyan]建立单条多端口加密 SSH 隧道（LLM:{llm_port} / ComfyUI:{comfy_port} / VoxCPM2:{vox_port}）...[/bold cyan]"
        )
        tunnel = ColabHubMultiTunnel(
            email=account.email,
            local_llm_port=llm_port,
            local_comfy_port=comfy_port,
            local_voxcpm_port=vox_port,
            on_event=lambda m: console.print(f"\n[yellow][隧道] {m}[/yellow]"),
        )
        if not tunnel.start(wait_ready_seconds=30.0):
            tunnel.stop()
            console.print(f"[bold red]✗ Colab Hub SSH 隧道建立失败:[/bold red] {tunnel.last_error}")
            return 1

        if newly_booted_colab:
            _trigger_hub_ready_alert(account.email, f"Colab {gpu_profile.key}")

        client = HubClient(f"http://127.0.0.1:{tunnel.local_ctrl_port}", control_token)
        return _run_hub_console_loop(
            platform_label=f"Google Colab ({gpu_profile.label})",
            account_label=account.email,
            is_colab=True,
            client=client,
            gpu_profile=gpu_profile,
            colab_tunnel=tunnel,
            colab_email=account.email,
            local_llm_port=llm_port,
            local_comfy_port=comfy_port,
            local_voxcpm_port=vox_port,
        )


def run_interactive_wizard(platform: Optional[str] = None) -> int:
    _banner()
    if platform is None:
        table = Table(title="选择云端任务与算力平台", box=box.ROUNDED, header_style="bold cyan")
        table.add_column("#", style="bold yellow", width=4, justify="right")
        table.add_column("模式 / 平台", style="bold white")
        table.add_column("优势与显存规格", style="dim")
        table.add_row(
            "★ 1",
            "[bold green]Modal.com · 全能 GPU 底座 Hub（最高优先级 · 零排队秒开）[/bold green]",
            "$30/月免费额度按秒计费 · L4/L40S/A100/RTX PRO 6000/H100 · Volume 缓存免重下 · 秒切 4 大应用",
        )
        table.add_row(
            "2",
            "GPU 算力底座 Hub · 选平台（Modal / Kaggle / Colab）",
            "统一底座控制台：Modal 优先，Kaggle 免费双T4 与 Google Colab 作为备选热切换底座",
        )
        table.add_row(
            "3",
            "Kaggle · 智能抢卡排队模式（多账号并行 + 语音播报）",
            "免费双卡 T4×2 (32 GB) 备选：多号并行 · 保顺位续排 · 4h 无人值守 · 抢到自动发声喊你",
        )
        table.add_row(
            "4",
            "Google Colab · 独立 Qwen4-35B-A3B LLM API",
            "多 Google 账号切换 · L4(75-115 t/s) / G4(96G 旗舰 Q6_K) / A100 · 加密 SSH 供 Codex 调用",
        )
        table.add_row(
            "5",
            "Kaggle · 独立 Qwen4-35B-A3B LLM API [green](每周 30h 免费)[/green]",
            "多 Kaggle 账号 · 免费双卡 T4 × 2 (32 GB) · Qwen4 无审查+MTP 飙 70-110 t/s 官方 API 手感",
        )
        table.add_row(
            "6",
            "ComfyUI · 独立 4K 生图 (H3) & 无审查视频 [magenta](Sulphur 3)[/magenta]",
            "单独部署 ComfyUI + GGUF + 双卡支持 · 预装 4K 生图/修图 & Sulphur 3 (8步Turbo) 视频工作流",
        )
        table.add_row(
            "7",
            "VoxCPM2 · 独立语音合成 & 声音克隆 [cyan](BDruby/VoxCPM)[/cyan]",
            "单独部署 48kHz 多语种 TTS / 音色设计 / 极致克隆（支持 Kaggle / Colab）",
        )
        console.print()
        console.print(table)
        pick = Prompt.ask("请选择模式（直接回车 = ★ 1 Modal 最高优先级底座）", choices=["1", "2", "3", "4", "5", "6", "7", "q"], default="1").strip().lower()
        if pick == "q":
            return 0
        platform = {"1": "modal", "2": "hub", "3": "queue", "4": "colab", "5": "kaggle", "6": "image", "7": "voxcpm"}[pick]

    if platform == "modal":
        return run_modal_hub_wizard()
    if platform in ("queue", "rush", "wait"):
        return run_kaggle_queue_wizard()
    if platform == "hub":
        return run_hub_wizard()
    if platform == "kaggle":
        return run_kaggle_wizard()
    if platform == "video":
        return run_comfyui_wizard(default_kind="video")
    if platform in ("image", "comfyui"):
        return run_comfyui_wizard()
    if platform in ("voxcpm", "tts", "voice"):
        return run_voxcpm_wizard()
    return run_colab_wizard()


def cmd_accounts() -> int:
    # 1. Modal (highest priority)
    mtable = Table(title="Modal.com（第一优先级主力算力）", box=box.ROUNDED, header_style="bold green")
    mtable.add_column("Profile", style="bold white")
    mtable.add_column("授权状态")
    mtable.add_column("持久化缓存卷")
    mtable.add_column("活跃沙盒")
    if not is_modal_installed():
        mtable.add_row("-", "[red]未安装 modal SDK[/red]", "-", "-")
    elif not is_modal_authenticated():
        mtable.add_row("-", "[yellow]未登录（运行 ./qwencolab add-modal）[/yellow]", MODAL_VOLUME_NAME, "-")
    else:
        m_profiles = list_modal_profiles() or []
        active_p = get_active_modal_profile() or "default"
        running_sbs = list_running_modal_hub_sandboxes(active_p if active_p != "default" else "")
        run_str = (
            "[bold green]● 运行中: " + ", ".join(f"{sid}({g})" for sid, g in running_sbs) + "[/bold green]"
            if running_sbs
            else "[dim]无活跃沙盒（0 计费）[/dim]"
        )
        if m_profiles:
            for mp in m_profiles:
                auth_txt = "[green]✓ 已授权[/green]" if mp.has_token else "[red]缺 Token[/red]"
                name_txt = f"{mp.name} (当前)" if mp.name == active_p else mp.name
                mtable.add_row(name_txt, auth_txt, MODAL_VOLUME_NAME, run_str if mp.name == active_p else "-")
        else:
            mtable.add_row(active_p, "[green]✓ 环境变量授权[/green]", MODAL_VOLUME_NAME, run_str)
    console.print(mtable)

    auto_import_existing_colab_cli_account()
    records = list_accounts()
    if records:
        with console.status("[cyan]正在查询所有 Google 账号 Colab 额度...[/cyan]"):
            statuses = fetch_all_accounts_live_status(records)
        table = Table(title="Google Colab 账号及额度", box=box.ROUNDED, header_style="bold cyan")
        table.add_column("邮箱", style="bold white")
        table.add_column("备注", style="dim")
        table.add_column("Colab 额度")
        table.add_column("可申请 GPU")
        table.add_column("活跃会话")
        for r in records:
            st = statuses.get(r.email)
            table.add_row(r.email, r.alias or "-", _format_ccu(st), _format_eligible_gpus(st), _format_sessions(st))
        console.print(table)
    else:
        console.print("[dim]尚无已保存 Google Colab 账号。[/dim]")

    k_records = list_kaggle_accounts()
    if k_records:
        with console.status("[cyan]正在查询所有 Kaggle 账号本周 GPU 额度...[/cyan]"):
            k_statuses = fetch_all_kaggle_live_status(k_records)
        ktable = Table(title="Kaggle 账号及本周免费 GPU 额度", box=box.ROUNDED, header_style="bold cyan")
        ktable.add_column("Kaggle 账号", style="bold white")
        ktable.add_column("备注", style="dim")
        ktable.add_column("本周剩余 GPU 额度")
        ktable.add_column("活跃会话")
        for r in k_records:
            st = k_statuses.get(r.username)
            sess_str = "[green]运行中[/green]" if (st and st.tunnel_healthy) else "[dim]无活跃任务[/dim]"
            ktable.add_row(r.username, r.alias or "-", _format_kaggle_quota(st), sess_str)
        console.print(ktable)
    else:
        console.print("[dim]尚无已保存 Kaggle 账号（运行 ./qwencolab kaggle 添加）。[/dim]")
    return 0


def cmd_stop_all() -> int:
    stopped = 0
    m_stopped = stop_all_modal_sandboxes()
    if m_stopped:
        console.print(f"[yellow]正在终止 {m_stopped} 个 Modal GPU Hub 沙盒（立即停止按秒计费）...[/yellow]")
        stopped += m_stopped

    for r in list_accounts():
        for sname in (HUB_COLAB_SESSION, DEFAULT_SESSION_NAME, COMFY_COLAB_SESSION, VOXCPM_COLAB_SESSION):
            st = run_colab_cmd(r.email, ["status", "-s", sname])
            if st.returncode == 0 and f"[{sname}]" in st.stdout:
                console.print(f"[yellow]正在停止 Colab {r.email} 的 [{sname}] 会话...[/yellow]")
                stop_colab_session(r.email, sname)
                stopped += 1

    for kr in list_kaggle_accounts():
        hs = load_active_kaggle_hub_session(kr.username)
        if hs and hs.ctrl_url:
            hc = HubClient(hs.ctrl_url, hs.control_token)
            if hc.check_health(timeout=4.0):
                console.print(f"[yellow]正在远程关闭 Kaggle {kr.username} 的 GPU Hub 底座...[/yellow]")
                hc.shutdown_hub()
                clear_active_kaggle_hub_session(kr.username)
                stopped += 1
        st = fetch_kaggle_live_status(kr.username)
        if st.active_session and st.tunnel_healthy:
            console.print(f"[yellow]正在远程关闭 Kaggle {kr.username} 的 LLM GPU 任务...[/yellow]")
            shutdown_kaggle_remote(st.active_session)
            stopped += 1
        cs = load_active_kaggle_comfy_session(kr.username)
        if cs and cs.tunnel_url and check_comfy_health(cs.tunnel_url, timeout=4.0):
            console.print(f"[yellow]正在远程关闭 Kaggle {kr.username} 的 ComfyUI GPU 任务...[/yellow]")
            shutdown_kaggle_comfy_remote(cs)
            stopped += 1
        vs = load_active_kaggle_voxcpm_session(kr.username)
        if vs and vs.tunnel_url and check_voxcpm_health(vs.tunnel_url, timeout=4.0):
            console.print(f"[yellow]正在远程关闭 Kaggle {kr.username} 的 VoxCPM2 GPU 任务...[/yellow]")
            shutdown_kaggle_voxcpm_remote(vs)
            stopped += 1

    if stopped == 0:
        console.print("[green]所有 Modal、Colab 与 Kaggle 账号均无活跃会话。[/green]")
    else:
        console.print(f"[bold green]✓ 已释放 {stopped} 个活跃云端 GPU 会话。[/bold green]")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    # Ensure clean Ctrl+C behavior
    signal.signal(signal.SIGINT, signal.default_int_handler)
    args = argv if argv is not None else sys.argv[1:]

    if not args:
        try:
            return run_interactive_wizard()
        except KeyboardInterrupt:
            console.print("\n[yellow]已取消操作。[/yellow]")
            return 130
        except Exception as exc:
            console.print(Panel(f"[bold red]{exc}[/bold red]", title="运行出错", border_style="red"))
            return 1

    sub = args[0].lower()
    if sub in ("-h", "--help", "help"):
        console.print(
            "[bold cyan]QwenColab[/bold cyan] — Modal 第一优先级 + 常驻 GPU 算力底座 + 一键热切换 LLM / 4K 生图 / Sulphur 3 无审查视频 / VoxCPM2\n\n"
            "用法:\n"
            "  [bold]./qwencolab[/bold]              启动交互式向导（默认 ★ 1 Modal.com 零排队底座）\n"
            "  [bold]./qwencolab modal[/bold]        直达 Modal.com GPU Hub 底座（最高优先级 · 零排队秒开）\n"
            "  [bold]./qwencolab hub[/bold]          进入多平台 GPU Hub 底座（Modal 优先 / Kaggle / Colab）\n"
            "  [bold]./qwencolab queue[/bold]        直达 Kaggle 智能抢卡排队模式（多账号并行 + 保顺位续排 + 到卡语音播报）\n"
            "  [bold]./qwencolab colab[/bold]        独立进入 Google Colab Qwen4-35B-A3B LLM 部署\n"
            "  [bold]./qwencolab kaggle[/bold]       独立进入 Kaggle 免费双卡 T4×2 Qwen4-35B-A3B LLM 部署\n"
            "  [bold]./qwencolab image[/bold]        独立进入 ComfyUI（4K 生图 / Sulphur 3 无审查视频+配音）\n"
            "  [bold]./qwencolab video[/bold]        独立进入 ComfyUI 并默认选中 Sulphur 3 无审查视频+配音\n"
            "  [bold]./qwencolab voxcpm[/bold]       独立进入 BDruby/VoxCPM (VoxCPM2 语音合成 & 声音克隆) 部署\n"
            "  [bold]./qwencolab accounts[/bold]     查看所有已保存 Modal / Colab / Kaggle 账号状态与额度\n"
            "  [bold]./qwencolab add-modal[/bold]    登录/配置 Modal.com 账号（浏览器一键授权或 Token）\n"
            "  [bold]./qwencolab add[/bold]          添加/登录新的 Google 账号\n"
            "  [bold]./qwencolab add-kaggle[/bold]   添加/登录新的 Kaggle 账号\n"
            "  [bold]./qwencolab test-alert[/bold]   试听抢卡成功提示音 + 中文语音播报 + macOS 系统通知\n"
            "  [bold]./qwencolab stop[/bold]         一键停止所有账号下运行中的 Modal / Colab / Kaggle GPU 会话\n"
            "  [bold]./qwencolab codex[/bold]        打印 Codex CLI 接入配置片段\n"
            "  [bold]./qwencolab web[/bold]          启动 Web 控制台（多任务并行部署 + 标准 API 网关）\n"
            "  [bold]./qwencolab web --demo[/bold]   演示模式预览 Web 控制台（假 GPU，不计费）\n"
            "  [bold]./qwencolab web-cloud deploy[/bold] 把控制台部署到 Modal 云端（任何设备打开网址即用）\n"
        )
        return 0
    if sub in ("test-alert", "alert-test"):
        console.print("[cyan]正在测试抢卡提示音 + 中文语音播报 + macOS 通知中心弹窗...[/cyan]")
        notify_gpu_ready(
            title="QwenColab 提醒测试",
            message="提示音与中文语音播报正常！抢到算力后会自动提醒您。",
            speech_text="提示音测试成功！云端算力就绪后，我会像这样语音叫您回来操作。",
            repeat_chime=2,
            blocking=True,
        )
        console.print("[green]✓ 测试播报完成。[/green]")
        return 0
    if sub in ("modal", "queue", "rush", "wait", "hub", "colab", "kaggle", "image", "video", "comfyui", "voxcpm", "tts", "voice"):
        try:
            return run_interactive_wizard(platform=sub)
        except KeyboardInterrupt:
            console.print("\n[yellow]已取消操作。[/yellow]")
            return 130
        except Exception as exc:
            console.print(Panel(f"[bold red]{exc}[/bold red]", title="运行出错", border_style="red"))
            return 1
    if sub == "accounts":
        return cmd_accounts()
    if sub == "add-modal":
        _add_modal_account_interactive()
        return 0
    if sub == "add":
        _add_account_interactive()
        return 0
    if sub == "add-kaggle":
        _add_kaggle_account_interactive()
        return 0
    if sub == "stop":
        return cmd_stop_all()
    if sub in ("web-cloud", "cloud"):
        from qwencolab_app.cloud_deploy import main as cloud_main

        return cloud_main(args[1:])
    if sub == "web":
        from qwencolab_app.web_console import main as web_main

        return web_main(args[1:])
    if sub == "codex":
        port = int(args[1]) if len(args) > 1 and args[1].isdigit() else DEFAULT_LOCAL_PORT
        console.print(build_codex_profile_snippet(port, DEFAULT_MODEL_ALIAS, DEFAULT_API_KEY))
        return 0

    console.print(f"[red]未知子命令: {sub}[/red]（运行 `./qwencolab --help` 查看帮助）")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
