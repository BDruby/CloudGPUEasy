"""One-command cloud deployment of the Web console to your Modal workspace.

    ./qwencolab web-cloud deploy   # deploy/update, print your console URL
    ./qwencolab web-cloud url      # print the saved URL + token link
    ./qwencolab web-cloud stop     # stop the cloud console app

Your Modal token is read from your existing local login (~/.modal.toml) and
stored as a Modal Secret in your own workspace; it never leaves your account.
The console access token is generated once and kept in
~/.config/qwencolab/web/cloud.json (0600).
"""

from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import sys
from pathlib import Path
from typing import Dict, Optional, Tuple

from qwencolab_app._util import write_private_json

CLOUD_STATE_PATH = Path.home() / ".config" / "qwencolab" / "web" / "cloud.json"
REPO_ROOT = Path(__file__).resolve().parent.parent
MODAL_TOML = Path.home() / ".modal.toml"


def _read_modal_token() -> Tuple[str, str, str]:
    """Return (token_id, token_secret, profile) from env or ~/.modal.toml."""
    if os.environ.get("MODAL_TOKEN_ID") and os.environ.get("MODAL_TOKEN_SECRET"):
        return os.environ["MODAL_TOKEN_ID"], os.environ["MODAL_TOKEN_SECRET"], "env"
    if not MODAL_TOML.is_file():
        return "", "", ""
    profiles: Dict[str, Dict[str, str]] = {}
    current = ""
    for raw in MODAL_TOML.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if line.startswith("[") and line.endswith("]"):
            current = line[1:-1].strip().strip('"').strip("'")
            profiles[current] = {}
        elif current and "=" in line:
            key, val = line.split("=", 1)
            profiles[current][key.strip()] = val.strip().strip('"').strip("'")
    for name, data in profiles.items():
        if data.get("active", "").lower() == "true" and data.get("token_id"):
            return data["token_id"], data.get("token_secret", ""), name
    for name, data in profiles.items():
        if data.get("token_id") and data.get("token_secret"):
            return data["token_id"], data["token_secret"], name
    return "", "", ""


def _load_state() -> dict:
    if CLOUD_STATE_PATH.is_file():
        try:
            return json.loads(CLOUD_STATE_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def deploy() -> int:
    token_id, token_secret, profile = _read_modal_token()
    if not token_id or not token_secret:
        print("✗ 还没登录 Modal。先运行 ./qwencolab add-modal 完成授权，再回来部署云端控制台。")
        return 1
    state = _load_state()
    web_token = state.get("web_token") or secrets.token_urlsafe(24)
    env = {
        **os.environ,
        "MODAL_TOKEN_ID": token_id,
        "MODAL_TOKEN_SECRET": token_secret,
        "CGE_WEB_TOKEN": web_token,
    }
    print(f"☁️  正在把 Web 控制台部署到你的 Modal 工作区（profile: {profile}）…")
    proc = subprocess.run(
        [sys.executable, "-m", "modal", "deploy", "qwencolab_app/modal_web_app.py"],
        cwd=str(REPO_ROOT), env=env, capture_output=True, text=True,
    )
    output = (proc.stdout or "") + (proc.stderr or "")
    print(output.strip()[-2000:])
    if proc.returncode != 0:
        print("✗ 部署失败，请看上面的 Modal 输出。")
        return proc.returncode
    match = re.search(r"https://[^\s\"']+\.modal\.run[^\s\"']*", output)
    url = match.group(0).rstrip("/") if match else state.get("url", "")
    write_private_json(CLOUD_STATE_PATH, {"url": url, "web_token": web_token, "profile": profile})
    print("\n✅ 云端控制台已上线（任何设备打开即可，不用本地开终端）：")
    if url:
        print(f"   控制台: {url}/?token={web_token}")
        print(f"   LLM 网关 Base URL: {url}/v1（每个部署卡片上有独立 API Key）")
    else:
        print("   URL 见上方 Modal 输出；之后运行 ./qwencolab web-cloud url 可再查看。")
    print("   说明：控制台容器闲置自动休眠、几乎不花钱；GPU 部署按秒计费，用完记得在页面关机。")
    return 0


def show_url() -> int:
    state = _load_state()
    if not state.get("url"):
        print("还没部署过云端控制台。运行 ./qwencolab web-cloud deploy")
        return 1
    print(f"控制台: {state['url']}/?token={state.get('web_token', '')}")
    print(f"LLM 网关 Base URL: {state['url']}/v1")
    return 0


def stop() -> int:
    print("正在停止云端控制台 App（已创建的 GPU 部署不受影响，仍可在 Modal 后台管理）…")
    proc = subprocess.run(
        [sys.executable, "-m", "modal", "app", "stop", "cloudgpueasy-web"],
        cwd=str(REPO_ROOT),
    )
    return proc.returncode


def main(argv: Optional[list] = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    cmd = (args[0] if args else "deploy").lower()
    if cmd in ("deploy", "up", "start"):
        return deploy()
    if cmd in ("url", "status"):
        return show_url()
    if cmd in ("stop", "down"):
        return stop()
    print("用法: ./qwencolab web-cloud [deploy|url|stop]")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
