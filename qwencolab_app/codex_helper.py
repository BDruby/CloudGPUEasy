"""Codex CLI / OpenAI-compatible config helpers and live endpoint probes."""

from __future__ import annotations

import json
import re
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional, Tuple


CODEX_CONFIG_PATH = Path.home() / ".codex" / "config.toml"
MANAGED_START = "# >>> qwencolab managed block >>>"
MANAGED_END = "# <<< qwencolab managed block <<<"


def build_codex_profile_snippet(
    port: int,
    model_alias: str,
    api_key: str,
    ctx_size: int = 262144,
) -> str:
    auto_compact = max(8192, int(ctx_size * 0.82))
    return f"""{MANAGED_START}
[model_providers.colab_qwen]
name = "QwenColab Qwen4 Uncensored"
base_url = "http://127.0.0.1:{port}/v1"
wire_api = "responses"
env_key = "COLAB_QWEN_API_KEY"

[profiles.colab-qwen]
model = "{model_alias}"
model_provider = "colab_qwen"
model_context_window = {ctx_size}
model_auto_compact_token_limit = {auto_compact}
{MANAGED_END}"""


def install_codex_profile(
    port: int,
    model_alias: str,
    api_key: str,
    ctx_size: int = 65536,
) -> Tuple[Path, Optional[Path]]:
    """Safely upsert the `[profiles.colab-qwen]` block into ~/.codex/config.toml.

    Never alters existing default `model_provider` or other user settings, and
    always creates a timestamped backup before modifying an existing file.
    """
    CODEX_CONFIG_PATH.parent.mkdir(parents=True, exist_ok=True)
    backup_path = None
    existing = ""
    if CODEX_CONFIG_PATH.is_file():
        existing = CODEX_CONFIG_PATH.read_text(encoding="utf-8")
        backup_path = CODEX_CONFIG_PATH.with_name(
            f"config.toml.bak.{time.strftime('%Y%m%d-%H%M%S')}"
        )
        shutil.copy2(CODEX_CONFIG_PATH, backup_path)

    block = build_codex_profile_snippet(port, model_alias, api_key, ctx_size)
    pattern = re.compile(
        re.escape(MANAGED_START) + r".*?" + re.escape(MANAGED_END),
        re.DOTALL,
    )
    if pattern.search(existing):
        updated = pattern.sub(block, existing)
    else:
        sep = "\n\n" if existing and not existing.endswith("\n\n") else ("\n" if existing and not existing.endswith("\n") else "")
        updated = existing + sep + block + "\n"

    CODEX_CONFIG_PATH.write_text(updated, encoding="utf-8")
    return CODEX_CONFIG_PATH, backup_path


def probe_openai_endpoints(port: int, model_alias: str, api_key: str) -> dict:
    """Verify /v1/models, /v1/chat/completions, and /v1/responses through the local tunnel."""
    base = f"http://127.0.0.1:{port}/v1"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    report = {}

    # 1. /v1/models
    try:
        req = urllib.request.Request(f"{base}/models", headers=headers)
        with opener.open(req, timeout=10) as r:
            data = json.loads(r.read().decode("utf-8"))
            ids = [m.get("id") for m in data.get("data", [])]
            report["models"] = (True, ", ".join(ids) or "OK")
    except Exception as e:
        report["models"] = (False, str(e))

    # 2. /v1/chat/completions
    t0 = time.time()
    try:
        body = json.dumps({
            "model": model_alias,
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "developer", "content": "Reply concisely."},
                {"role": "user", "content": "Reply with exactly: OK"},
            ],
            "max_tokens": 16,
            "temperature": 0.0,
        }).encode("utf-8")
        req = urllib.request.Request(f"{base}/chat/completions", data=body, headers=headers, method="POST")
        with opener.open(req, timeout=90) as r:
            data = json.loads(r.read().decode("utf-8"))
            msg = data["choices"][0]["message"]
            txt = (msg.get("content") or msg.get("reasoning_content") or "").strip().replace("\n", " ")[:60]
            report["chat_completions"] = (True, f"{txt!r} ({time.time()-t0:.2f}s)")
    except Exception as e:
        report["chat_completions"] = (False, str(e))

    # 3. /v1/responses (Codex wire API — includes developer item + missing type to verify compatibility proxy)
    t1 = time.time()
    try:
        body = json.dumps({
            "model": model_alias,
            "instructions": "You are a concise coding assistant.",
            "input": [
                {"role": "developer", "content": [{"type": "input_text", "text": "Be brief."}]},
                {"role": "user", "content": [{"type": "input_text", "text": "Reply with exactly: OK"}]},
            ],
            "max_output_tokens": 16,
        }).encode("utf-8")
        req = urllib.request.Request(f"{base}/responses", data=body, headers=headers, method="POST")
        with opener.open(req, timeout=90) as r:
            data = json.loads(r.read().decode("utf-8"))
            status = data.get("status", "ok")
            report["responses_api"] = (True, f"status={status} ({time.time()-t1:.2f}s)")
    except urllib.error.HTTPError as e:
        report["responses_api"] = (False, f"HTTP {e.code}: {e.read().decode('utf-8', errors='replace')[:120]}")
    except Exception as e:
        report["responses_api"] = (False, str(e))

    return report
