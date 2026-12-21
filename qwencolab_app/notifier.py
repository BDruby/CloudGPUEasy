"""Audio, Chinese voice (TTS), and native desktop notifications when a cloud GPU is acquired."""

from __future__ import annotations

import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path


_CHIME_CANDIDATES = (
    "/System/Library/Sounds/Glass.aiff",
    "/System/Library/Sounds/Hero.aiff",
    "/System/Library/Sounds/Ping.aiff",
)


def _pick_macos_zh_voice() -> str:
    """Return preferred installed macOS Mandarin voice (Tingting) or empty string for default."""
    if not shutil.which("say"):
        return ""
    try:
        res = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, timeout=3)
        for preferred in ("Tingting", "Meijia", "Sinji"):
            for ln in res.stdout.splitlines():
                if ln.startswith(preferred + " "):
                    return preferred
    except Exception:
        pass
    return ""


def _run_alert_sync(title: str, message: str, speech_text: str, repeat_chime: int = 2) -> None:
    # 1. Terminal bell (always safe fallback)
    try:
        sys.stdout.write("\a")
        sys.stdout.flush()
    except Exception:
        pass

    if sys.platform == "darwin":
        # 2. macOS Notification Center banner
        if shutil.which("osascript"):
            safe_msg = message.replace("\\", "\\\\").replace('"', '\\"')
            safe_title = title.replace("\\", "\\\\").replace('"', '\\"')
            script = f'display notification "{safe_msg}" with title "{safe_title}" sound name "Glass"'
            try:
                subprocess.run(["osascript", "-e", script], capture_output=True, timeout=5)
            except Exception:
                pass

        # 3. Crisp chime via afplay
        if shutil.which("afplay"):
            chime = next((p for p in _CHIME_CANDIDATES if Path(p).is_file()), None)
            if chime:
                for i in range(max(1, repeat_chime)):
                    try:
                        subprocess.run(["afplay", chime], capture_output=True, timeout=4)
                    except Exception:
                        break
                    if i + 1 < repeat_chime:
                        time.sleep(0.25)

        # 4. Spoken Chinese voice announcement via macOS `say`
        if speech_text and shutil.which("say"):
            voice = _pick_macos_zh_voice()
            cmd = ["say"]
            if voice:
                cmd += ["-v", voice]
            cmd += ["-r", "185", speech_text]
            try:
                subprocess.run(cmd, capture_output=True, timeout=15)
            except Exception:
                pass
    else:
        if shutil.which("notify-send"):
            try:
                subprocess.run(["notify-send", title, message], capture_output=True, timeout=5)
            except Exception:
                pass
        if speech_text and shutil.which("espeak"):
            try:
                subprocess.run(["espeak", speech_text], capture_output=True, timeout=10)
            except Exception:
                pass


def notify_gpu_ready(
    *,
    title: str = "QwenColab 算力已就绪",
    message: str = "Kaggle 双卡 T4 GPU 底座已上线，可以开始热切换模型！",
    speech_text: str = "双卡 T4 算力已抢到，GPU 底座已就绪，请回来操作",
    repeat_chime: int = 2,
    blocking: bool = False,
) -> None:
    """Trigger system chime + Chinese voice alert + desktop notification."""
    if blocking:
        _run_alert_sync(title, message, speech_text, repeat_chime)
    else:
        threading.Thread(
            target=_run_alert_sync,
            args=(title, message, speech_text, repeat_chime),
            daemon=True,
        ).start()
