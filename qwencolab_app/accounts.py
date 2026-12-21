"""Multi-Google-Account manager for isolated Colab CLI authentication and quota visibility."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.parse
import urllib.request
import webbrowser
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
from importlib import resources
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import keyring
from colab_cli.auth import (
    KEYRING_SERVICE_NAME as COLAB_KEYRING_SERVICE,
    KEYRING_USERNAME as COLAB_KEYRING_USER,
    PUBLIC_SCOPES,
    REMOTE_REDIRECT_URI,
)
from colab_cli.client import Client, ListedAssignment, Prod
from google.auth.transport.requests import AuthorizedSession, Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow


APP_CONFIG_DIR = Path.home() / ".config" / "qwencolab"
ACCOUNTS_INDEX_PATH = APP_CONFIG_DIR / "accounts.json"
ACCOUNTS_DATA_DIR = APP_CONFIG_DIR / "accounts"
VAULT_KEYRING_SERVICE = "qwencolab-google-accounts"


@dataclass
class AccountRecord:
    email: str
    alias: str = ""
    added_at: float = 0.0
    last_used_at: float = 0.0


@dataclass
class AccountLiveStatus:
    email: str
    ok: bool
    ccu_balance: Optional[float] = None
    usage_rate: Optional[float] = None
    active_assignments: Tuple[ListedAssignment, ...] = ()
    eligible_gpus: Tuple[str, ...] = ()
    ineligible_gpus: Tuple[str, ...] = ()
    error: str = ""


def _ensure_private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


def _write_private_json(path: Path, payload: dict) -> None:
    _ensure_private_dir(path.parent)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _safe_account_slug(email: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", email.strip().lower())


def get_account_dir(email: str) -> Path:
    d = ACCOUNTS_DATA_DIR / _safe_account_slug(email)
    _ensure_private_dir(d)
    return d


def get_account_sessions_path(email: str) -> Path:
    return get_account_dir(email) / "sessions.json"


def get_account_adc_path(email: str) -> Path:
    return get_account_dir(email) / "adc.json"


def _load_oauth_client_config() -> dict:
    user_cfg = Path.home() / ".colab-cli-oauth-config.json"
    if user_cfg.is_file():
        return json.loads(user_cfg.read_text(encoding="utf-8"))
    ref = resources.files("colab_cli").joinpath("oauth_config.json")
    return json.loads(ref.read_text(encoding="utf-8"))


def _fetch_email_from_creds(creds: Credentials) -> str:
    if not creds.valid or not creds.token:
        creds.refresh(Request())
    qs = urllib.parse.urlencode({"access_token": creds.token})
    url = f"https://oauth2.googleapis.com/tokeninfo?{qs}"
    with urllib.request.urlopen(url, timeout=12) as resp:
        info = json.loads(resp.read().decode("utf-8"))
    email = info.get("email")
    if not email:
        raise RuntimeError("无法从 Google token 获取邮箱地址（缺少 userinfo.email scope）。")
    return email.strip().lower()


def _save_account_credentials(email: str, creds: Credentials) -> None:
    raw = json.loads(creds.to_json())
    raw["type"] = "authorized_user"
    raw_str = json.dumps(raw)
    try:
        keyring.set_password(VAULT_KEYRING_SERVICE, email, raw_str)
    except Exception:
        pass
    _write_private_json(get_account_adc_path(email), raw)


def load_account_credentials(email: str) -> Optional[Credentials]:
    raw_str: Optional[str] = None
    try:
        raw_str = keyring.get_password(VAULT_KEYRING_SERVICE, email)
    except Exception:
        raw_str = None

    adc_path = get_account_adc_path(email)
    if not raw_str and adc_path.is_file():
        raw_str = adc_path.read_text(encoding="utf-8")

    if not raw_str:
        return None

    data = json.loads(raw_str)
    creds = Credentials.from_authorized_user_info(data, PUBLIC_SCOPES)
    # Ensure isolated ADC file stays materialized for `colab --auth=adc` subprocesses.
    if not adc_path.is_file():
        data["type"] = "authorized_user"
        _write_private_json(adc_path, data)
    return creds


def list_accounts() -> List[AccountRecord]:
    if not ACCOUNTS_INDEX_PATH.is_file():
        return []
    try:
        data = json.loads(ACCOUNTS_INDEX_PATH.read_text(encoding="utf-8"))
        records = [AccountRecord(**item) for item in data.get("accounts", [])]
        records.sort(key=lambda r: (r.last_used_at, r.added_at), reverse=True)
        return records
    except Exception:
        return []


def _save_accounts_index(records: List[AccountRecord]) -> None:
    _write_private_json(
        ACCOUNTS_INDEX_PATH,
        {"accounts": [asdict(r) for r in records]},
    )


def upsert_account(email: str, creds: Credentials, alias: str = "") -> AccountRecord:
    email = email.strip().lower()
    _save_account_credentials(email, creds)
    records = list_accounts()
    now = time.time()
    existing = next((r for r in records if r.email == email), None)
    if existing:
        if alias:
            existing.alias = alias
        existing.last_used_at = now
        rec = existing
    else:
        rec = AccountRecord(email=email, alias=alias, added_at=now, last_used_at=now)
        records.append(rec)
    _save_accounts_index(records)
    return rec


def touch_account_used(email: str) -> None:
    records = list_accounts()
    for r in records:
        if r.email == email:
            r.last_used_at = time.time()
            break
    _save_accounts_index(records)


def remove_account(email: str) -> None:
    email = email.strip().lower()
    records = [r for r in list_accounts() if r.email != email]
    _save_accounts_index(records)
    try:
        keyring.delete_password(VAULT_KEYRING_SERVICE, email)
    except Exception:
        pass
    adc_path = get_account_adc_path(email)
    if adc_path.exists():
        try:
            adc_path.unlink()
        except OSError:
            pass


def auto_import_existing_colab_cli_account() -> Optional[AccountRecord]:
    """Import the currently logged-in `colab-cli` keyring account if not yet saved."""
    try:
        token_json = keyring.get_password(COLAB_KEYRING_SERVICE, COLAB_KEYRING_USER)
    except Exception:
        return None
    if not token_json:
        return None

    try:
        creds = Credentials.from_authorized_user_info(json.loads(token_json), PUBLIC_SCOPES)
        if not creds.valid and creds.refresh_token:
            creds.refresh(Request())
        email = _fetch_email_from_creds(creds)
    except Exception:
        return None

    existing = {r.email for r in list_accounts()}
    if email in existing:
        return None
    return upsert_account(email, creds, alias="已导入默认账号")


def login_new_google_account(
    alias: str = "",
    open_browser: bool = True,
    on_url=None,
    read_code=None,
) -> AccountRecord:
    """Run Google's official Colab OAuth2 flow with account chooser (`select_account`)."""
    client_config = _load_oauth_client_config()
    flow = InstalledAppFlow.from_client_config(client_config, PUBLIC_SCOPES)
    flow.redirect_uri = REMOTE_REDIRECT_URI
    auth_url, _ = flow.authorization_url(
        prompt="select_account consent",
        access_type="offline",
        token_usage="remote",
    )

    if on_url:
        on_url(auth_url)
    if open_browser:
        try:
            webbrowser.open(auth_url)
        except Exception:
            pass

    if read_code:
        code = read_code().strip()
    else:
        code = input("请粘贴浏览器显示的授权码 (Authorization code): ").strip()

    if not code:
        raise ValueError("未输入授权码，已取消登录。")

    flow.fetch_token(code=code)
    creds = flow.credentials
    email = _fetch_email_from_creds(creds)
    return upsert_account(email, creds, alias=alias)


def fetch_account_live_status(email: str) -> AccountLiveStatus:
    """Query live CCU balance and active Colab sessions for an account without touching global state."""
    try:
        creds = load_account_credentials(email)
        if not creds:
            return AccountLiveStatus(email=email, ok=False, error="凭证缺失，请重新登录")
        if not creds.valid:
            creds.refresh(Request())
            _save_account_credentials(email, creds)

        session = AuthorizedSession(creds)
        client = Client(Prod(), session)

        balance: Optional[float] = None
        rate: Optional[float] = None
        eligible_gpus: Tuple[str, ...] = ()
        ineligible_gpus: Tuple[str, ...] = ()
        try:
            resp = session.get(
                "https://colab.research.google.com/tun/m/ccu-info",
                params={"authuser": "0"},
                headers={"Accept": "application/json", "X-Colab-Client-Agent": "colab-cli"},
                timeout=15,
            )
            if resp.ok:
                txt = resp.text
                if txt.startswith(")]}'\n"):
                    txt = txt[5:]
                raw_ccu = json.loads(txt)
                if "currentBalance" in raw_ccu:
                    balance = float(raw_ccu["currentBalance"])
                if "consumptionRateHourly" in raw_ccu:
                    rate = float(raw_ccu["consumptionRateHourly"])
                eligible_gpus = tuple(str(g).upper() for g in raw_ccu.get("eligibleGpus", []))
                ineligible_gpus = tuple(str(g).upper() for g in raw_ccu.get("ineligibleGpus", []))
        except Exception:
            try:
                usage = client.get_consumption_user_info()
                balance = usage.paid_compute_units_balance
                rate = usage.consumption_rate_hourly
            except Exception:
                pass

        assignments = tuple(client.list_assignments())
        return AccountLiveStatus(
            email=email,
            ok=True,
            ccu_balance=balance,
            usage_rate=rate,
            active_assignments=assignments,
            eligible_gpus=eligible_gpus,
            ineligible_gpus=ineligible_gpus,
        )
    except Exception as exc:
        return AccountLiveStatus(email=email, ok=False, error=str(exc))


def fetch_all_accounts_live_status(records: List[AccountRecord]) -> Dict[str, AccountLiveStatus]:
    results: Dict[str, AccountLiveStatus] = {}
    if not records:
        return results
    with ThreadPoolExecutor(max_workers=min(6, len(records))) as pool:
        future_map = {pool.submit(fetch_account_live_status, r.email): r.email for r in records}
        for fut in as_completed(future_map):
            email = future_map[fut]
            results[email] = fut.result()
    return results


def build_colab_env(email: str) -> Dict[str, str]:
    """Build an isolated environment dict so `colab --auth=adc` authenticates as `email`."""
    creds = load_account_credentials(email)
    if not creds:
        raise RuntimeError(f"账号 {email} 凭证不存在，请先重新登录。")
    adc_path = get_account_adc_path(email)
    if not adc_path.is_file():
        _save_account_credentials(email, creds)

    env = os.environ.copy()
    env["GOOGLE_APPLICATION_CREDENTIALS"] = str(adc_path)
    return env
