"""Local transparent HTTP/SSE compatibility proxy for Codex CLI -> Qwen3.8 llama-server.

Solves two real-world incompatibilities when connecting OpenAI Codex CLI to Qwen3.8 GGUF
on llama-server without modifying the remote model or breaking streaming:
1. Qwen3.8's embedded Jinja template strictly raises HTTP 500
   ("System message must be at the beginning.") whenever more than one system/developer
   message appears. Codex routinely sends `instructions` plus additional `developer`
   context items in `input`. This proxy consolidates all system/developer directives
   into a single leading `instructions` / `system` message.
2. Codex occasionally sends Responses API `input` items lacking an explicit `"type"`
   field (triggering llama-server's HTTP 400 "Cannot determine type of 'item'") or
   OpenAI-hosted tool declarations (`web_search`, `tool_search`, etc.). This proxy
   normalizes `input` items cleanly while preserving all function tool calls and
   streaming SSE chunks in real time.
"""

from __future__ import annotations

import http.client
import json
import socket
import ssl
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, List, Optional
from urllib.parse import urlparse


_SUPPORTED_RESPONSES_ITEM_TYPES = {
    "message",
    "function_call",
    "function_call_output",
}

_UNSUPPORTED_TOOL_TYPES = {
    "web_search",
    "web_search_preview",
    "tool_search",
    "namespace",
    "custom",
    "computer_use_preview",
    "file_search",
    "code_interpreter",
}


def _sanitize_tool_arguments(raw_args: Any) -> str:
    """Ensure tool-call arguments are always a valid JSON object string.

    llama-server parses historical `function_call.arguments` with nlohmann::json
    before passing them to Qwen3.8's Jinja template (which expects a dict/mapping).
    If a previous turn produced truncated or malformed JSON, llama-server returns
    HTTP 500 on every subsequent retry in the thread unless we repair/wrap it.
    """
    if raw_args is None or raw_args == "":
        return "{}"
    if isinstance(raw_args, dict):
        return json.dumps(raw_args, ensure_ascii=False)
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                return raw_args
            return json.dumps({"value": parsed}, ensure_ascii=False)
        except Exception:
            return json.dumps(
                {"_raw_truncated_arguments": raw_args[:4000]},
                ensure_ascii=False,
            )
    return json.dumps({"value": raw_args}, ensure_ascii=False)


def _extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                txt = block.get("text") or block.get("content") or ""
                if isinstance(txt, str) and txt:
                    parts.append(txt)
        return "\n".join(parts)
    if isinstance(content, dict):
        txt = content.get("text") or content.get("content") or ""
        return txt if isinstance(txt, str) else ""
    return ""


SPEED_MODES = ("fast", "balanced", "deep")


def _apply_speed_mode(payload: dict, mode: str, is_responses: bool) -> None:
    """Prevent Qwen3.8 17K-token runaway thinking loops while honoring official Qwen3.8 sampling."""
    if mode == "fast":
        # Official Qwen3.8 Instruct / Non-Thinking mode: instant response, zero <think> stall
        payload["chat_template_kwargs"] = {
            **(payload.get("chat_template_kwargs") if isinstance(payload.get("chat_template_kwargs"), dict) else {}),
            "enable_thinking": False,
        }
        if is_responses:
            payload["reasoning"] = {"effort": "none"}
            payload.setdefault("max_output_tokens", 4096)
        else:
            payload["reasoning_effort"] = "none"
            payload.setdefault("max_tokens", 4096)
        payload["reasoning_budget"] = 0
        payload.setdefault("temperature", 0.7)
        payload.setdefault("top_p", 0.8)
        payload["presence_penalty"] = 1.5
    elif mode == "balanced":
        # Light thinking with strict budget cap (prevents 30-min runaway thinking loops!)
        if is_responses:
            payload["reasoning"] = {"effort": "low"}
            payload.setdefault("max_output_tokens", 6144)
        else:
            payload["reasoning_effort"] = "low"
            payload.setdefault("max_tokens", 6144)
        payload.setdefault("reasoning_budget", 1536)
        payload.setdefault("presence_penalty", 0.0)
    else:
        # Deep reasoning (maps to Qwen4 native `high` effort), still capped at 12K tokens to avoid infinite loops
        if is_responses:
            payload["reasoning"] = {"effort": "high"}
            payload.setdefault("max_output_tokens", 12288)
        else:
            payload["reasoning_effort"] = "high"
            payload.setdefault("max_tokens", 12288)
        payload.setdefault("reasoning_budget", 6144)
        payload.setdefault("presence_penalty", 0.0)


_IMAGE_PART_TYPES = {"image_url", "input_image", "image"}


def _strip_image_parts(content):
    """Replace image content parts with a text placeholder.

    Deployed models are text-only (no mmproj); clients like OpenCode resend
    session history containing images, and llama-server hard-fails the whole
    request ("image input is not supported"). Degrade to text instead.
    """
    if not isinstance(content, list):
        return content
    out = []
    for part in content:
        if isinstance(part, dict) and part.get("type") in _IMAGE_PART_TYPES:
            out.append({"type": "text", "text": "[图片已省略：当前部署为纯文本模型，不支持看图]"})
        else:
            out.append(part)
    return out


def normalize_responses_payload(payload: dict, speed_mode: str = "balanced") -> dict:
    """Normalize an OpenAI /v1/responses request payload for Qwen3.8 llama-server."""
    if not isinstance(payload, dict):
        return payload

    out = dict(payload)
    # OpenAI-hosted extras llama-server rejects (e.g. include:
    # ["reasoning.encrypted_content"] from Codex) — drop before forwarding.
    out.pop("include", None)
    out.pop("previous_response_id", None)
    _apply_speed_mode(out, speed_mode, is_responses=True)

    # 1. Filter unsupported OpenAI-hosted tool types while preserving standard function tools
    tools = out.get("tools")
    if isinstance(tools, list):
        clean_tools = []
        for t in tools:
            if not isinstance(t, dict):
                continue
            ttype = t.get("type")
            if ttype in _UNSUPPORTED_TOOL_TYPES:
                continue
            clean_tools.append(t)
        if clean_tools:
            out["tools"] = clean_tools
        else:
            out.pop("tools", None)

    # 2. Consolidate instructions + all developer/system input items & normalize item types
    inp = out.get("input")
    if not isinstance(inp, list):
        return out

    system_chunks: List[str] = []
    if isinstance(out.get("instructions"), str) and out["instructions"].strip():
        system_chunks.append(out["instructions"].strip())

    clean_input: List[Any] = []
    seen_non_system = False
    for raw_item in inp:
        if isinstance(raw_item, str):
            seen_non_system = True
            clean_input.append({
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": raw_item}],
            })
            continue
        if not isinstance(raw_item, dict):
            continue

        item = dict(raw_item)
        itype = item.get("type")
        role = item.get("role")

        # Infer missing type for message / function items to avoid HTTP 400 "Cannot determine type of 'item'"
        if not itype:
            if role:
                item["type"] = "message"
                itype = "message"
            elif "call_id" in item and "output" in item:
                item["type"] = "function_call_output"
                itype = "function_call_output"
            elif "call_id" in item and "name" in item:
                item["type"] = "function_call"
                itype = "function_call"
            else:
                continue

        # Merge ONLY leading developer/system messages into top-level `instructions`.
        # Keep mid-conversation developer/system messages in-place as `user` messages so
        # we NEVER mutate token position 0 and invalidate 40K+ tokens of KV prefix cache!
        if itype == "message" and role in ("system", "developer"):
            txt = _extract_text_from_content(item.get("content")).strip()
            if not txt:
                continue
            if not seen_non_system:
                system_chunks.append(txt)
                continue
            item["role"] = "user"
            item["content"] = [{"type": "input_text", "text": f"[Developer Context]\n{txt}"}]
            clean_input.append(item)
            continue

        # Drop opaque reasoning / item_reference blocks llama-server can't parse back as input
        if itype not in _SUPPORTED_RESPONSES_ITEM_TYPES:
            if itype == "reasoning":
                continue
            if role:
                item["type"] = "message"
            else:
                continue

        # Repair truncated / non-object JSON arguments on historical function_call items
        if itype == "function_call":
            item["arguments"] = _sanitize_tool_arguments(item.get("arguments"))
        elif itype == "function_call_output":
            if not isinstance(item.get("output"), str):
                item["output"] = _extract_text_from_content(item.get("output")) or json.dumps(
                    item.get("output"), ensure_ascii=False
                )

        if isinstance(item.get("content"), list):
            item["content"] = [
                ({"type": "input_text", "text": "[图片已省略：当前部署为纯文本模型，不支持看图]"}
                 if isinstance(part, dict) and part.get("type") in _IMAGE_PART_TYPES else part)
                for part in item["content"]
            ]
        seen_non_system = True
        clean_input.append(item)

    if system_chunks:
        out["instructions"] = "\n\n".join(system_chunks)

    if not clean_input:
        clean_input = [{
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "Continue."}],
        }]

    out["input"] = clean_input
    return out


def normalize_chat_payload(payload: dict, speed_mode: str = "balanced") -> dict:
    """Normalize an OpenAI /v1/chat/completions payload so only one leading system message exists."""
    if not isinstance(payload, dict):
        return payload
    messages = payload.get("messages")
    if not isinstance(messages, list):
        return payload

    out = dict(payload)
    _apply_speed_mode(out, speed_mode, is_responses=False)
    system_parts: List[str] = []
    other_messages: List[dict] = []
    seen_non_system = False

    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        if role in ("system", "developer"):
            txt = _extract_text_from_content(msg.get("content")).strip()
            if not txt:
                continue
            if not seen_non_system:
                system_parts.append(txt)
            else:
                other_messages.append({"role": "user", "content": f"[System Context]\n{txt}"})
        else:
            seen_non_system = True
            msg_copy = dict(msg)
            msg_copy["content"] = _strip_image_parts(msg_copy.get("content"))
            tool_calls = msg_copy.get("tool_calls")
            if isinstance(tool_calls, list):
                fixed_calls = []
                for tc in tool_calls:
                    if isinstance(tc, dict):
                        tc_copy = dict(tc)
                        fn = tc_copy.get("function")
                        if isinstance(fn, dict):
                            fn_copy = dict(fn)
                            fn_copy["arguments"] = _sanitize_tool_arguments(fn_copy.get("arguments"))
                            tc_copy["function"] = fn_copy
                        fixed_calls.append(tc_copy)
                msg_copy["tool_calls"] = fixed_calls
            other_messages.append(msg_copy)

    merged: List[dict] = []
    if system_parts:
        merged.append({"role": "system", "content": "\n\n".join(system_parts)})
    merged.extend(other_messages)
    out["messages"] = merged
    return out


def pick_ephemeral_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class LocalCodexProxy:
    """Threaded streaming HTTP proxy from local `listen_port` to either localhost or HTTPS upstream."""

    def __init__(
        self,
        listen_port: int,
        upstream_port: Optional[int] = None,
        upstream_url: Optional[str] = None,
        speed_mode: str = "balanced",
    ) -> None:
        if upstream_url:
            parsed = urlparse(upstream_url)
            self.upstream_scheme = parsed.scheme or "https"
            self.upstream_host = parsed.hostname or "127.0.0.1"
            self.upstream_port = parsed.port or (443 if self.upstream_scheme == "https" else 80)
            self.upstream_host_header = parsed.netloc or self.upstream_host
        elif upstream_port is not None:
            self.upstream_scheme = "http"
            self.upstream_host = "127.0.0.1"
            self.upstream_port = upstream_port
            self.upstream_host_header = f"127.0.0.1:{upstream_port}"
        else:
            raise ValueError("Either upstream_port or upstream_url must be provided.")

        self.listen_port = listen_port
        self.speed_mode = speed_mode if speed_mode in SPEED_MODES else "balanced"
        self._server: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def set_speed_mode(self, mode: str) -> None:
        if mode in SPEED_MODES:
            self.speed_mode = mode

    def start(self) -> None:
        proxy_self = self
        upstream_scheme = self.upstream_scheme
        upstream_host = self.upstream_host
        upstream_port = self.upstream_port
        upstream_host_header = self.upstream_host_header
        ssl_ctx = ssl.create_default_context() if upstream_scheme == "https" else None

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format: str, *args: Any) -> None:
                # Keep terminal UI clean
                return

            def _proxy(self) -> None:
                content_len = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(content_len) if content_len > 0 else b""

                # Rewrite JSON payloads for /v1/responses and /v1/chat/completions
                path_clean = self.path.split("?", 1)[0].rstrip("/")
                if self.command == "POST" and body:
                    ctype = (self.headers.get("Content-Type") or "").lower()
                    if "json" in ctype or body.lstrip().startswith(b"{"):
                        try:
                            parsed = json.loads(body.decode("utf-8"))
                            mode = proxy_self.speed_mode
                            if path_clean.endswith("/responses"):
                                parsed = normalize_responses_payload(parsed, speed_mode=mode)
                                body = json.dumps(parsed, ensure_ascii=False).encode("utf-8")
                            elif path_clean.endswith("/chat/completions"):
                                parsed = normalize_chat_payload(parsed, speed_mode=mode)
                                body = json.dumps(parsed, ensure_ascii=False).encode("utf-8")
                        except Exception:
                            pass

                fwd_headers = {}
                for k, v in self.headers.items():
                    kl = k.lower()
                    if kl in ("host", "content-length", "connection", "transfer-encoding", "accept-encoding"):
                        continue
                    fwd_headers[k] = v
                fwd_headers["Host"] = upstream_host_header
                fwd_headers["Connection"] = "close"
                if body:
                    fwd_headers["Content-Length"] = str(len(body))

                if upstream_scheme == "https":
                    conn: http.client.HTTPConnection = http.client.HTTPSConnection(
                        upstream_host, upstream_port, timeout=600, context=ssl_ctx
                    )
                else:
                    conn = http.client.HTTPConnection(upstream_host, upstream_port, timeout=600)
                try:
                    conn.request(self.command, self.path, body=body if body else None, headers=fwd_headers)
                    resp = conn.getresponse()

                    self.send_response(resp.status, resp.reason)
                    is_chunked = False
                    resp_ctype = ""
                    for hk, hv in resp.getheaders():
                        hkl = hk.lower()
                        if hkl == "content-type":
                            resp_ctype = hv.lower()
                        if hkl in ("connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers", "upgrade"):
                            continue
                        if hkl == "transfer-encoding" and "chunked" in hv.lower():
                            is_chunked = True
                            continue
                        self.send_header(hk, hv)

                    if is_chunked or "text/event-stream" in resp_ctype:
                        self.send_header("Transfer-Encoding", "chunked")
                        self.send_header("Cache-Control", "no-cache")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        while True:
                            chunk = resp.read1(4096) if hasattr(resp, "read1") else resp.read(4096)
                            if not chunk:
                                break
                            self.wfile.write(f"{len(chunk):x}\r\n".encode("ascii"))
                            self.wfile.write(chunk)
                            self.wfile.write(b"\r\n")
                            self.wfile.flush()
                        self.wfile.write(b"0\r\n\r\n")
                        self.wfile.flush()
                    else:
                        data = resp.read()
                        if "content-length" not in {k.lower() for k, _ in resp.getheaders()}:
                            self.send_header("Content-Length", str(len(data)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        if data:
                            self.wfile.write(data)
                            self.wfile.flush()
                except Exception as exc:
                    err_body = json.dumps({
                        "error": {
                            "message": f"QwenColab local proxy error: {exc}",
                            "type": "proxy_error",
                        }
                    }).encode("utf-8")
                    try:
                        self.send_response(502)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(err_body)))
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.wfile.write(err_body)
                        self.wfile.flush()
                    except Exception:
                        pass
                finally:
                    conn.close()

            def do_GET(self) -> None:
                self._proxy()

            def do_POST(self) -> None:
                self._proxy()

            def do_OPTIONS(self) -> None:
                self._proxy()

            def do_DELETE(self) -> None:
                self._proxy()

        class ReusableThreadingHTTPServer(ThreadingHTTPServer):
            allow_reuse_address = True
            daemon_threads = True

        self._server = ReusableThreadingHTTPServer(("127.0.0.1", self.listen_port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if self._server:
            try:
                self._server.shutdown()
                self._server.server_close()
            except Exception:
                pass
            self._server = None
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.0)
