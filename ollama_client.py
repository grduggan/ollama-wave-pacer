#!/usr/bin/env python3
"""Zero-dependency stdlib Ollama client with wave-paced budget enforcement.

Import this module using only Python's standard library
(`urllib.request`, `json`) without external dependencies. Every network call
fails closed/safely when the local Ollama daemon is offline or slow.

Includes a thread-safe, cross-factory `WavePacer` persisted to
`ollama_wave_ledger.json` (or `OLLAMA_WAVE_LEDGER`) with automatic rolling-window reset.
"""

from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import re
import threading
import time
from typing import Any
import urllib.error
import urllib.request

DEFAULT_KEEP_ALIVE = os.environ.get("OLLAMA_KEEP_ALIVE", "15m")
PREFERRED_MODELS: tuple[str, ...] = (
    "qwen2.5:7b-instruct",
    "qwen2.5:3b-instruct",
)

DEFAULT_LEDGER_PATH = Path(
    os.environ.get("OLLAMA_WAVE_LEDGER") or (Path.cwd() / "ollama_wave_ledger.json")
)

DEFAULT_MAX_PROMPT_CHARS = 1200
DEFAULT_MAX_NUM_PREDICT = 200
DEFAULT_WAVE_WINDOW_S = 900.0  # 15m rolling wave window

DEFAULT_WAVE_LIMITS: dict[str, float | int] = {
    "max_uncached_calls": 8,
    "max_prompt_tokens": 4500,
    "max_completion_tokens": 1600,
    "max_wave_llm_seconds": 45.0,
    "window_seconds": DEFAULT_WAVE_WINDOW_S,
}


def _infer_factory(explicit: str | None = None) -> str:
    if explicit and explicit.strip():
        return explicit.strip()
    env_factory = os.environ.get("LUMI_FACTORY", "").strip()
    if env_factory:
        return env_factory
    try:
        parts = Path.cwd().resolve().parts
        if "FACTORIES" in parts:
            idx = parts.index("FACTORIES")
            if idx + 1 < len(parts):
                return parts[idx + 1]
    except OSError:
        pass
    return "core"


class WavePacer:
    """Thread-safe, multi-process-safe global wave call & token pacer."""

    def __init__(
        self,
        ledger_path: Path | str | None = None,
        *,
        max_uncached_calls: int = int(DEFAULT_WAVE_LIMITS["max_uncached_calls"]),
        max_prompt_tokens: int = int(DEFAULT_WAVE_LIMITS["max_prompt_tokens"]),
        max_completion_tokens: int = int(DEFAULT_WAVE_LIMITS["max_completion_tokens"]),
        max_wave_llm_seconds: float = float(DEFAULT_WAVE_LIMITS["max_wave_llm_seconds"]),
        window_seconds: float = float(DEFAULT_WAVE_LIMITS["window_seconds"]),
    ) -> None:
        self.ledger_path = Path(ledger_path) if ledger_path else DEFAULT_LEDGER_PATH
        self.max_uncached_calls = int(max_uncached_calls)
        self.max_prompt_tokens = int(max_prompt_tokens)
        self.max_completion_tokens = int(max_completion_tokens)
        self.max_wave_llm_seconds = float(max_wave_llm_seconds)
        self.window_seconds = float(window_seconds)
        self._lock = threading.Lock()

    def _fresh_state(self, now: float) -> dict[str, Any]:
        return {
            "schema_version": "1.0",
            "window_start": now,
            "window_seconds": self.window_seconds,
            "limits": {
                "max_uncached_calls": self.max_uncached_calls,
                "max_prompt_tokens": self.max_prompt_tokens,
                "max_completion_tokens": self.max_completion_tokens,
                "max_wave_llm_seconds": self.max_wave_llm_seconds,
            },
            "uncached_calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "llm_seconds": 0.0,
            "cache_hits": 0,
            "throttled_calls": 0,
            "by_factory": {},
            "recent_calls": [],
        }

    def _load_or_reset(self, now: float) -> dict[str, Any]:
        if not self.ledger_path.is_file():
            return self._fresh_state(now)
        try:
            data = json.loads(self.ledger_path.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                return self._fresh_state(now)
            window_start = float(data.get("window_start", 0.0))
            if now - window_start >= self.window_seconds or window_start > now + 60.0:
                return self._fresh_state(now)
            return data
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            return self._fresh_state(now)

    def _write_atomic(self, state: dict[str, Any]) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self.ledger_path.with_suffix(f".tmp.{os.getpid()}.{threading.get_ident()}")
        tmp_path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, self.ledger_path)

    def _with_file_lock(self, fn: Any) -> Any:
        with self._lock:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            lock_path = self.ledger_path.with_suffix(".lock")
            with lock_path.open("a+", encoding="utf-8") as lock_fh:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
                try:
                    return fn()
                finally:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def snapshot(self) -> dict[str, Any]:
        def _op() -> dict[str, Any]:
            now = time.time()
            return self._load_or_reset(now)

        return self._with_file_lock(_op)

    def allow_call(self, factory: str | None = None) -> tuple[bool, str | None]:
        """Check whether the global wave budget permits another uncached call."""
        fac = _infer_factory(factory)

        def _op() -> tuple[bool, str | None]:
            now = time.time()
            state = self._load_or_reset(now)
            reason: str | None = None
            if int(state.get("uncached_calls", 0)) >= self.max_uncached_calls:
                reason = "max_uncached_calls"
            elif int(state.get("prompt_tokens", 0)) >= self.max_prompt_tokens:
                reason = "max_prompt_tokens"
            elif int(state.get("completion_tokens", 0)) >= self.max_completion_tokens:
                reason = "max_completion_tokens"
            elif float(state.get("llm_seconds", 0.0)) >= self.max_wave_llm_seconds:
                reason = "max_wave_llm_seconds"

            if reason is not None:
                state["throttled_calls"] = int(state.get("throttled_calls", 0)) + 1
                by_fac = state.setdefault("by_factory", {})
                fac_entry = by_fac.setdefault(
                    fac,
                    {
                        "uncached_calls": 0,
                        "prompt_eval_count": 0,
                        "eval_count": 0,
                        "cache_hits": 0,
                        "elapsed_ms": 0.0,
                        "throttled_calls": 0,
                    },
                )
                fac_entry["throttled_calls"] = int(fac_entry.get("throttled_calls", 0)) + 1
                self._write_atomic(state)
                return False, reason
            return True, None

        return self._with_file_lock(_op)

    def record_call(
        self,
        *,
        factory: str | None = None,
        model: str = "",
        prompt_eval_count: int = 0,
        eval_count: int = 0,
        cache_hits: int = 0,
        elapsed_ms: float = 0.0,
        ok: bool = True,
    ) -> dict[str, Any]:
        """Record an uncached call (or cache hit) to the shared wave ledger."""
        fac = _infer_factory(factory)

        def _op() -> dict[str, Any]:
            now = time.time()
            state = self._load_or_reset(now)
            p_tok = max(0, int(prompt_eval_count))
            c_tok = max(0, int(eval_count))
            hits = max(0, int(cache_hits))
            ms = max(0.0, float(elapsed_ms))

            if hits == 0:
                state["uncached_calls"] = int(state.get("uncached_calls", 0)) + 1
                state["prompt_tokens"] = int(state.get("prompt_tokens", 0)) + p_tok
                state["completion_tokens"] = int(state.get("completion_tokens", 0)) + c_tok
                state["llm_seconds"] = round(float(state.get("llm_seconds", 0.0)) + (ms / 1000.0), 4)
            else:
                state["cache_hits"] = int(state.get("cache_hits", 0)) + hits

            by_fac = state.setdefault("by_factory", {})
            fac_entry = by_fac.setdefault(
                fac,
                {
                    "uncached_calls": 0,
                    "prompt_eval_count": 0,
                    "eval_count": 0,
                    "cache_hits": 0,
                    "elapsed_ms": 0.0,
                    "throttled_calls": 0,
                },
            )
            if hits == 0:
                fac_entry["uncached_calls"] = int(fac_entry.get("uncached_calls", 0)) + 1
                fac_entry["prompt_eval_count"] = int(fac_entry.get("prompt_eval_count", 0)) + p_tok
                fac_entry["eval_count"] = int(fac_entry.get("eval_count", 0)) + c_tok
                fac_entry["elapsed_ms"] = round(float(fac_entry.get("elapsed_ms", 0.0)) + ms, 2)
            else:
                fac_entry["cache_hits"] = int(fac_entry.get("cache_hits", 0)) + hits

            recent = state.setdefault("recent_calls", [])
            recent.append(
                {
                    "ts": round(now, 3),
                    "factory": fac,
                    "model": model,
                    "prompt_eval_count": p_tok,
                    "eval_count": c_tok,
                    "cache_hits": hits,
                    "elapsed_ms": round(ms, 2),
                    "ok": bool(ok),
                }
            )
            if len(recent) > 25:
                state["recent_calls"] = recent[-25:]

            self._write_atomic(state)
            return state

        return self._with_file_lock(_op)


_GLOBAL_PACER: WavePacer | None = None
_PACER_INIT_LOCK = threading.Lock()


def get_wave_pacer() -> WavePacer:
    global _GLOBAL_PACER
    with _PACER_INIT_LOCK:
        if _GLOBAL_PACER is None:
            _GLOBAL_PACER = WavePacer()
        return _GLOBAL_PACER


def _normalize_host(host: str | None = None) -> str:
    raw = (host or os.environ.get("OLLAMA_HOST") or "http://127.0.0.1:11434").strip()
    if not raw.startswith(("http://", "https://")):
        raw = f"http://{raw}"
    return raw.rstrip("/")


def _http_json(
    url: str,
    *,
    payload: dict[str, Any] | None = None,
    timeout_s: float = 15.0,
) -> dict[str, Any] | None:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=max(0.5, float(timeout_s))) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else None
    except (OSError, urllib.error.URLError, urllib.error.HTTPError, TimeoutError, json.JSONDecodeError, ValueError):
        return None


def _strip_json_fences(text: str) -> str:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\s*```$", "", s)
    return s.strip()


def list_models(host: str | None = None, timeout_s: float = 2.0) -> list[str]:
    """Return installed Ollama model names, or [] if daemon is unreachable."""
    base = _normalize_host(host)
    data = _http_json(f"{base}/api/tags", timeout_s=timeout_s)
    if not data:
        return []
    models = data.get("models")
    if not isinstance(models, list):
        return []
    out: list[str] = []
    for item in models:
        if isinstance(item, dict) and item.get("name"):
            out.append(str(item["name"]).strip())
    return out


def resolve_model(
    preferred: str | None = None,
    *,
    host: str | None = None,
    timeout_s: float = 2.0,
) -> str | None:
    """Resolve the best available installed model on the local Ollama daemon."""
    installed = list_models(host=host, timeout_s=timeout_s)
    if not installed:
        return None
    if preferred and preferred in installed:
        return preferred
    for cand in PREFERRED_MODELS:
        if cand in installed:
            return cand
    for name in installed:
        if name.startswith("qwen2.5"):
            return name
    return installed[0]


def health_check(host: str | None = None, timeout_s: float = 2.0) -> dict[str, Any]:
    """Check local Ollama daemon availability and installed models."""
    base = _normalize_host(host)
    models = list_models(host=base, timeout_s=timeout_s)
    if not models:
        data = _http_json(f"{base}/api/tags", timeout_s=timeout_s)
        if data is None:
            return {
                "ok": False,
                "host": base,
                "models": [],
                "default_model": None,
                "error": "unreachable",
            }
        return {
            "ok": True,
            "host": base,
            "models": [],
            "default_model": None,
            "error": None,
        }
    default_model = resolve_model(host=base, timeout_s=timeout_s)
    return {
        "ok": True,
        "host": base,
        "models": models,
        "default_model": default_model,
        "error": None,
    }


def _apply_prompt_ceiling(
    prompt: str,
    schema_hint: str | dict[str, Any] | None,
    *,
    max_prompt_chars: int,
    override_limits: bool,
) -> str:
    clean_prompt = prompt.strip()
    if not schema_hint:
        if not override_limits and len(clean_prompt) > max_prompt_chars:
            return clean_prompt[:max_prompt_chars]
        return clean_prompt

    hint_str = (
        json.dumps(schema_hint, indent=2)
        if isinstance(schema_hint, dict)
        else str(schema_hint).strip()
    )
    suffix = f"\n\nRespond ONLY with valid JSON matching this schema:\n{hint_str}"
    full_prompt = f"{clean_prompt}{suffix}"
    if override_limits or len(full_prompt) <= max_prompt_chars:
        return full_prompt

    budget_for_prompt = max_prompt_chars - len(suffix)
    if budget_for_prompt > 40:
        return f"{clean_prompt[:budget_for_prompt]}{suffix}"
    return full_prompt[:max_prompt_chars]


def generate_json(
    prompt: str,
    schema_hint: str | dict[str, Any] | None = None,
    *,
    model: str | None = None,
    system: str | None = None,
    timeout_s: float = 15.0,
    keep_alive: str = DEFAULT_KEEP_ALIVE,
    host: str | None = None,
    num_ctx: int = 2048,
    num_predict: int = DEFAULT_MAX_NUM_PREDICT,
    temperature: float = 0.1,
    max_prompt_chars: int = DEFAULT_MAX_PROMPT_CHARS,
    override_limits: bool = False,
    enforce_pacer: bool = True,
    pacer: WavePacer | None = None,
    factory: str | None = None,
) -> dict[str, Any] | None:
    """Generate a structured JSON object via Ollama, returning None on any failure or budget cap."""
    active_pacer = pacer or get_wave_pacer()
    fac = _infer_factory(factory)
    if enforce_pacer:
        allowed, _ = active_pacer.allow_call(factory=fac)
        if not allowed:
            return None

    base = _normalize_host(host)
    chosen_model = model or resolve_model(host=base, timeout_s=min(2.0, timeout_s))
    if not chosen_model:
        return None

    full_prompt = _apply_prompt_ceiling(
        prompt,
        schema_hint,
        max_prompt_chars=max_prompt_chars,
        override_limits=override_limits,
    )
    effective_num_predict = int(num_predict) if override_limits else min(int(num_predict), DEFAULT_MAX_NUM_PREDICT)

    payload: dict[str, Any] = {
        "model": chosen_model,
        "prompt": full_prompt,
        "stream": False,
        "format": "json",
        "keep_alive": keep_alive,
        "options": {
            "num_ctx": int(num_ctx),
            "num_predict": effective_num_predict,
            "temperature": float(temperature),
        },
    }
    if system:
        payload["system"] = system.strip()

    t0 = time.monotonic()
    resp = _http_json(f"{base}/api/generate", payload=payload, timeout_s=timeout_s)
    elapsed_ms = (time.monotonic() - t0) * 1000.0

    if not resp:
        active_pacer.record_call(
            factory=fac,
            model=chosen_model,
            prompt_eval_count=0,
            eval_count=0,
            cache_hits=0,
            elapsed_ms=elapsed_ms,
            ok=False,
        )
        return None

    prompt_eval_count = int(resp.get("prompt_eval_count") or 0)
    eval_count = int(resp.get("eval_count") or 0)
    raw_text = str(resp.get("response") or "").strip()
    if not raw_text:
        active_pacer.record_call(
            factory=fac,
            model=chosen_model,
            prompt_eval_count=prompt_eval_count,
            eval_count=eval_count,
            cache_hits=0,
            elapsed_ms=elapsed_ms,
            ok=False,
        )
        return None

    try:
        parsed = json.loads(_strip_json_fences(raw_text))
        ok = isinstance(parsed, dict)
        active_pacer.record_call(
            factory=fac,
            model=chosen_model,
            prompt_eval_count=prompt_eval_count,
            eval_count=eval_count,
            cache_hits=0,
            elapsed_ms=elapsed_ms,
            ok=ok,
        )
        return parsed if ok else None
    except (json.JSONDecodeError, ValueError):
        active_pacer.record_call(
            factory=fac,
            model=chosen_model,
            prompt_eval_count=prompt_eval_count,
            eval_count=eval_count,
            cache_hits=0,
            elapsed_ms=elapsed_ms,
            ok=False,
        )
        return None


class OllamaClient:
    """Convenience object-oriented wrapper around the stdlib Ollama functions."""

    def __init__(
        self,
        *,
        host: str | None = None,
        model: str | None = None,
        keep_alive: str = DEFAULT_KEEP_ALIVE,
        factory: str | None = None,
    ) -> None:
        self.host = _normalize_host(host)
        self.model = model
        self.keep_alive = keep_alive
        self.factory = factory

    def health_check(self, timeout_s: float = 2.0) -> dict[str, Any]:
        return health_check(host=self.host, timeout_s=timeout_s)

    def resolve_model(self, timeout_s: float = 2.0) -> str | None:
        return resolve_model(preferred=self.model, host=self.host, timeout_s=timeout_s)

    def generate_json(
        self,
        prompt: str,
        schema_hint: str | dict[str, Any] | None = None,
        *,
        system: str | None = None,
        timeout_s: float = 15.0,
        num_ctx: int = 2048,
        num_predict: int = DEFAULT_MAX_NUM_PREDICT,
        override_limits: bool = False,
    ) -> dict[str, Any] | None:
        return generate_json(
            prompt,
            schema_hint,
            model=self.model,
            system=system,
            timeout_s=timeout_s,
            keep_alive=self.keep_alive,
            host=self.host,
            num_ctx=num_ctx,
            num_predict=num_predict,
            override_limits=override_limits,
            factory=self.factory,
        )
