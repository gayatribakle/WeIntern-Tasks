"""Multi-provider LLM client for general-purpose multi-turn conversation."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import requests
from dotenv import find_dotenv, load_dotenv

DEFAULT_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-sonnet-latest",
}

OPENAI_COMPAT_PRESETS: dict[str, tuple[str, str]] = {
    "ollama": ("http://localhost:11434/v1", "llama3.2"),
    "groq": ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    "openrouter": ("https://openrouter.ai/api/v1", "openai/gpt-4o-mini"),
    "together": ("https://api.together.xyz/v1", "meta-llama/Llama-3.3-70B-Instruct-Turbo"),
    "mistral": ("https://api.mistral.ai/v1", "mistral-small-latest"),
}


def load_env_files(base_dir: str | Path | None = None) -> list[Path]:
    """Load .env files from ENV_FILE, project root, parent folders, config/, or CWD."""
    loaded: list[Path] = []
    candidates: list[Path] = []

    custom_env = os.getenv("ENV_FILE")
    if custom_env:
        candidates.append(Path(custom_env).expanduser())

    root = Path(base_dir).resolve() if base_dir else Path(__file__).resolve().parent.parent
    candidates.extend(
        [
            root / ".env",
            root / "config" / ".env",
            root.parent / ".env",
            root.parent.parent / ".env",
            Path.cwd() / ".env",
        ]
    )

    discovered = find_dotenv(usecwd=True)
    if discovered:
        candidates.append(Path(discovered))

    seen: set[Path] = set()
    for path in candidates:
        try:
            resolved = path.resolve()
        except OSError:
            continue
        if resolved in seen or not resolved.is_file():
            continue
        seen.add(resolved)
        load_dotenv(resolved, override=False)
        loaded.append(resolved)

    return loaded


@dataclass
class LLMConfig:
    """Active language model provider configuration."""

    provider: str = "gemini"
    model: str = "gemini-2.5-flash"
    api_key: str | None = None
    base_url: str | None = None


@dataclass
class LLMReply:
    """Structured response returned by an LLM backend."""

    text: str
    provider: str
    model: str


class LLMClient:
    """Manages provider credentials and generates general-purpose multi-turn replies."""

    def __init__(self, base_dir: str | Path | None = None) -> None:
        load_env_files(base_dir=base_dir)
        self.config = self._detect_initial_config()
        self.last_error: str | None = None

    @staticmethod
    def _detect_initial_config() -> LLMConfig:
        explicit = (os.getenv("LLM_PROVIDER") or "").strip().lower()
        generic_key = os.getenv("LLM_API_KEY")
        generic_model = os.getenv("LLM_MODEL")
        generic_base = os.getenv("LLM_BASE_URL")

        # Handle OpenAI-compatible aliases (ollama, groq, openrouter, together, mistral)
        if explicit in OPENAI_COMPAT_PRESETS:
            preset_url, preset_model = OPENAI_COMPAT_PRESETS[explicit]
            env_key_map = {
                "groq": os.getenv("GROQ_API_KEY"),
                "openrouter": os.getenv("OPENROUTER_API_KEY"),
                "together": os.getenv("TOGETHER_API_KEY"),
                "mistral": os.getenv("MISTRAL_API_KEY"),
                "ollama": None,
            }
            return LLMConfig(
                provider="openai",
                model=generic_model or os.getenv("OPENAI_MODEL") or preset_model,
                api_key=generic_key or env_key_map.get(explicit) or os.getenv("OPENAI_API_KEY"),
                base_url=generic_base or os.getenv("OPENAI_BASE_URL") or preset_url,
            )

        if explicit == "none":
            return LLMConfig(provider="none", model="", api_key=None)

        if explicit == "gemini":
            return LLMConfig(
                provider="gemini",
                model=generic_model or os.getenv("GEMINI_MODEL", DEFAULT_MODELS["gemini"]),
                api_key=generic_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
            )

        if explicit == "openai":
            return LLMConfig(
                provider="openai",
                model=generic_model or os.getenv("OPENAI_MODEL", DEFAULT_MODELS["openai"]),
                api_key=generic_key or os.getenv("OPENAI_API_KEY"),
                base_url=generic_base or os.getenv("OPENAI_BASE_URL") or None,
            )

        if explicit == "anthropic":
            return LLMConfig(
                provider="anthropic",
                model=generic_model or os.getenv("ANTHROPIC_MODEL", DEFAULT_MODELS["anthropic"]),
                api_key=generic_key or os.getenv("ANTHROPIC_API_KEY"),
            )

        # Auto-detect when LLM_PROVIDER is not explicitly specified
        gemini_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if gemini_key:
            return LLMConfig(
                provider="gemini",
                model=generic_model or os.getenv("GEMINI_MODEL", DEFAULT_MODELS["gemini"]),
                api_key=gemini_key,
            )

        openai_key = os.getenv("OPENAI_API_KEY")
        openai_base = generic_base or os.getenv("OPENAI_BASE_URL") or None
        if openai_key or openai_base:
            return LLMConfig(
                provider="openai",
                model=generic_model or os.getenv("OPENAI_MODEL", DEFAULT_MODELS["openai"]),
                api_key=openai_key or generic_key,
                base_url=openai_base,
            )

        if os.getenv("GROQ_API_KEY"):
            preset_url, preset_model = OPENAI_COMPAT_PRESETS["groq"]
            return LLMConfig(
                provider="openai",
                model=generic_model or preset_model,
                api_key=os.getenv("GROQ_API_KEY"),
                base_url=generic_base or preset_url,
            )

        if os.getenv("OPENROUTER_API_KEY"):
            preset_url, preset_model = OPENAI_COMPAT_PRESETS["openrouter"]
            return LLMConfig(
                provider="openai",
                model=generic_model or preset_model,
                api_key=os.getenv("OPENROUTER_API_KEY"),
                base_url=generic_base or preset_url,
            )

        if os.getenv("ANTHROPIC_API_KEY"):
            return LLMConfig(
                provider="anthropic",
                model=generic_model or os.getenv("ANTHROPIC_MODEL", DEFAULT_MODELS["anthropic"]),
                api_key=os.getenv("ANTHROPIC_API_KEY"),
            )

        if generic_key:
            return LLMConfig(
                provider="openai" if generic_base else "gemini",
                model=generic_model or (DEFAULT_MODELS["openai"] if generic_base else DEFAULT_MODELS["gemini"]),
                api_key=generic_key,
                base_url=generic_base,
            )

        return LLMConfig(provider="gemini", model=DEFAULT_MODELS["gemini"], api_key=None)

    @property
    def is_ready(self) -> bool:
        """Return True if an LLM backend is configured (API key or local OpenAI-compatible URL)."""
        if self.config.provider == "openai" and self.config.base_url:
            return True
        return bool(self.config.api_key)

    def configure(
        self,
        provider: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> dict[str, Any]:
        """Update provider, model, base URL, or API key at runtime."""
        if provider is not None:
            normalized = provider.strip().lower()
            if normalized in OPENAI_COMPAT_PRESETS:
                preset_url, preset_model = OPENAI_COMPAT_PRESETS[normalized]
                self.config.provider = "openai"
                self.config.model = model.strip() if (model and model.strip()) else preset_model
                self.config.base_url = base_url.strip() if (base_url and base_url.strip()) else preset_url
                if api_key is not None:
                    self.config.api_key = api_key.strip() or None
                self.last_error = None
                return self.status()

            if normalized not in {"gemini", "openai", "anthropic", "none"}:
                raise ValueError(f"Unsupported LLM provider: {provider}")
            if normalized != self.config.provider:
                self.config.provider = normalized
                if not model and normalized in DEFAULT_MODELS:
                    self.config.model = DEFAULT_MODELS[normalized]
                if api_key is None:
                    env_map = {
                        "gemini": os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
                        "openai": os.getenv("OPENAI_API_KEY"),
                        "anthropic": os.getenv("ANTHROPIC_API_KEY"),
                    }
                    self.config.api_key = env_map.get(normalized)

        if model is not None and model.strip():
            self.config.model = model.strip()
        if api_key is not None:
            self.config.api_key = api_key.strip() or None
        if base_url is not None:
            self.config.base_url = base_url.strip() or None

        self.last_error = None
        return self.status()

    def status(self) -> dict[str, Any]:
        """Return safe status metadata without exposing secret keys."""
        return {
            "provider": self.config.provider,
            "model": self.config.model,
            "has_api_key": bool(self.config.api_key),
            "base_url": self.config.base_url or "",
            "ready": self.is_ready,
            "last_error": self.last_error,
        }

    def generate_reply(
        self,
        user_message: str,
        history: list[dict[str, str]],
        entities: dict[str, Any],
        active_context: str | None,
    ) -> LLMReply | None:
        """Generate a helpful, context-aware general response using the configured LLM."""
        if not self.is_ready or self.config.provider == "none":
            return None

        system_prompt = self._build_system_prompt(entities=entities, active_context=active_context)

        try:
            self.last_error = None
            if self.config.provider == "gemini":
                raw_text = self._call_gemini(system_prompt, history, user_message)
            elif self.config.provider == "openai":
                raw_text = self._call_openai_compatible(system_prompt, history, user_message)
            elif self.config.provider == "anthropic":
                raw_text = self._call_anthropic(system_prompt, history, user_message)
            else:
                return None
        except Exception as exc:
            self.last_error = str(exc)
            return None

        if not raw_text:
            return None

        return LLMReply(
            text=raw_text.strip(),
            provider=self.config.provider,
            model=self.config.model,
        )

    @staticmethod
    def _build_system_prompt(entities: dict[str, Any], active_context: str | None) -> str:
        user_name = entities.get("user_name")
        personalization = f"The user's name is {user_name}." if user_name else "User name is not set."
        return (
            "You are Nova, a friendly, clear, general-purpose AI conversational assistant.\n"
            "Instructions:\n"
            "- Answer questions accurately and concisely across any topic (general knowledge, coding, "
            "math, writing, science, productivity, study help, or casual conversation).\n"
            "- Maintain context across turns using the conversation history.\n"
            "- If you do not know a real-time or external fact, say so honestly instead of guessing.\n"
            f"- Context state: active_topic={active_context or 'general'}. {personalization}"
        )

    def _call_gemini(
        self,
        system_prompt: str,
        history: list[dict[str, str]],
        user_message: str,
    ) -> str:
        from google import genai  # type: ignore
        from google.genai import types  # type: ignore

        client = genai.Client(api_key=self.config.api_key)
        transcript_lines = []
        for msg in history[-8:]:
            role_label = "User" if msg["role"] == "user" else "Assistant"
            transcript_lines.append(f"{role_label}: {msg['content']}")
        transcript_lines.append(f"User: {user_message}")

        response = client.models.generate_content(
            model=self.config.model,
            contents="\n".join(transcript_lines),
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.5,
                max_output_tokens=600,
            ),
        )
        return getattr(response, "text", "") or ""

    def _call_openai_compatible(
        self,
        system_prompt: str,
        history: list[dict[str, str]],
        user_message: str,
    ) -> str:
        base = (self.config.base_url or "https://api.openai.com/v1").rstrip("/")
        url = f"{base}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        messages = [{"role": "system", "content": system_prompt}]
        for msg in history[-8:]:
            messages.append({"role": msg["role"], "content": msg["content"]})
        messages.append({"role": "user", "content": user_message})

        resp = requests.post(
            url,
            headers=headers,
            json={
                "model": self.config.model,
                "messages": messages,
                "temperature": 0.5,
                "max_tokens": 600,
            },
            timeout=25,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"]

    def _call_anthropic(
        self,
        system_prompt: str,
        history: list[dict[str, str]],
        user_message: str,
    ) -> str:
        import anthropic  # type: ignore

        client = anthropic.Anthropic(api_key=self.config.api_key)
        messages = []
        for msg in history[-8:]:
            messages.append({"role": msg["role"], "content": msg["content"]})
        messages.append({"role": "user", "content": user_message})

        resp = client.messages.create(
            model=self.config.model,
            system=system_prompt,
            max_tokens=600,
            temperature=0.5,
            messages=messages,
        )
        parts = [block.text for block in resp.content if getattr(block, "type", "") == "text"]
        return "\n".join(parts)
