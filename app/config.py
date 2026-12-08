"""Runtime configuration, read from environment variables."""
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    gemini_api_key: str | None
    gemini_model: str
    max_agent_steps: int
    max_message_chars: int
    force_demo_mode: bool

    @property
    def use_gemini(self) -> bool:
        return bool(self.gemini_api_key) and not self.force_demo_mode


def load_settings() -> Settings:
    return Settings(
        gemini_api_key=os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-3.8-flash"),
        max_agent_steps=int(os.getenv("MAX_AGENT_STEPS", "6")),
        max_message_chars=int(os.getenv("MAX_MESSAGE_CHARS", "2000")),
        force_demo_mode=os.getenv("DEMO_MODE", "").lower() in {"1", "true", "yes"},
    )
