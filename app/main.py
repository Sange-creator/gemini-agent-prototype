"""FastAPI app: serves the demo UI and the agent API."""
from __future__ import annotations

from datetime import date
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .agent import Agent
from .config import load_settings
from .providers import DemoProvider, GeminiProvider
from .scenario_hotel import SYSTEM_PROMPT, HotelStore, build_registry

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class ChatIn(BaseModel):
    message: str = Field(min_length=1)
    session_id: str | None = None


class DecisionIn(BaseModel):
    approve: bool


def create_app(provider=None, store: HotelStore | None = None) -> FastAPI:
    settings = load_settings()
    store = store or HotelStore()
    if provider is None:
        provider = (GeminiProvider(settings.gemini_api_key, settings.gemini_model)
                    if settings.use_gemini else DemoProvider(today=store.today))
    registry = build_registry(store)
    agent = Agent(provider, registry, SYSTEM_PROMPT.format(today=date.today().isoformat()),
                  max_steps=settings.max_agent_steps)

    app = FastAPI(title="Gemini Agent Prototype", version="1.0.0")
    app.state.agent, app.state.store = agent, store

    @app.get("/api/health")
    def health():
        return {"status": "ok", "mode": provider.label,
                "model": settings.gemini_model if provider.label == "gemini" else "rule-based demo planner",
                "tools": [t.name for t in registry.tools.values()]}

    @app.post("/api/chat")
    def chat(body: ChatIn):
        if len(body.message) > settings.max_message_chars:
            raise HTTPException(413, f"Message too long (max {settings.max_message_chars} characters).")
        try:
            return agent.run(body.session_id, body.message.strip())
        except Exception as exc:  # surface model/API failures cleanly to the UI
            raise HTTPException(502, f"Agent error: {type(exc).__name__}: {exc}") from exc

    @app.get("/api/actions")
    def actions():
        return [agent._action_dict(a) for a in agent.pending.values()]

    @app.post("/api/actions/{action_id}")
    def decide(action_id: str, body: DecisionIn):
        try:
            return agent.decide(action_id, body.approve)
        except KeyError:
            raise HTTPException(404, "Unknown action")

    @app.get("/api/state")
    def state():
        return {"bookings": store.bookings, "tickets": store.tickets}

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/")
    def index():
        return FileResponse(STATIC_DIR / "index.html")

    return app


app = create_app()
