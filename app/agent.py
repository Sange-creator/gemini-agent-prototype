"""The agent loop: model proposes tool calls -> we execute (or hold for human
approval) -> results go back to the model -> repeat until a final answer."""
from __future__ import annotations

import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any

from .providers import Conversation, ToolCall
from .tools import ToolRegistry


@dataclass
class PendingAction:
    id: str
    session_id: str
    tool: str
    args: dict[str, Any]
    status: str = "pending"  # pending | approved | rejected
    result: dict[str, Any] | None = None


@dataclass
class Session:
    id: str
    conversation: Conversation
    notes: list[str] = field(default_factory=list)  # staff updates to pass to the model next turn


class Agent:
    def __init__(self, provider, registry: ToolRegistry, system_prompt: str, max_steps: int = 6,
                 max_sessions: int = 500):
        self.provider = provider
        self.registry = registry
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.max_sessions = max_sessions
        self.sessions: OrderedDict[str, Session] = OrderedDict()
        self.pending: dict[str, PendingAction] = {}

    # ------------------------------------------------------------------ sessions
    def session(self, session_id: str | None) -> Session:
        if session_id and session_id in self.sessions:
            self.sessions.move_to_end(session_id)
            return self.sessions[session_id]
        sid = session_id or uuid.uuid4().hex
        conv = self.provider.new_conversation(self.system_prompt, self.registry.declarations())
        self.sessions[sid] = Session(id=sid, conversation=conv)
        while len(self.sessions) > self.max_sessions:
            self.sessions.popitem(last=False)
        return self.sessions[sid]

    # ------------------------------------------------------------------ main loop
    def run(self, session_id: str | None, user_text: str) -> dict[str, Any]:
        session = self.session(session_id)
        trace: list[dict[str, Any]] = []
        t0 = time.perf_counter()

        def log(kind: str, **data: Any) -> None:
            trace.append({"type": kind, "t_ms": round((time.perf_counter() - t0) * 1000), **data})

        message = user_text
        if session.notes:
            message = "\n".join(f"[Staff update] {n}" for n in session.notes) + "\n\n" + user_text
            session.notes.clear()
        log("user", text=user_text)

        turn = session.conversation.send_user(message)
        new_pending: list[dict[str, Any]] = []
        steps = 0
        while turn.calls and steps < self.max_steps:
            steps += 1
            results: list[tuple[ToolCall, dict[str, Any]]] = []
            for call in turn.calls:
                log("tool_call", step=steps, tool=call.name, args=call.args)
                tool = self.registry.get(call.name)
                if tool is not None and tool.requires_approval:
                    action = PendingAction(id="ACT-" + uuid.uuid4().hex[:6].upper(), session_id=session.id,
                                           tool=call.name, args=call.args)
                    self.pending[action.id] = action
                    result = {"status": "pending_approval", "action_id": action.id,
                              "message": "Request sent to hotel staff for approval. Not yet confirmed."}
                    new_pending.append(self._action_dict(action))
                    log("approval_required", step=steps, tool=call.name, action_id=action.id)
                else:
                    started = time.perf_counter()
                    result = self.registry.execute(call.name, call.args)
                    log("tool_result", step=steps, tool=call.name, result=result,
                        ok="error" not in result, ms=round((time.perf_counter() - started) * 1000))
                results.append((call, result))
            turn = session.conversation.send_tool_results(results)

        if turn.calls:  # step budget exhausted
            reply = "I needed too many steps for that request. Could you break it into smaller questions?"
            log("limit", max_steps=self.max_steps)
        else:
            reply = turn.text or ""
        log("final", text=reply, steps=steps)
        return {"session_id": session.id, "reply": reply, "trace": trace, "pending_actions": new_pending,
                "steps": steps, "latency_ms": round((time.perf_counter() - t0) * 1000)}

    # ------------------------------------------------------------------ human-in-the-loop
    def decide(self, action_id: str, approve: bool) -> dict[str, Any]:
        action = self.pending.get(action_id)
        if action is None:
            raise KeyError(action_id)
        if action.status != "pending":
            return self._action_dict(action)
        if approve:
            action.result = self.registry.execute(action.tool, action.args)
            action.status = "approved" if "error" not in action.result else "failed"
        else:
            action.result = {"status": "rejected"}
            action.status = "rejected"
        session = self.sessions.get(action.session_id)
        if session is not None:
            session.notes.append(f"Action {action.id} ({action.tool}) was {action.status}. Result: {action.result}")
        return self._action_dict(action)

    @staticmethod
    def _action_dict(a: PendingAction) -> dict[str, Any]:
        return {"id": a.id, "tool": a.tool, "args": a.args, "status": a.status, "result": a.result}
