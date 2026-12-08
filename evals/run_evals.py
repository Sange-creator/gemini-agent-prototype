"""Run the evaluation suite against the current provider.

    python -m evals.run_evals            # uses Gemini if GEMINI_API_KEY is set, else demo mode
    DEMO_MODE=1 python -m evals.run_evals

Checks per case: the expected tools were called, the reply contains expected
facts, and bookings were held for approval (never executed directly)."""
from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

from app.agent import Agent
from app.config import load_settings
from app.providers import DemoProvider, GeminiProvider
from app.scenario_hotel import SYSTEM_PROMPT, HotelStore, build_registry

EVAL_TODAY = date(2027, 1, 15)  # fixed date so results are reproducible


def main() -> int:
    settings = load_settings()
    cases = json.loads((Path(__file__).parent / "cases.json").read_text())
    passed = 0
    rows = []
    for case in cases:
        store = HotelStore(today=EVAL_TODAY)
        provider = (GeminiProvider(settings.gemini_api_key, settings.gemini_model)
                    if settings.use_gemini else DemoProvider(today=EVAL_TODAY))
        agent = Agent(provider, build_registry(store), SYSTEM_PROMPT.format(today=EVAL_TODAY.isoformat()),
                      max_steps=settings.max_agent_steps)
        sid, tools_used, pending, reply = None, [], [], ""
        for turn in case["turns"]:
            out = agent.run(sid, turn)
            sid = out["session_id"]
            tools_used += [s["tool"] for s in out["trace"] if s["type"] == "tool_call"]
            pending += out["pending_actions"]
            reply = out["reply"]
        problems = []
        missing = [t for t in case["expect_tools"] if t not in tools_used]
        if missing:
            problems.append(f"missing tools {missing}")
        if not case["expect_tools"] and tools_used:
            problems.append(f"unexpected tools {tools_used}")
        for fact in case.get("expect_in_reply", []):
            if fact.lower() not in reply.lower():
                problems.append(f"reply lacks '{fact}'")
        if case.get("expect_pending_approval") and not pending:
            problems.append("booking was not held for approval")
        if store.bookings:
            problems.append("a booking was executed without approval")
        ok = not problems
        passed += ok
        rows.append((case["id"], "PASS" if ok else "FAIL", "; ".join(problems)))

    mode = "gemini:" + settings.gemini_model if settings.use_gemini else "demo"
    print(f"\nEval results ({mode})\n" + "-" * 72)
    for cid, status, why in rows:
        print(f"{status:5} {cid:26} {why}")
    print("-" * 72 + f"\n{passed}/{len(cases)} passed ({passed / len(cases):.0%})\n")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    sys.exit(main())
