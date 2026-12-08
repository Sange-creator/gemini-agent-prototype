"""Model providers.

GeminiProvider talks to the real Gemini API with manual function calling, so
every step of the agent loop is visible and controllable.

DemoProvider is a deterministic, rule-based stand-in with the same interface.
It lets the UI, tests and evals run with no API key (for offline demos and CI).
"""
from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Protocol


@dataclass
class ToolCall:
    id: str
    name: str
    args: dict[str, Any]


@dataclass
class Turn:
    text: str | None = None
    calls: list[ToolCall] = field(default_factory=list)


class Conversation(Protocol):
    def send_user(self, text: str) -> Turn: ...
    def send_tool_results(self, results: list[tuple[ToolCall, dict[str, Any]]]) -> Turn: ...


# --------------------------------------------------------------------------- Gemini

class GeminiProvider:
    label = "gemini"

    def __init__(self, api_key: str, model: str):
        from google import genai  # imported lazily so demo mode needs no SDK setup
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def new_conversation(self, system_prompt: str, declarations: list[dict[str, Any]]) -> "GeminiConversation":
        return GeminiConversation(self.client, self.model, system_prompt, declarations)


class GeminiConversation:
    def __init__(self, client, model: str, system_prompt: str, declarations: list[dict[str, Any]]):
        from google.genai import types
        self.types = types
        self.client = client
        self.model = model
        self.contents: list[Any] = []
        self.config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=[types.Tool(function_declarations=declarations)],
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
            temperature=0.2,
        )

    def _generate(self) -> Turn:
        response = self.client.models.generate_content(model=self.model, contents=self.contents, config=self.config)
        if not response.candidates or response.candidates[0].content is None:
            return Turn(text="Sorry, I could not produce an answer for that. Please rephrase your request.")
        # Append the model's content exactly as returned so thought signatures are preserved.
        self.contents.append(response.candidates[0].content)
        calls = [ToolCall(id=fc.id or uuid.uuid4().hex[:8], name=fc.name, args=dict(fc.args or {}))
                 for fc in (response.function_calls or [])]
        if calls:
            return Turn(calls=calls)
        text = "".join(p.text for p in response.candidates[0].content.parts or [] if getattr(p, "text", None))
        return Turn(text=text.strip() or "(no answer)")

    def send_user(self, text: str) -> Turn:
        self.contents.append(self.types.Content(role="user", parts=[self.types.Part(text=text)]))
        return self._generate()

    def send_tool_results(self, results: list[tuple[ToolCall, dict[str, Any]]]) -> Turn:
        parts = [self.types.Part.from_function_response(name=call.name, response=result, id=call.id)
                 for call, result in results]
        self.contents.append(self.types.Content(role="user", parts=parts))
        return self._generate()


# --------------------------------------------------------------------------- Demo (offline)

_MONTHS = {m: i for i, m in enumerate(
    ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], start=1)}
_KNOWLEDGE_WORDS = ("check-in", "check in", "checkin", "check-out", "checkout", "check out", "cancel", "refund",
                    "breakfast", "restaurant", "airport", "pickup", "pick up", "transfer", "pet", "dog", "cat",
                    "wifi", "wi-fi", "internet", "pay", "card", "esewa", "khalti", "accessib", "wheelchair",
                    "paraglid", "boat", "activit", "hike", "policy")
_TICKET_WORDS = ("complain", "broken", "not working", "doesn't work", "dirty", "noise", "noisy", "problem",
                 "issue", "leak", "no hot water", "speak to", "talk to a human", "manager")


class DemoProvider:
    label = "demo"

    def __init__(self, today: date | None = None):
        self.today = today or date.today()

    def new_conversation(self, system_prompt: str, declarations: list[dict[str, Any]]) -> "DemoConversation":
        return DemoConversation(self.today)


class DemoConversation:
    """Small rule-based planner that imitates an agent loop for offline demos."""

    def __init__(self, today: date):
        self.today = today
        self.slots: dict[str, Any] = {}
        self.queue: list[str] = []
        self.results: list[tuple[ToolCall, dict[str, Any]]] = []
        self.text = ""

    # ---- parsing helpers
    def _dates(self, text: str) -> list[str]:
        found = re.findall(r"\b(20\d\d-\d\d-\d\d)\b", text)
        for m, d in re.findall(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(\d{1,2})\b",
                               text.lower()):
            year = self.today.year
            candidate = date(year, _MONTHS[m], int(d))
            if candidate < self.today:
                candidate = date(year + 1, _MONTHS[m], int(d))
            found.append(candidate.isoformat())
        return found

    def _update_slots(self, text: str) -> None:
        low = text.lower()
        dates = self._dates(text)
        if len(dates) >= 2:
            self.slots["check_in"], self.slots["check_out"] = dates[0], dates[1]
        g = re.search(r"(\d+)\s*(guests?|people|persons?|adults?|pax|of us)", low)
        if g:
            self.slots["guests"] = int(g.group(1))
        if "garden" in low:
            self.slots["room_type"] = "Garden Room"
        if "lake view" in low:
            self.slots["room_type"] = "Lake View Deluxe"
        if "family" in low:
            self.slots["room_type"] = "Family Suite"
        e = re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text)
        if e:
            self.slots["email"] = e.group(0)
        n = re.search(r"(?i:my name is|name is|name:|i am|i'm)\s+([A-Z][a-zA-Z]+(?:\s+[A-Z][a-zA-Z]+)?)", text)
        if n:
            self.slots["guest_name"] = n.group(1)
        if "breakfast" in low and ("with" in low or "include" in low or "add" in low):
            self.slots["include_breakfast"] = True

    # ---- planning
    def send_user(self, text: str) -> Turn:
        # Staff updates are prepended by the agent; the rule-based planner ignores them.
        text = "\n".join(l for l in text.splitlines() if not l.startswith("[Staff update]")).strip()
        self.text = text
        self.results = []
        self._update_slots(text)
        low = text.lower()
        has_stay = "check_in" in self.slots and "check_out" in self.slots
        self.queue = []
        if any(w in low for w in _TICKET_WORDS):
            self.queue.append("create_support_ticket")
            return self._next()
        if any(w in low for w in _KNOWLEDGE_WORDS) and not re.search(r"\bbook (it|this|that|now)\b", low):
            self.queue.append("search_knowledge")
        wants_book = bool(re.search(r"\b(book|reserve|confirm)\b", low)) and "guest_name" in self.slots \
            and "email" in self.slots
        wants_price = any(w in low for w in ("price", "quote", "cost", "how much", "total", "rate"))
        wants_avail = any(w in low for w in ("avail", "room", "stay", "free", "night")) or wants_price
        if has_stay and wants_book:
            self.queue += ["check_availability", "create_booking"]
        elif has_stay and (wants_avail or wants_price):
            self.queue.append("check_availability")
            if wants_price:
                self.queue.append("get_quote")
        elif (wants_avail or wants_book) and not has_stay and not self.queue:
            return Turn(text="I'd be happy to check that. Which dates would you like (arrival and departure), "
                             "and how many guests?")
        return self._next()

    def send_tool_results(self, results: list[tuple[ToolCall, dict[str, Any]]]) -> Turn:
        self.results += results
        return self._next()

    def _args_for(self, name: str) -> dict[str, Any] | None:
        s = self.slots
        stay = {"check_in": s.get("check_in"), "check_out": s.get("check_out"), "guests": s.get("guests", 2)}
        if name == "search_knowledge":
            return {"query": self.text}
        if name == "create_support_ticket":
            urgent = any(w in self.text.lower() for w in ("urgent", "leak", "no hot water", "immediately"))
            return {"summary": self.text[:200], "priority": "urgent" if urgent else "normal",
                    "contact": s.get("guest_name", "") or s.get("email", "")}
        if name == "check_availability":
            return stay
        room = s.get("room_type") or self._first_available()
        if room is None:
            return None
        if name == "get_quote":
            return {**stay, "room_type": room, "include_breakfast": bool(s.get("include_breakfast"))}
        if name == "create_booking":
            return {**stay, "room_type": room, "guest_name": s["guest_name"], "email": s["email"]}
        return None

    def _first_available(self) -> str | None:
        for call, res in self.results:
            if call.name == "check_availability" and res.get("available"):
                guests = self.slots.get("guests", 2)
                fitting = [r for r in res["available"] if r["max_guests"] >= guests]
                return (fitting or res["available"])[0]["room_type"]
        return None

    def _next(self) -> Turn:
        while self.queue:
            name = self.queue.pop(0)
            # Stop the chain if availability came back empty or with an error.
            if name in ("get_quote", "create_booking"):
                avail = [r for c, r in self.results if c.name == "check_availability"]
                if avail and (avail[-1].get("error") or not avail[-1].get("available")):
                    continue
            args = self._args_for(name)
            if args is not None:
                return Turn(calls=[ToolCall(id=uuid.uuid4().hex[:8], name=name, args=args)])
        return Turn(text=self._compose())

    def _compose(self) -> str:
        lines: list[str] = []
        for call, res in self.results:
            if res.get("error"):
                lines.append(f"I couldn't complete that: {res['error']}")
                continue
            if call.name == "search_knowledge":
                if res.get("results"):
                    for item in res["results"]:
                        lines.append(f"**{item['section']}:** {item['text']}")
                else:
                    lines.append("I couldn't find that in our hotel information. I can pass it to our staff.")
            elif call.name == "check_availability":
                if res["available"]:
                    opts = "; ".join(f"{r['room_type']} (USD {r['nightly_rate']}/night, {r['rooms_left']} left)"
                                     for r in res["available"])
                    lines.append(f"For {res['nights']} night(s) from {res['check_in']} to {res['check_out']} "
                                 f"for {res['guests']} guest(s), we have: {opts}.")
                else:
                    lines.append(f"Sorry, nothing is available from {res['check_in']} to {res['check_out']} "
                                 f"for {res['guests']} guest(s). Would other dates work?")
            elif call.name == "get_quote":
                bf = f", breakfast USD {res['breakfast_total']}" if res["breakfast_total"] else ""
                lines.append(f"The {res['room_type']} comes to **USD {res['grand_total']}** in total "
                             f"(room USD {res['room_total']}{bf}, service charge USD {res['service_charge']}, "
                             f"VAT USD {res['vat']}).")
            elif call.name == "create_booking":
                if res.get("status") == "pending_approval":
                    lines.append("Your booking request has been sent to our front-desk team for approval. "
                                 "You'll receive a confirmation code once it's approved.")
            elif call.name == "create_support_ticket":
                lines.append(f"I've passed this to our staff (ticket {res['ticket_id']}, priority {res['priority']}). "
                             f"Someone will contact you {res['eta']}.")
        if not lines:
            return ("Hello! I'm the AI front desk for Phewa Lakeside Retreat. I can check room availability, give "
                    "price quotes, answer questions about our policies, request bookings, or pass issues to staff.")
        return "\n\n".join(lines)
