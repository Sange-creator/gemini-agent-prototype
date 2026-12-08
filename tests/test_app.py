from datetime import date

import pytest
from fastapi.testclient import TestClient

from app.agent import Agent
from app.main import create_app
from app.providers import DemoProvider, ToolCall, Turn
from app.scenario_hotel import HotelStore, build_registry

TODAY = date(2027, 1, 15)


@pytest.fixture
def store():
    return HotelStore(today=TODAY)


@pytest.fixture
def registry(store):
    return build_registry(store)


# ---------------------------------------------------------------- tools
def test_availability_excludes_fully_booked(store, registry):
    store.today = date(2026, 12, 1)
    res = registry.execute("check_availability", {"check_in": "2026-12-25", "check_out": "2026-12-27", "guests": 2})
    types = [r["room_type"] for r in res["available"]]
    assert "Lake View Deluxe" not in types and "Garden Room" in types


def test_availability_respects_guest_count(registry):
    res = registry.execute("check_availability", {"check_in": "2027-02-01", "check_out": "2027-02-03", "guests": 4})
    assert [r["room_type"] for r in res["available"]] == ["Family Suite"]


def test_quote_math(registry):
    res = registry.execute("get_quote", {"room_type": "Garden Room", "check_in": "2027-02-01",
                                         "check_out": "2027-02-03", "guests": 2, "include_breakfast": True})
    # 2 nights x 45 = 90 room, breakfast 8 x 2 x 2 = 32, subtotal 122, service 12.2, VAT 13% of 134.2 = 17.45
    assert res["room_total"] == 90 and res["breakfast_total"] == 32
    assert res["service_charge"] == 12.2 and res["vat"] == 17.45 and res["grand_total"] == 151.65


@pytest.mark.parametrize("args,msg", [
    ({"check_in": "2027-02-05", "check_out": "2027-02-03", "guests": 2}, "after check_in"),
    ({"check_in": "2026-01-01", "check_out": "2026-01-03", "guests": 2}, "in the past"),
    ({"check_in": "03/02/2027", "check_out": "2027-02-05", "guests": 2}, "YYYY-MM-DD"),
])
def test_invalid_dates_return_errors_not_exceptions(registry, args, msg):
    res = registry.execute("check_availability", args)
    assert msg in res["error"]


def test_unknown_tool_and_bad_args(registry):
    assert "Unknown tool" in registry.execute("delete_everything", {})["error"]
    assert "Invalid arguments" in registry.execute("get_quote", {"nope": 1})["error"]


def test_knowledge_search_finds_pet_policy(registry):
    res = registry.execute("search_knowledge", {"query": "can I bring my dog or pet?"})
    assert res["results"][0]["section"] == "Pets"


# ---------------------------------------------------------------- agent loop
class ScriptedConversation:
    """Fake model that requests a booking, then answers."""
    def __init__(self):
        self.sent_results = []

    def send_user(self, text):
        return Turn(calls=[ToolCall("c1", "create_booking", {
            "guest_name": "Asha Gurung", "email": "asha@example.com", "room_type": "Garden Room",
            "check_in": "2027-02-01", "check_out": "2027-02-03", "guests": 2})])

    def send_tool_results(self, results):
        self.sent_results += results
        return Turn(text="Pending approval.")


class ScriptedProvider:
    label = "scripted"
    def new_conversation(self, *_):
        return ScriptedConversation()


def test_booking_is_held_until_approved(store, registry):
    agent = Agent(ScriptedProvider(), registry, "sys")
    out = agent.run(None, "book it")
    assert out["pending_actions"] and store.bookings == []
    assert any(s["type"] == "approval_required" for s in out["trace"])
    decided = agent.decide(out["pending_actions"][0]["id"], approve=True)
    assert decided["status"] == "approved" and len(store.bookings) == 1
    assert decided["result"]["confirmation_code"].startswith("PLR-")
    # A second decision on the same action is a no-op.
    assert agent.decide(decided["id"], approve=True)["status"] == "approved"
    assert len(store.bookings) == 1


def test_rejected_booking_creates_nothing(store, registry):
    agent = Agent(ScriptedProvider(), registry, "sys")
    out = agent.run(None, "book it")
    agent.decide(out["pending_actions"][0]["id"], approve=False)
    assert store.bookings == []


class LoopingConversation:
    def send_user(self, text):
        return Turn(calls=[ToolCall("x", "search_knowledge", {"query": "wifi"})])
    def send_tool_results(self, results):
        return Turn(calls=[ToolCall("x", "search_knowledge", {"query": "wifi"})])


class LoopingProvider:
    label = "loop"
    def new_conversation(self, *_):
        return LoopingConversation()


def test_step_budget_stops_runaway_loops(registry):
    agent = Agent(LoopingProvider(), registry, "sys", max_steps=3)
    out = agent.run(None, "hi")
    assert out["steps"] == 3 and any(s["type"] == "limit" for s in out["trace"])


# ---------------------------------------------------------------- API (demo provider)
@pytest.fixture
def client():
    store = HotelStore(today=TODAY)
    return TestClient(create_app(provider=DemoProvider(today=TODAY), store=store))


def test_health(client):
    h = client.get("/api/health").json()
    assert h["mode"] == "demo" and "create_booking" in h["tools"]


def test_full_demo_flow(client):
    r = client.post("/api/chat", json={"message": "Rooms from 2027-02-10 to 2027-02-13 for 2 guests?"}).json()
    sid = r["session_id"]
    assert "Garden Room" in r["reply"]
    r = client.post("/api/chat", json={"message": "How much is the Lake View Deluxe with breakfast?",
                                        "session_id": sid}).json()
    assert "USD" in r["reply"] and any(s.get("tool") == "get_quote" for s in r["trace"])
    r = client.post("/api/chat", json={"message": "Book it. My name is Asha Gurung, email asha@example.com",
                                        "session_id": sid}).json()
    action = r["pending_actions"][0]
    assert action["tool"] == "create_booking" and client.get("/api/state").json()["bookings"] == []
    decided = client.post(f"/api/actions/{action['id']}", json={"approve": True}).json()
    assert decided["status"] == "approved"
    assert client.get("/api/state").json()["bookings"][0]["type"] == "Lake View Deluxe"


def test_message_length_limit(client):
    assert client.post("/api/chat", json={"message": "x" * 5000}).status_code == 413


def test_ui_served(client):
    assert "Gemini Agent Prototype" in client.get("/").text
