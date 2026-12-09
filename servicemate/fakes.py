"""In-memory fakes so each member can develop and test alone (no GPU, no other member's code).

Who uses what:
  M1: FakeLLM (scripted ReAct JSON), FakeMemory, FakeBudget        -> tools/agent tests
  M2: FakeLLM (scripted parse outputs, incl. malformed JSON),
      FakeRuleRepo (owned appliances/visits)                       -> validators/recovery tests
  M3: FakeLLM (summaries), FakeTools (schemas for budget pruning)  -> memory/budget tests
  M4: all fakes                                                    -> eval harness / logger tests
"""
from servicemate.contracts import BudgetReport, LLMResult, ToolResult


class FakeLLM:
    """Returns scripted replies in order; the last one repeats. Token counts = whitespace words."""

    def __init__(self, scripted: list[str]):
        self.scripted, self.i, self.calls = scripted, 0, []

    def chat(self, messages, **kw) -> LLMResult:
        text = self.scripted[min(self.i, len(self.scripted) - 1)]
        self.i += 1
        self.calls.append((messages, kw))
        n_in = sum(len(m["content"].split()) for m in messages)
        return LLMResult(text, n_in, len(text.split()), 1)

    def embed(self, texts):
        return [[float(len(t) % 7), float(len(t.split()))] for t in texts]


class FakeTools:
    """Canned ToolResults keyed by tool name."""

    def __init__(self, results: dict[str, ToolResult] | None = None):
        self.results, self.calls = results or {}, []

    def call(self, name, args, *, customer_id, confirmed_token=None) -> ToolResult:
        self.calls.append((name, args, customer_id, confirmed_token))
        return self.results.get(name, ToolResult(ok=False, error_code="UNKNOWN_TOOL", error=name))

    def schemas_for(self, intent):
        return [{"name": "check_warranty", "description": "Check warranty", "args": {"appliance_id": "str"}}]


class FakeMemory:
    def __init__(self):
        self.store: dict[tuple[str, str], str] = {}

    def retrieve(self, customer_id, query, k=5, token_cap=300):
        return [{"key": key, "value": v} for (c, key), v in self.store.items() if c == customer_id][:k]

    def upsert(self, customer_id, key, value, category, consent):
        if consent:
            self.store[(customer_id, key)] = value

    def forget(self, customer_id, key):
        self.store.pop((customer_id, key), None)

    def describe(self, customer_id):
        return "; ".join(f"{k}={v}" for (c, k), v in self.store.items() if c == customer_id) or "Nothing stored."


class FakeBudget:
    def build_prompt(self, parts):
        msgs = [{"role": "system", "content": parts.get("system", "")},
                {"role": "user", "content": parts.get("user", "")}]
        return msgs, BudgetReport(limit=3000, reply_reserve=400, total_prompt_tokens=0)


class ListLog:
    def __init__(self):
        self.events = []

    def log(self, event, **fields):
        self.events.append({"event": event, **fields})


class FakeRuleRepo:
    """Stub with the read lookups M2's validators need (validators.RuleRepo); same method names and
    row keys as M1's db/repo.Repo. Customer-scoped: someone else's id returns None, like an unknown id."""

    def __init__(self, appliances: dict[str, dict] | None = None, visits: dict[str, dict] | None = None):
        self.appliances = appliances or {}     # appliance_id -> {"customer_id", "type", ...}
        self.visits = visits or {}             # visit_id -> {"customer_id", "appliance_id", "status", "date", "time_window"}

    def get_appliance(self, customer_id, appliance_id):
        a = self.appliances.get(appliance_id)
        return {"appliance_id": appliance_id, **a} if a and a["customer_id"] == customer_id else None

    def list_appliances(self, customer_id):
        return [{"appliance_id": aid, **a} for aid, a in self.appliances.items() if a["customer_id"] == customer_id]

    def get_visit(self, customer_id, visit_id):
        v = self.visits.get(visit_id)
        return {"visit_id": visit_id, **v} if v and v["customer_id"] == customer_id else None

    def list_visits(self, customer_id):
        return [{"visit_id": vid, **v} for vid, v in self.visits.items() if v["customer_id"] == customer_id]

    def active_visit_for_appliance(self, customer_id, appliance_id):
        for vid, v in self.visits.items():
            if (v["customer_id"] == customer_id and v["appliance_id"] == appliance_id
                    and v.get("status") in ("scheduled", "booked", "confirmed")):
                return {"visit_id": vid, **v}
        return None
