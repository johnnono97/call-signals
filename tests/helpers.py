from types import SimpleNamespace
from app.models import CallAnalysis

_DEFAULT_SIGNAL = {"value": False, "evidence_lines": [], "reason": "no evidence found"}

def make_call_analysis(**overrides) -> CallAnalysis:
    data = {name: dict(_DEFAULT_SIGNAL) for name in
            ("appointment_booked", "purchase_made", "complaint", "cancellation_request")}
    for signal, fields in overrides.items():
        data[signal] = {**_DEFAULT_SIGNAL, **fields}
    return CallAnalysis(**data)

class FakeClient:
    def __init__(self, result):
        self.result = result
        self.last_kwargs = None
        self.beta = SimpleNamespace(chat=SimpleNamespace(completions=self))

    def parse(self, **kwargs):
        self.last_kwargs = kwargs
        if isinstance(self.result, Exception):
            raise self.result
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=self.result))])

def make_fake_client(result) -> FakeClient:
    return FakeClient(result)
