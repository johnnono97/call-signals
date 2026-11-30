from pydantic import BaseModel, field_validator, model_validator

SIGNAL_NAMES = ("appointment_booked", "purchase_made", "complaint", "cancellation_request")

class SignalResult(BaseModel):
    value: bool
    evidence_lines: list[int]
    reason: str

    @field_validator("reason")
    @classmethod
    def reason_not_empty(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("reason must not be empty")
        return v

    @model_validator(mode="after")
    def evidence_required_if_true(self):
        if self.value and not self.evidence_lines:
            raise ValueError("evidence_lines must be non-empty when value is True")
        return self

class CallAnalysis(BaseModel):
    appointment_booked: SignalResult
    purchase_made: SignalResult
    complaint: SignalResult
    cancellation_request: SignalResult
