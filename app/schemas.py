"""Request and response bodies for the HTTP API."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.chains import TicketLabel


class TextIn(BaseModel):
    text: str = Field(min_length=1, examples=["I was charged twice for my invoice, please refund ASAP."])


class BatchIn(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=50)


class SummaryOut(BaseModel):
    summary: str


class TriageOut(BaseModel):
    text: str
    summary: str
    label: TicketLabel


class BatchOut(BaseModel):
    results: list[TriageOut]
