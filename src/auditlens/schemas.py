"""Pydantic models for the data read from an invoice."""

from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field


# No docstring on purpose: it would be sent to the model as part of the extraction schema.
class LineItem(BaseModel):  # noqa: D101
    description: str
    quantity: Decimal
    unit_price: Decimal
    line_total: Decimal


class Invoice(BaseModel):
    """Every field is optional on purpose: a missing field is a finding, not a crash."""

    supplier_name: str | None = None
    supplier_trn: str | None = Field(None, description="15-digit UAE Tax Registration Number")
    invoice_number: str | None = None
    invoice_date: date | None = None
    currency: str | None = "AED"
    line_items: list[LineItem] = Field(default_factory=list)
    subtotal: Decimal | None = None
    vat_rate: Decimal | None = None
    vat_amount: Decimal | None = None
    total: Decimal | None = None


Decision = Literal["clear", "flag", "request_info"]


class Recommendation(BaseModel):
    """The agent's final answer. It is only a recommendation: a person decides."""

    decision: Decision
    confidence: float = Field(ge=0, le=1)
    reasons: list[str]  # each reason must be grounded in a tool result
    evidence: list[str]  # names of the tools the reasons rely on
