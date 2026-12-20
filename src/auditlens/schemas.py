"""Pydantic models for the data read from an invoice."""

from datetime import date
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, Field


class LineItem(BaseModel):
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
