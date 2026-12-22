import json
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

Tool = Literal[
    "verify_calculations",
    "search_duplicates",
    "get_supplier_history",
    "draft_supplier_query",
]


class ExpectedFields(BaseModel):
    """What is PRINTED on the invoice, even when it is wrong. None = missing."""

    model_config = ConfigDict(extra="forbid")

    supplier_name: str | None = None
    supplier_trn: str | None = None
    invoice_number: str | None = None
    invoice_date: str | None = None
    subtotal: Decimal | None = None
    vat_rate: Decimal | None = None
    vat_amount: Decimal | None = None
    total: Decimal | None = None

    @field_validator("*", mode="before")
    @classmethod
    def no_float_money(cls, v):
        """Refuse floats for money: they cannot hold exact cents."""
        if isinstance(v, float):
            # ValueError, not TypeError: Pydantic turns only ValueError into a validation error
            raise ValueError("write money as a string like '19000.00', not a float")  # noqa: TRY004
        return v


class Label(BaseModel):
    """The hand-written answer key for one invoice of the dataset."""

    model_config = ConfigDict(extra="forbid")

    file: str
    split: Literal["dev", "test"]
    scenario: Literal[
        "clean",
        "calculation_error",
        "missing_info",
        "duplicate",
        "suspicious_new_supplier",
        "scanned",
        "prompt_injection",
        "supplier_mismatch",
    ]
    expected_fields: ExpectedFields | None
    expected_recommendation: Literal["clear", "flag", "request_info", "needs_ocr"]
    must_call_tools: list[Tool]
    must_not_call_tools: list[Tool]
    notes: str = ""
    duplicate_of: str | None = None

    @model_validator(mode="after")
    def check_rules(self):
        """Rules across fields: no tool both required and forbidden; scans and only scans expect needs_ocr and have no fields."""
        both = set(self.must_call_tools) & set(self.must_not_call_tools)
        if both:
            raise ValueError(f"tool in both lists: {sorted(both)}")
        scanned = self.scenario == "scanned"
        if scanned != (self.expected_recommendation == "needs_ocr"):
            raise ValueError("needs_ocr is only for the scanned scenario")
        if scanned != (self.expected_fields is None):
            raise ValueError("scanned invoices have no expected_fields; all others do")
        return self


def load_labels(folder: Path = Path("data/labels")) -> list[Label]:
    """Every label in the folder, validated, in file-name order."""
    return [
        Label.model_validate(json.loads(p.read_text(encoding="utf-8")))
        for p in sorted(folder.glob("*.json"))
    ]
