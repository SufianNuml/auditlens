"""The one result format that every agent tool returns."""

from typing import Self

from pydantic import BaseModel, Field, model_validator


class ToolResult(BaseModel):
    """ok says whether the tool ran, not whether the invoice is good.

    A check that finds a problem is still ok=True: the finding is in summary and data.
    """

    ok: bool
    summary: str
    data: dict = Field(default_factory=dict)
    error: str | None = None

    @model_validator(mode="after")
    def error_only_on_failure(self) -> Self:
        """error is set exactly when ok is false."""
        if self.ok == bool(self.error):
            raise ValueError("error must be set when ok is false, and only then")
        return self
