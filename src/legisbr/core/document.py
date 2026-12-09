"""Validated output shared by all scrapers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, TypeAlias

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    field_validator,
    model_validator,
)

NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
DocRef: TypeAlias = dict[str, Any]


def clean_title(text: str) -> str:
    """Collapse source whitespace so titles, and the resume keys built from them, stay stable."""
    return " ".join(text.split())


class Document(BaseModel):
    model_config = ConfigDict(extra="allow", validate_assignment=True)
    year: int
    title: NonEmptyStr
    type: NonEmptyStr
    situation: NonEmptyStr
    document_url: NonEmptyStr
    text_markdown: NonEmptyStr
    summary: str = ""
    raw: bytes | None = Field(default=None, exclude=True)
    raw_ext: str | None = Field(default=None, exclude=True)

    @model_validator(mode="before")
    @classmethod
    def strip_internal_keys(cls, data: Any) -> Any:
        if isinstance(data, Mapping) and any(
            isinstance(k, str) and k.startswith("_") for k in data
        ):
            return {
                k: v
                for k, v in data.items()
                if not (isinstance(k, str) and k.startswith("_"))
            }
        return data

    @field_validator("year", mode="before")
    @classmethod
    def validate_year(cls, value: Any) -> Any:
        if isinstance(value, bool):
            raise ValueError("year must be an integer, not a boolean")
        return value

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:
        return clean_title(value)

    @field_validator("summary", mode="before")
    @classmethod
    def validate_summary(cls, value: str | None) -> str:
        return value or ""

    @field_validator("text_markdown")
    @classmethod
    def validate_markdown(cls, value: str) -> str:
        from legisbr.core.convert import valid_markdown

        valid, reason = valid_markdown(value)
        if not valid:
            raise ValueError(reason)
        return value
