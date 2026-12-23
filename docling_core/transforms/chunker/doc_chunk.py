"""Data model for chunk metadata."""

from __future__ import annotations

import logging
import re
from typing import Annotated, ClassVar, Final, Literal, Optional

from pydantic import BaseModel, Field, StringConstraints, field_validator

from docling_core.transforms.chunker import BaseChunk, BaseMeta
from docling_core.types.base import VERSION_PATTERN
from docling_core.types.doc.document import DocItem, DocumentOrigin

_VERSION: Final = "1.0.0"

_KEY_SCHEMA_NAME = "schema_name"
_KEY_VERSION = "version"
_KEY_DOC_ITEMS = "doc_items"
_KEY_HEADINGS = "headings"
_KEY_CAPTIONS = "captions"
_KEY_ORIGIN = "origin"
_KEY_TABLE_SLICES = "table_slices"

_logger = logging.getLogger(__name__)


class TableSlice(BaseModel):
    """The part of a table that a chunk holds.

    Rows and columns are half-open ranges over ``TableItem.data.grid``. What a
    chunk only repeats for context, i.e. the column header and the name of a
    split row that an earlier chunk has, is not included.
    """

    table_ref: str = Field(description="The `self_ref` of the table.")
    row_start: int = Field(description="First row (inclusive).")
    row_end: int = Field(description="Last row (exclusive).")
    col_start: int = Field(description="First column (inclusive).")
    col_end: int = Field(description="Last column (exclusive).")
    partial: bool = Field(
        default=False,
        description="Whether the chunk holds only a part of the text of these cells, because the text was cut.",
    )
    char_start: int | None = Field(
        default=None,
        description="If a single cell was cut, where the part starts in the serialized text of the cell.",
    )
    char_end: int | None = Field(
        default=None,
        description="If a single cell was cut, where the part ends in the serialized text of the cell.",
    )


class DocMeta(BaseMeta):
    """Data model for Hierarchical Chunker chunk metadata."""

    schema_name: Literal["docling_core.transforms.chunker.DocMeta"] = Field(
        default="docling_core.transforms.chunker.DocMeta",
        alias=_KEY_SCHEMA_NAME,
    )
    version: Annotated[str, StringConstraints(pattern=VERSION_PATTERN, strict=True)] = Field(
        default=_VERSION,
        alias=_KEY_VERSION,
    )
    doc_items: list[DocItem] = Field(
        alias=_KEY_DOC_ITEMS,
        min_length=1,
    )
    headings: list[str] | None = Field(
        default=None,
        alias=_KEY_HEADINGS,
        min_length=1,
    )
    captions: list[str] | None = Field(  # deprecated
        deprecated=True,
        default=None,
        alias=_KEY_CAPTIONS,
        min_length=1,
    )
    origin: DocumentOrigin | None = Field(
        default=None,
        alias=_KEY_ORIGIN,
    )
    table_slices: list[TableSlice] | None = Field(
        default=None,
        alias=_KEY_TABLE_SLICES,
        min_length=1,
        description=(
            "Which rows and columns of its tables the chunk holds. Only set by `HybridChunker` with `table_split`, "
            "for a table that was split. A table without a slice is there in full, or only with text around it such as "
            "its caption, or the position is not known."
        ),
    )

    excluded_embed: ClassVar[list[str]] = [
        _KEY_SCHEMA_NAME,
        _KEY_VERSION,
        _KEY_DOC_ITEMS,
        _KEY_ORIGIN,
        _KEY_TABLE_SLICES,
    ]
    excluded_llm: ClassVar[list[str]] = [
        _KEY_SCHEMA_NAME,
        _KEY_VERSION,
        _KEY_DOC_ITEMS,
        _KEY_ORIGIN,
        _KEY_TABLE_SLICES,
    ]

    @field_validator(_KEY_VERSION)
    @classmethod
    def check_version_is_compatible(cls, v: str) -> str:
        """Check if this meta item version is compatible with current version."""
        current_match = re.match(VERSION_PATTERN, _VERSION)
        doc_match = re.match(VERSION_PATTERN, v)
        if (
            doc_match is None
            or current_match is None
            or doc_match["major"] != current_match["major"]
            or doc_match["minor"] > current_match["minor"]
        ):
            raise ValueError(f"incompatible version {v} with schema version {_VERSION}")
        else:
            return _VERSION


class DocChunk(BaseChunk):
    """Data model for document chunks."""

    meta: DocMeta
