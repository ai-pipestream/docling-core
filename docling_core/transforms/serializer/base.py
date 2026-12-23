"""Define base classes for serialization."""

from abc import ABC, abstractmethod
from pathlib import Path, PurePath
from typing import Any, ClassVar, Optional, Union

from pydantic import AnyUrl, BaseModel
from typing_extensions import deprecated

from docling_core.types.doc.document import (
    DocItem,
    DoclingDocument,
    FloatingItem,
    FormItem,
    InlineGroup,
    KeyValueItem,
    ListGroup,
    NodeItem,
    PictureItem,
    TableItem,
    TextItem,
)


class Span(BaseModel):
    """Class encapsulating fine-granular document span information."""

    item: DocItem
    # prov_idx: Optional[PositiveInt] = None  # None to be interpreted as whole DocItem


class SerializationResult(BaseModel):
    """SerializationResult."""

    text: str = ""
    spans: list[Span] = []
    # group: Optional[GroupItem] = None  # set when result reflects specific group item

    def get_unique_doc_items(self) -> list[DocItem]:
        """Get the doc items corresponding to this result."""
        seen_doc_item_refs: set[str] = set()
        doc_items: list[DocItem] = []
        for span in self.spans:
            if span.item.self_ref not in seen_doc_item_refs:
                seen_doc_item_refs.add(span.item.self_ref)
                doc_items.append(span.item)
        return doc_items


class BaseTextSerializer(ABC):
    """Base class for text item serializers."""

    @abstractmethod
    def serialize(
        self,
        *,
        item: TextItem,
        doc_serializer: "BaseDocSerializer",
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serializes the passed item."""
        ...


class TableLayout(BaseModel, ABC):
    """A serialized table taken apart into cells.

    A chunker uses it to split a table that is too large without breaking the
    output format: it picks rows and columns and calls :meth:`render` to get
    each part back as text. ``preamble``, the rendered table and ``postamble``
    together hold the same content as the serialized table.

    Attributes:
        preamble: The text before the table, such as a caption.
        postamble: The text after the table, such as footnotes.
        header: One label per column, or None if the serialized table has no
            header. An empty label means that the text does not show one.
        rows: The body rows, each with one text per column.
        first_row: The index of ``rows[0]`` in ``TableItem.data.grid``. The other
            rows have to follow in the order of the grid.
        header_first_row: The index of the first row in the grid that ``header``
            is from. It is equal to ``first_row`` if the header is not in the grid.
        key_cols: How many leading columns name the row.
        inline_labels: Whether the format writes the column and row label next
            to each value. If False, the header is a separate line.
    """

    inline_labels: ClassVar[bool] = False

    preamble: str = ""
    postamble: str = ""
    header: list[str] | None = None
    rows: list[list[str]]
    first_row: int = 0
    header_first_row: int = 0
    key_cols: int = 0

    @abstractmethod
    def render(self, *, header: list[str] | None, rows: list[list[str]], has_key: bool) -> str:
        """Write some rows and columns of the table as text.

        Args:
            header: The labels of the columns in ``rows``, or None to leave them out.
            rows: The rows to write. Each has the same columns, in table order.
            has_key: Whether the first ``key_cols`` columns of ``rows`` are the
                key columns.

        Returns:
            The text, in the format of the table serializer.
        """
        ...

    def is_blank(self) -> bool:
        """Whether there is no text in any cell or label, nor before or after the table."""
        texts = [self.preamble, self.postamble, *(self.header or []), *(cell for row in self.rows for cell in row)]
        return not any(text.strip() for text in texts)


class BaseTableSerializer(ABC):
    """Base class for table item serializers."""

    @abstractmethod
    def serialize(
        self,
        *,
        item: TableItem,
        doc_serializer: "BaseDocSerializer",
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serializes the passed item."""
        ...

    def get_header_and_body_lines(
        self,
        *,
        table_text: str,
        **kwargs: Any,
    ) -> tuple[list[str], list[str]]:
        """Get header lines and body lines from the table.

        Splits a serialized table into header and body sections. This is useful
        for repeating headers when a table spans multiple chunks.

        Args:
            table_text: The serialized table text to split.

        Returns:
            A tuple of (header_lines, body_lines) where header_lines is a list
            of strings representing table headers and body_lines is a list of
            strings representing table body rows.

        Note:
            Default implementation returns empty header lines and all content
            in body lines. Subclasses should override to provide format-specific
            splitting logic.
        """
        # default: empty headers, all content in body
        header_lines: list[str] = []
        body_lines = [line for line in table_text.split("\n") if line.strip()]
        return header_lines, body_lines

    def get_table_layout(
        self,
        *,
        table_text: str,
        item: TableItem,
        doc_serializer: "BaseDocSerializer",
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> TableLayout | None:
        """Take a serialized table apart into cells.

        Implement this to let a chunker split tables of this format between
        cells. The implementation must account for all of ``table_text``, and
        return None when it cannot, for example because a subclass changed
        the output of :meth:`serialize`. A subclass that changes the order of
        the rows or columns has to override this too.

        Args:
            table_text: The text that this serializer wrote for ``item``.
            item: The table.
            doc_serializer: The document serializer that wrote the text.
            doc: The document that holds the table.

        Returns:
            The layout, or None if the text can only be split as lines. The
            default implementation returns None.
        """
        return None


class BasePictureSerializer(ABC):
    """Base class for picture item serializers."""

    @abstractmethod
    def serialize(
        self,
        *,
        item: PictureItem,
        doc_serializer: "BaseDocSerializer",
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serializes the passed item."""
        ...


class BaseKeyValueSerializer(ABC):
    """Base class for key value item serializers."""

    @abstractmethod
    def serialize(
        self,
        *,
        item: KeyValueItem,
        doc_serializer: "BaseDocSerializer",
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serializes the passed item."""
        ...


class BaseFormSerializer(ABC):
    """Base class for form item serializers."""

    @abstractmethod
    def serialize(
        self,
        *,
        item: FormItem,
        doc_serializer: "BaseDocSerializer",
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serializes the passed item."""
        ...


class BaseListSerializer(ABC):
    """Base class for list serializers."""

    @abstractmethod
    def serialize(
        self,
        *,
        item: ListGroup,
        doc_serializer: "BaseDocSerializer",
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serializes the passed item."""
        ...


class BaseInlineSerializer(ABC):
    """Base class for inline serializers."""

    @abstractmethod
    def serialize(
        self,
        *,
        item: InlineGroup,
        doc_serializer: "BaseDocSerializer",
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serializes the passed item."""
        ...


class BaseFallbackSerializer(ABC):
    """Base fallback class for item serializers."""

    @abstractmethod
    def serialize(
        self,
        *,
        item: NodeItem,
        doc_serializer: "BaseDocSerializer",
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serializes the passed item."""
        ...


class BaseDocSerializer(ABC):
    """Base class for document serializers."""

    @abstractmethod
    def serialize(
        self,
        *,
        item: NodeItem | None = None,
        **kwargs: Any,
    ) -> SerializationResult:
        """Run the serialization."""
        ...

    @abstractmethod
    def serialize_bold(self, text: str, **kwargs: Any) -> str:
        """Hook for bold formatting serialization."""
        ...

    @abstractmethod
    def serialize_italic(self, text: str, **kwargs: Any) -> str:
        """Hook for italic formatting serialization."""
        ...

    @abstractmethod
    def serialize_underline(self, text: str, **kwargs: Any) -> str:
        """Hook for underline formatting serialization."""
        ...

    @abstractmethod
    def serialize_strikethrough(self, text: str, **kwargs: Any) -> str:
        """Hook for strikethrough formatting serialization."""
        ...

    @abstractmethod
    def serialize_subscript(self, text: str, **kwargs: Any) -> str:
        """Hook for subscript formatting serialization."""
        ...

    @abstractmethod
    def serialize_superscript(self, text: str, **kwargs: Any) -> str:
        """Hook for superscript formatting serialization."""
        ...

    @abstractmethod
    def serialize_hyperlink(
        self,
        text: str,
        hyperlink: AnyUrl | PurePath,
        **kwargs: Any,
    ) -> str:
        """Hook for hyperlink serialization."""
        ...

    @abstractmethod
    def get_parts(
        self,
        item: NodeItem | None = None,
        **kwargs: Any,
    ) -> list[SerializationResult]:
        """Get the components to be combined for serializing this node."""
        ...

    @abstractmethod
    def post_process(
        self,
        text: str,
        **kwargs: Any,
    ) -> str:
        """Apply some text post-processing steps."""
        ...

    @abstractmethod
    def serialize_captions(
        self,
        item: FloatingItem,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize the item's captions."""
        ...

    @abstractmethod
    def serialize_footnotes(
        self,
        item: FloatingItem,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize the item's footnotes."""
        ...

    @deprecated("Use serialize_meta() instead.")
    @abstractmethod
    def serialize_annotations(
        self,
        item: DocItem,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize the item's annotations."""
        ...

    @abstractmethod
    def serialize_meta(
        self,
        item: NodeItem,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serialize the item's meta."""
        ...

    @abstractmethod
    def get_excluded_refs(self, **kwargs: Any) -> set[str]:
        """Get references to excluded items."""
        ...

    @abstractmethod
    def requires_page_break(self) -> bool:
        """Whether to add page breaks."""
        ...


class BaseSerializerProvider(ABC):
    """Base class for document serializer providers."""

    @abstractmethod
    def get_serializer(self, doc: DoclingDocument) -> BaseDocSerializer:
        """Get a the associated serializer."""
        ...


class BaseMetaSerializer(ABC):
    """Base class for meta serializers."""

    @abstractmethod
    def serialize(
        self,
        *,
        item: NodeItem,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serializes the meta of the passed item."""
        ...

    def _humanize_text(self, text: str, title: bool = False) -> str:
        tmp = text.replace("__", "_").replace("_", " ")
        return tmp.title() if title else tmp.capitalize()


# deprecated: use BaseMetaSerializer instead
class BaseAnnotationSerializer(ABC):
    """Base class for annotation serializers."""

    @abstractmethod
    def serialize(
        self,
        *,
        item: DocItem,
        doc: DoclingDocument,
        **kwargs: Any,
    ) -> SerializationResult:
        """Serializes the passed annotation."""
        ...
