# Copyright © Docling a Series of LF Projects, LLC
# For web site terms of use, trademark policy and other project policies please see https://lfprojects.org.

"""Tests for `HybridChunker(table_split=...)`.

The checks compare the chunks with the cells of the document. They do not use
the state of the splitter, so that it cannot vouch for itself.
"""

import random
import re
import warnings
from functools import cache
from itertools import pairwise, product
from typing import Any

import pytest
import tiktoken
from pydantic import ValidationError
from transformers import AutoTokenizer

from docling_core.transforms.chunker import (
    DocChunk,
    HybridChunker,
    TableSlice,
    TableSplitGuard,
    TableSplitOptions,
    TableSplitStrategy,
)
from docling_core.transforms.chunker.chunk_expander import PageChunkExpander, TreeChunkExpander
from docling_core.transforms.chunker.hierarchical_chunker import (
    ChunkingDocSerializer,
    ChunkingSerializerProvider,
    TripletTableSerializer,
)
from docling_core.transforms.chunker.table_split import TableSplitter, _find_cut
from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.transforms.chunker.tokenizer.openai import OpenAITokenizer
from docling_core.transforms.serializer.base import BaseDocSerializer, TableLayout
from docling_core.transforms.serializer.html import HTMLTableSerializer
from docling_core.transforms.serializer.markdown import (
    MarkdownParams,
    MarkdownTableSerializer,
    _split_markdown_row,
)
from docling_core.types.doc import (
    BoundingBox,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    RichTableCell,
    SectionHeaderItem,
    Size,
    TableCell,
    TableData,
)

ROWS, COLUMNS, CELLS, ANYWHERE = TableSplitStrategy

MINILM = "sentence-transformers/all-MiniLM-L6-v2"
XLM_ROBERTA = "intfloat/multilingual-e5-small"


class FakeTokenizer(BaseTokenizer):
    """Base for tokenizers with a made-up count."""

    max_tokens: int

    def get_max_tokens(self) -> int:
        return self.max_tokens

    def get_tokenizer(self) -> Any:
        return self.count_tokens


class CharTokenizer(FakeTokenizer):
    """One token for each character, whitespace included."""

    def count_tokens(self, text: str) -> int:
        return len(text)


class MergingTokenizer(FakeTokenizer):
    """The count can go down when text is added: four letters in a row are one token, fewer are one each."""

    def count_tokens(self, text: str) -> int:
        return sum(len(run) // 4 + len(run) % 4 for run in re.findall(r"\S+", text))


class JoiningTokenizer(FakeTokenizer):
    """Two joined texts take more tokens than on their own: each line break costs one token per line before it."""

    def count_tokens(self, text: str) -> int:
        lines = text.count("\n")
        return len(re.findall(r"\w+|[^\w\s]", text)) + lines * (lines + 1) // 8


@cache
def load_hf_tokenizer(model_name: str) -> Any:
    return AutoTokenizer.from_pretrained(model_name)


def make_tokenizer(name: str, max_tokens: int) -> BaseTokenizer:
    if name == "wordpiece":
        return HuggingFaceTokenizer(tokenizer=load_hf_tokenizer(MINILM), max_tokens=max_tokens)
    if name == "sentencepiece":
        try:
            tokenizer = load_hf_tokenizer(XLM_ROBERTA)
        except OSError:
            pytest.skip(f"{XLM_ROBERTA} could not be loaded")
        return HuggingFaceTokenizer(tokenizer=tokenizer, max_tokens=max_tokens)
    if name == "tiktoken":
        return OpenAITokenizer(tokenizer=tiktoken.encoding_for_model("gpt-4o"), max_tokens=max_tokens)
    return {"char": CharTokenizer, "merging": MergingTokenizer, "joining": JoiningTokenizer}[name](
        max_tokens=max_tokens
    )


TOKENIZERS = ["wordpiece", "sentencepiece", "tiktoken", "char", "merging", "joining"]


class SerializerProvider(ChunkingSerializerProvider):
    def __init__(self, table_serializer: Any, **params: Any):
        self.table_serializer = table_serializer
        defaults: dict[str, Any] = {"image_placeholder": "", "compact_tables": True}
        self.params = MarkdownParams(**{**defaults, **params})

    def get_serializer(self, doc):
        return ChunkingDocSerializer(doc=doc, table_serializer=self.table_serializer, params=self.params)


FORMATS = {
    "triplet": ChunkingSerializerProvider(),
    "markdown": SerializerProvider(MarkdownTableSerializer()),
    "padded": SerializerProvider(MarkdownTableSerializer(), compact_tables=False),
}


def make_doc(
    grid: list[list[str]],
    *,
    header_rows: int = 1,
    row_headers: int = 0,
    heading: str = "",
    caption: str = "",
    footnote: str = "",
) -> DoclingDocument:
    doc = DoclingDocument(name="test")
    if heading:
        doc.add_heading(heading)
    caption_item = doc.add_text(label=DocItemLabel.CAPTION, text=caption) if caption else None
    cells = [
        TableCell(
            text=text,
            start_row_offset_idx=row,
            end_row_offset_idx=row + 1,
            start_col_offset_idx=col,
            end_col_offset_idx=col + 1,
            column_header=row < header_rows,
            row_header=row >= header_rows and col < row_headers,
        )
        for row, texts in enumerate(grid)
        for col, text in enumerate(texts)
    ]
    table = doc.add_table(
        data=TableData(num_rows=len(grid), num_cols=len(grid[0]), table_cells=cells), caption=caption_item
    )
    if footnote:
        table.footnotes.append(doc.add_text(label=DocItemLabel.FOOTNOTE, text=footnote).get_ref())
    return doc


def split(
    doc: DoclingDocument,
    options: TableSplitOptions | TableSplitStrategy,
    *,
    fmt: str = "markdown",
    max_tokens: int = 64,
    tokenizer: str = "wordpiece",
    **kwargs: Any,
) -> list[DocChunk]:
    chunker = HybridChunker(
        tokenizer=make_tokenizer(tokenizer, max_tokens),
        serializer_provider=FORMATS[fmt],
        table_split=TableSplitOptions(strategy=options) if isinstance(options, TableSplitStrategy) else options,
        **{"merge_peers": False, **kwargs},
    )
    chunks = list(chunker.chunk(doc))
    # Such tables only have a chunk for their headings.
    is_blank = not any(
        cell.text.strip() for table in doc.tables for cell in table.data.table_cells if not cell.column_header
    )
    for chunk in chunks:
        assert chunk.text.strip() or is_blank or chunk.meta.headings, "empty chunk"
        assert chunker.tokenizer.count_tokens(chunker.contextualize(chunk)) <= max_tokens, chunk.text
    return chunks


def written(text: str, fmt: str) -> str:
    """The text of a cell as the table serializer writes it."""
    if fmt != "triplet":
        text = text.replace("\n", " ").replace("|", "&#124;")
    return text.strip()


def squash(text: str) -> str:
    return "".join(text.split())


def slices_of(chunks: list[DocChunk]) -> list[tuple[TableSlice, str]]:
    return [(table_slice, chunk.text) for chunk in chunks for table_slice in chunk.meta.table_slices or []]


def check_content(
    grid: list[list[str]], chunks: list[DocChunk], fmt: str, strategy: TableSplitStrategy, header_rows: int
) -> None:
    """Check that each body cell is in exactly one slice, or in all its parts, in order, and in the text of the chunk."""
    first_row = header_rows
    if fmt != "triplet" and header_rows == 0:
        first_row = 1  # Markdown always has a header
    label_rows = (0, first_row)
    single_column = len(grid[0]) == 1
    if fmt == "triplet" and single_column and len(grid) - header_rows > 1:
        # The first body row is the label of the others.
        label_rows = (first_row, first_row + 1)
        first_row += 1

    for chunk in chunks:
        slices = chunk.meta.table_slices or []
        if not slices or slices[-1].partial:
            continue  # a part of a cell or label, or of a row that can be cut anywhere, also after its last value
        rows = {row for sl in slices for row in range(sl.row_start, sl.row_end)}
        cols = {col for sl in slices for col in range(sl.col_start, sl.col_end)}
        # The cells of the chunk, their labels, and the row names of up to two columns.
        cells = [
            grid[row][col] for row in rows.union(range(first_row)) for col in cols.union(range(min(2, len(grid[0]))))
        ]
        has_text = any(written(cell, fmt) in chunk.text for cell in cells if cell.strip())
        # Without a header, the default format has the number of the column as its label.
        numbered = fmt == "triplet" and header_rows == 0 and not single_column
        assert has_text or numbered, "chunk with nothing but markup"

    found: dict[tuple[int, int], list[tuple[int, int] | None]] = {}
    order = []
    cut_rows: dict[int, int] = {}
    cut_labels: list[int] = []
    for sl, text in slices_of(chunks):
        assert sl.table_ref == "#/tables/0"
        if sl.row_start < first_row:
            assert (sl.row_start, sl.row_end) == label_rows
            if sl.partial:
                cut_labels.append(sl.col_start)
            for row, col in product(range(*label_rows), range(sl.col_start, sl.col_end)):
                assert sl.partial or written(grid[row][col], fmt) in text
            continue
        order.append((sl.row_start, sl.col_start, sl.char_start or 0))
        if sl.partial and sl.char_start is None:
            # The text of a row was cut, so there has to be more than one part.
            assert (sl.row_end - sl.row_start, sl.col_start, sl.col_end) == (1, 0, len(grid[0]))
            cut_rows[sl.row_start] = cut_rows.get(sl.row_start, 0) + 1
            for col in range(len(grid[0])):
                found.setdefault((sl.row_start, col), [None])
            continue
        for row in range(sl.row_start, sl.row_end):
            for col in range(sl.col_start, sl.col_end):
                cell = written(grid[row][col], fmt)
                if sl.char_start is not None:
                    assert sl.partial
                    assert (sl.row_end - sl.row_start, sl.col_end - sl.col_start) == (1, 1)
                    part = (sl.char_start, sl.char_end)
                    assert cell[slice(*part)].strip() in text
                    found.setdefault((row, col), []).append(part)
                else:
                    assert cell in text
                    assert (row, col) not in found, "cell is in two chunks"
                    found[row, col] = [None]

    for row in range(first_row, len(grid)):
        for col, raw in enumerate(grid[row]):
            cell = written(raw, fmt)
            parts = found.get((row, col))
            if parts is None:
                assert not cell, f"cell {row, col} is missing"
            elif parts != [None]:
                assert parts[0][0] == 0
                assert parts[-1][1] == len(cell)
                assert all(left[1] == right[0] for left, right in pairwise(parts))

    assert all(num > 1 for num in cut_rows.values()), "a whole row is marked as partial"
    assert all(cut_labels.count(col) > 1 for col in cut_labels), "a whole label is marked as partial"
    if strategy != COLUMNS:
        assert order == sorted(order)
    if fmt == "triplet" and header_rows == 0 and not single_column:
        return
    if strategy == ANYWHERE:
        return  # a label can be cut
    everything = squash("".join(chunk.text for chunk in chunks))
    if not (fmt == "triplet" and single_column):
        for row in range(header_rows):
            for col, label in enumerate(grid[row]):
                if fmt != "triplet" or col > 0:
                    # A label that is cut is in consecutive chunks, with only its markup in between.
                    label = squash(written(label, fmt))
                    assert label in everything or label in everything.replace("||", ""), "label is missing"


def words(num: int, prefix: str = "word") -> str:
    return " ".join(f"{prefix}{idx}" for idx in range(num))


NOTES = [["Name", "Status", "Notes"], ["alpha", "ok", "short"], ["beta", "late", words(80, "n")], ["gamma", "ok", "x"]]
WIDE = [
    ["Key", *(f"Metric {col}" for col in range(12))],
    *([f"item {row}", *(f"val {row} {col}" for col in range(12))] for row in range(4)),
]


# ---------------------------------------------------------------------- strategies


def test_cells_splits_only_the_row_that_does_not_fit():
    chunks = split(make_doc(NOTES), CELLS)
    texts = [chunk.text for chunk in chunks]

    assert texts[0] == "| Name | Status | Notes |\n| - | - | - |\n| alpha | ok | short |\n"
    assert texts[1] == "| Name | Status |\n| - | - |\n| beta | late |\n"
    assert texts[-1] == "| Name | Status | Notes |\n| - | - | - |\n| gamma | ok | x |\n"
    assert len(texts) > 4
    for text in texts[2:-1]:
        assert text.startswith("| Name | Notes |\n| - | - |\n| beta | n")
    check_content(NOTES, chunks, "markdown", CELLS, 1)


def test_cells_keeps_triplets_whole():
    chunks = split(make_doc(WIDE), CELLS, fmt="triplet")
    triplets = [triplet for chunk in chunks for triplet in chunk.text.split(". ")]
    assert triplets == [f"item {row}, Metric {col} = val {row} {col}" for row in range(4) for col in range(12)]


def test_cells_repeats_the_labels_of_a_cut_triplet():
    chunks = split(make_doc(NOTES), CELLS, fmt="triplet")
    parts = [chunk.text for chunk in chunks if chunk.meta.table_slices and chunk.meta.table_slices[0].partial]
    assert len(parts) > 1
    assert all(part.startswith("beta, Notes = n") for part in parts)


def test_columns_repeats_the_row_name_in_each_group():
    chunks = split(make_doc(WIDE), COLUMNS)
    assert len(chunks) > 1
    for chunk in chunks:
        header, _, *rows = chunk.text.splitlines()
        assert header.startswith("| Key | Metric ")
        assert all(row.startswith("| item ") for row in rows)
    check_content(WIDE, chunks, "markdown", COLUMNS, 1)


def test_columns_does_not_split_a_table_whose_rows_fit():
    grid = [["Name", "Value"], *([f"row {row}", words(5)] for row in range(20))]
    assert [c.text for c in split(make_doc(grid), COLUMNS)] == [c.text for c in split(make_doc(grid), CELLS)]


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("num_blank", [1, 2, 3])
@pytest.mark.parametrize("strategy", [CELLS, COLUMNS])
def test_blank_cells_without_room_for_their_labels_get_no_chunk(fmt, num_blank, strategy):
    labels = [words(30, f"label{idx}-") for idx in range(num_blank)]
    grid = [["Name", *labels, "C"], [words(30, "name"), *[""] * num_blank, words(30, "v")]]
    chunks = split(make_doc(grid, footnote="Estimates."), strategy, fmt=fmt, max_tokens=60)
    check_content(grid, chunks, fmt, strategy, 1)
    assert all(any(char.isalnum() for char in chunk.text) for chunk in chunks if chunk.meta.table_slices)
    if fmt == "triplet":
        assert not any(chunk.text.startswith((".", " =")) for chunk in chunks)


def test_blank_cell_next_to_text_leaves_no_separator():
    grid = [["Name", words(30, "a"), words(30, "b"), "C"], [words(35, "name"), "", "value", words(40, "v")]]
    texts = [chunk.text for chunk in split(make_doc(grid), CELLS, fmt="triplet", max_tokens=100)]
    assert "value" in texts

    grid = [["Name", "", "Price"], [words(30, "name"), "", "12"], ["b", "x", "13"]]
    texts = [chunk.text for chunk in split(make_doc(grid), CELLS, fmt="triplet", max_tokens=60)]
    assert any(text.startswith("Price = 12") for text in texts)


@pytest.mark.parametrize("fmt", FORMATS)
def test_row_name_is_not_repeated_for_blank_cells_alone(fmt):
    grid = [["Name", "A", words(35, "label"), "C"], ["alpha", words(30, "a"), "", words(40, "v")]]
    chunks = split(make_doc(grid), CELLS, fmt=fmt, tokenizer="joining", max_tokens=60)
    assert all(any(cell in chunk.text for cell in ("a0", "label0", "v0", "v39")) for chunk in chunks)
    check_content(grid, chunks, fmt, CELLS, 1)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("strategy", TableSplitStrategy)
def test_blank_rows_add_no_chunks(fmt, strategy):
    """The labels are still written if no other row shows them."""
    filled = [row for num, row in enumerate(WIDE) if num]
    blank = [""] * len(WIDE[0])
    grid = [WIDE[0], *(row for name_row in filled for row in (name_row, blank))]
    for guard in (None, TableSplitGuard(strategy=ANYWHERE, max_row_ratio=0.4)):
        options = TableSplitOptions(strategy=strategy, guard=guard)
        expected = split(make_doc(WIDE), options, fmt=fmt, max_tokens=40)
        chunks = split(make_doc(grid), options, fmt=fmt, max_tokens=40)
        assert len(chunks) <= len(expected) + 1
        check_content(grid, chunks, fmt, strategy if strategy != CELLS or not guard else ANYWHERE, 1)

    chunks = split(make_doc([WIDE[0], *[blank] * 30]), strategy, fmt=fmt, max_tokens=40)
    text = " ".join(chunk.text for chunk in chunks)
    assert all(label in text for label in WIDE[0][1:])
    assert all("Metric" in chunk.text for chunk in chunks)


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("num_cols", [8, 400])
def test_blank_table_keeps_its_headings(fmt, num_cols):
    """The heading of the section is in no other chunk."""
    doc = make_doc([[""] * num_cols for _ in range(30)], heading="Appendix C")
    doc.add_heading("Next section")
    doc.add_text(label=DocItemLabel.TEXT, text="body text")
    for strategy in TableSplitStrategy:
        chunks = split(doc, strategy, fmt=fmt)
        assert [(chunk.text, chunk.meta.headings) for chunk in chunks] == [
            ("", ["Appendix C"]),
            ("body text", ["Next section"]),
        ]


def test_label_is_not_written_early_for_a_blank_cell():
    grid = [["Name", words(30, "label"), "C"], ["", "", words(40, "v")], ["b", "x", "y"]]
    chunks = split(make_doc(grid), CELLS, tokenizer="joining", max_tokens=60)
    assert len(chunks) == 2
    check_content(grid, chunks, "markdown", CELLS, 1)


def test_column_whose_first_cell_is_blank_is_split_by_cells():
    """The default format writes ` = value` for each cell then."""
    grid = [["H"], [""], *([words(3, f"v{row}-") if row % 3 == 0 else ""] for row in range(60))]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        chunks = split(make_doc(grid), CELLS, fmt="triplet", max_tokens=40)
    assert all(chunk.meta.table_slices for chunk in chunks)
    check_content(grid, chunks, "triplet", CELLS, 1)


@pytest.mark.parametrize("merge_peers", [True, False])
@pytest.mark.parametrize("heading", ["", "Section", words(20, "heading")])
def test_caption_and_footnote_have_no_empty_chunks(merge_peers, heading):
    """The chunks with their text name them, also if the heading is too large to be repeated."""
    doc = make_doc(NOTES, heading=heading, caption="Table 1: notes", footnote="Estimates.")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chunks = split(doc, CELLS, merge_peers=merge_peers)
    has_caption = True
    if heading and heading != "Section":
        # the heading is too large for the chunks of the table, so only this chunk keeps it
        assert not chunks[0].text.strip() and chunks[0].meta.headings == [heading]
        assert [item.self_ref for item in chunks[0].meta.doc_items] == [doc.tables[0].captions[0].cref]
        chunks = chunks[1:]
        has_caption = False
    refs = [list(dict.fromkeys(item.self_ref for item in chunk.meta.doc_items)) for chunk in chunks]
    (table,), captions, footnotes = doc.tables, doc.tables[0].captions, doc.tables[0].footnotes
    assert refs[0] == ([captions[0].cref, table.self_ref] if has_caption else [table.self_ref])
    assert refs[-1] == [table.self_ref, footnotes[0].cref]
    assert all(ref == [table.self_ref] for ref in refs[1:-1])
    assert chunks[0].text.startswith("Table 1: notes\n\n|")


def test_rows_leaves_out_the_header_to_keep_a_row_whole():
    grid = [["Name", words(20, "h")], ["a", "x"], ["b", words(14, "v")], ["c", "y"]]
    chunks = split(make_doc(grid), ROWS)
    assert f"| b | {words(14, 'v')} |\n" in [chunk.text for chunk in chunks]
    check_content(grid, chunks, "markdown", ROWS, 1)


@pytest.mark.parametrize("strategy", TableSplitStrategy)
def test_as_many_rows_as_possible_are_packed(strategy):
    grid = [["Name", "Value"], *([f"row {row}", words(row % 5 + 1)] for row in range(40))]
    texts = [chunk.text for chunk in split(make_doc(grid), strategy, tokenizer="char", max_tokens=150)]
    header = "| Name | Value |\n| - | - |\n"
    for text, following in pairwise(texts):
        row = following.removeprefix(header).split("\n")[0]
        assert len(f"{text}{row}\n") > 150


def test_columns_repeats_the_row_name_in_long_tables():
    grid = [WIDE[0], *([f"item {row}", *WIDE[1][1:]] for row in range(30))]
    chunks = split(make_doc(grid), COLUMNS)
    names = [line.split(" | ")[0] for chunk in chunks for line in chunk.text.splitlines()[2:]]
    num_groups = names.count("| item 0")
    assert num_groups > 1
    assert names == [f"| item {row}" for row in range(30)] * num_groups
    check_content(grid, chunks, "markdown", COLUMNS, 1)


@pytest.mark.parametrize("fmt", FORMATS)
def test_columns_keeps_the_row_names_if_one_is_too_large_to_repeat(fmt):
    grid = [*WIDE[:3], [words(20, "name"), *WIDE[3][1:]], WIDE[4]]
    chunks = split(make_doc(grid), COLUMNS, fmt=fmt)
    for sl, text in slices_of(chunks):
        for row in range(sl.row_start, sl.row_end):
            if row != 3:
                assert grid[row][0] in text
    assert sum("name19" in chunk.text for chunk in chunks) == 1
    check_content(grid, chunks, fmt, COLUMNS, 1)


def test_anywhere_does_not_mark_a_whole_row_as_partial():
    grid = [["Name", words(20, "h")], ["a", words(14, "v")], ["b", "x"]]
    chunks = split(make_doc(grid), ANYWHERE)
    assert any(chunk.text == f"| a | {words(14, 'v')} |" for chunk in chunks)
    assert not any(sl.partial for sl, _ in slices_of(chunks))


def test_rows_writes_the_header_first_if_no_row_fits_with_it():
    grid = [["Name", words(20, "h")], ["a", words(14, "v")], ["b", words(14, "w")]]
    chunks = split(make_doc(grid), ROWS)
    assert chunks[0].text == f"| Name | {words(20, 'h')} |\n| - | - |\n"
    assert chunks[0].meta.table_slices == [
        TableSlice(table_ref="#/tables/0", row_start=0, row_end=1, col_start=0, col_end=2)
    ]


def test_anywhere_repeats_the_header_and_cuts_the_row():
    chunks = split(make_doc(NOTES), ANYWHERE)
    header = "| Name | Status | Notes |\n| - | - | - |\n"
    assert all(chunk.text.startswith(header) for chunk in chunks)
    parts = [chunk for chunk in chunks if chunk.meta.table_slices[0].partial]
    assert "".join(chunk.text.removeprefix(header) for chunk in parts) == f"| beta | late | {words(80, 'n')} |"


# --------------------------------------------------------------------------- guard


def test_guard_keeps_a_large_cell_from_splitting_the_table_by_columns():
    whole_row = "| alpha | ok | short |"
    without = split(make_doc(NOTES), COLUMNS)
    assert not any(whole_row in chunk.text for chunk in without)

    guard = TableSplitGuard(strategy=CELLS, max_cell_ratio=1)
    chunks = split(make_doc(NOTES), TableSplitOptions(strategy=COLUMNS, guard=guard))
    assert any(whole_row in chunk.text for chunk in chunks)
    assert any("| gamma | ok | x |" in chunk.text for chunk in chunks)
    check_content(NOTES, chunks, "markdown", CELLS, 1)


def test_guard_ignores_rows_below_the_limit():
    guard = TableSplitGuard(strategy=ANYWHERE, max_cell_ratio=50, max_row_ratio=50)
    chunks = split(make_doc(NOTES), TableSplitOptions(strategy=CELLS, guard=guard))
    assert chunks == split(make_doc(NOTES), CELLS)


@pytest.mark.parametrize("limit", ["max_cell_ratio", "max_row_ratio"])
def test_guard_cuts_a_pathological_row_as_text(limit):
    guard = TableSplitGuard(strategy=ANYWHERE, **{limit: 1})
    chunks = split(make_doc(NOTES), TableSplitOptions(strategy=CELLS, guard=guard))
    partial = [sl for sl, _ in slices_of(chunks) if sl.partial]
    assert partial
    assert all((sl.row_start, sl.col_start, sl.col_end, sl.char_start) == (2, 0, 3, None) for sl in partial)


@pytest.mark.parametrize(("strategy", "guard_strategy"), [(CELLS, ROWS), (ROWS, CELLS)])
def test_guard_does_not_change_other_rows_that_do_not_fit(strategy, guard_strategy):
    label = words(9, "label")
    normal = [[name, words(12, "v"), words(12, "u")] for name in "qr"]
    options = TableSplitOptions(strategy=strategy, guard=TableSplitGuard(strategy=guard_strategy, max_cell_ratio=1))
    for large in (1, 2):
        grid = [["Name", label, "B"], *normal]
        grid.insert(large, ["p", words(90), "x"])
        chunks = split(make_doc(grid), options)
        alone = [chunk.text for row in normal for chunk in split(make_doc([grid[0], row]), strategy)]
        header_only = f"| Name | {label} | B |\n| - | - | - |\n"
        texts = [text for sl, text in slices_of(chunks) if sl.row_start != large]
        assert [text for text in texts if text != header_only] == [text for text in alone if text != header_only]
        check_content(grid, chunks, "markdown", ANYWHERE, 1)


def test_guard_keeps_rows_from_writing_the_header_on_its_own():
    """The parts of the first row have their labels, so there is no need for a chunk with only the header."""
    grid = [["Name", "Notes"], ["a", words(90)], ["b", "x"]]
    options = TableSplitOptions(strategy=ROWS, guard=TableSplitGuard(strategy=CELLS, max_cell_ratio=1))
    chunks = split(make_doc(grid), options)
    assert chunks[0].text.startswith("| Name | Notes |\n| - | - |\n| a | word0")


# ------------------------------------------------------------------------- options


def test_invalid_options():
    with pytest.raises(ValidationError, match="cannot be COLUMNS"):
        TableSplitGuard(strategy=COLUMNS, max_cell_ratio=1)
    with pytest.raises(ValidationError, match="max_cell_ratio, max_row_ratio or both"):
        TableSplitGuard(strategy=CELLS)
    with pytest.raises(ValidationError):
        TableSplitOptions(strategy="diagonal")
    with pytest.raises(ValidationError):
        TableSplitOptions(strategy=CELLS, max_label_ratio=1)
    with pytest.raises(ValidationError):
        TableSplitOptions(strategy=CELLS, unknown=True)
    with pytest.raises(ValidationError, match="omit_header_on_overflow"):
        HybridChunker(
            tokenizer=CharTokenizer(max_tokens=9),
            omit_header_on_overflow=True,
            table_split=TableSplitOptions(strategy=CELLS),
        )


def test_options_can_be_plain_data():
    chunker = HybridChunker(
        tokenizer=CharTokenizer(max_tokens=9),
        table_split={"strategy": "columns", "guard": {"strategy": "cells", "max_cell_ratio": 2}},
    )
    assert chunker.table_split.strategy is COLUMNS
    assert chunker.table_split.guard.strategy is CELLS


def test_row_name_can_be_left_out():
    options = TableSplitOptions(strategy=CELLS, repeat_row_name=False)
    chunks = split(make_doc(WIDE), options)
    assert sum(chunk.text.count("item 2") for chunk in chunks) == 1
    check_content(WIDE, chunks, "markdown", CELLS, 1)


def test_header_is_written_once_if_it_is_not_repeated():
    for strategy in (CELLS, COLUMNS, ANYWHERE):
        chunks = split(make_doc(WIDE), strategy, repeat_table_header=False)
        text = "".join(chunk.text for chunk in chunks)
        assert [text.count(f"Metric {col} ") for col in range(12)] == [1] * 12, strategy


def test_marked_row_headers_are_the_row_name():
    grid = [["Region", "City", *(f"Metric {col}" for col in range(12))]]
    grid += [[f"region {row}", f"city {row}", *(f"val {row} {col}" for col in range(12))] for row in range(2)]
    chunks = split(make_doc(grid, row_headers=2), CELLS)
    assert all(chunk.text.startswith("| Region | City | Metric ") for chunk in chunks)


# --------------------------------------------------------------- labels and context


def test_large_labels_are_written_once():
    name, label = words(30, "name"), words(30, "label")
    grid = [["Key", "A", label], [name, "x", words(60, "v")], ["b", "y", words(60, "w")]]
    chunks = split(make_doc(grid), CELLS)
    text = "".join(chunk.text for chunk in chunks)
    assert text.count("name29") == 1
    assert text.count("label29") == 1
    check_content(grid, chunks, "markdown", CELLS, 1)


@pytest.mark.parametrize("num_words", range(18, 30))
def test_label_that_fits_only_without_markup_is_not_marked_as_partial(num_words):
    grid = [["Key", words(num_words, "label")], ["a", words(60, "v")], ["b", "x"]]
    check_content(grid, split(make_doc(grid), CELLS, max_tokens=48), "markdown", CELLS, 1)


def test_label_of_a_table_with_one_column():
    """The default format writes the first body row as the label of the others."""
    grid = [["Header"], [words(30, "first")], [words(60, "v")], ["x"]]
    chunks = split(make_doc(grid), CELLS, fmt="triplet")
    assert chunks[0].text == words(30, "first")
    assert [(sl.row_start, sl.row_end) for sl in chunks[0].meta.table_slices] == [(1, 2)]
    check_content(grid, chunks, "triplet", CELLS, 1)


def test_as_many_cells_as_possible_are_in_a_part():
    chunks = split(make_doc(WIDE), CELLS, tokenizer="char", max_tokens=110)
    slices = [sl for sl, _ in slices_of(chunks)]
    assert len(slices) > len(WIDE)
    for sl, following in pairwise(slices):
        if sl.row_start == following.row_start:
            cols = [0, *range(max(sl.col_start, 1), sl.col_end + 1)]
            rows = [[WIDE[row][col] for col in cols] for row in (0, sl.row_start)]
            rows.insert(1, ["-"] * len(cols))
            assert len("".join(f"| {' | '.join(row)} |\n" for row in rows)) > 110


def test_row_name_is_repeated_after_a_part_without_room_for_it():
    name, label = words(8, "name"), words(10, "label")
    grid = [["Key", label, "B"], [name, words(40, "v"), words(60, "w")]]
    chunks = split(make_doc(grid), CELLS)
    texts = [chunk.text for chunk in chunks]
    assert texts[0] == f"| Key |\n| - |\n| {name} |\n"
    assert all(text.startswith(f"| {label} |\n") for text in texts if "| v" in text)
    assert all(text.startswith(f"| Key | B |\n| - | - |\n| {name} | w") for text in texts if " w" in text)
    check_content(grid, chunks, "markdown", CELLS, 1)


def test_large_label_is_not_repeated_for_small_cells():
    label = words(20, "label")
    grid = [["Key", label, *(f"Metric {col}" for col in range(12))]]
    grid += [[f"item {row}", "x", *(f"val {row} {col}" for col in range(12))] for row in range(4)]
    chunks = split(make_doc(grid), CELLS)
    assert sum("label19" in chunk.text for chunk in chunks) == 1
    check_content(grid, chunks, "markdown", CELLS, 1)


def test_large_row_name_is_not_repeated_for_small_cells():
    grid = [WIDE[0], [words(20, "name"), *WIDE[1][1:]]]
    chunks = split(make_doc(grid), CELLS)
    assert sum("name19" in chunk.text for chunk in chunks) == 1
    check_content(grid, chunks, "markdown", CELLS, 1)


def test_caption_does_not_split_a_row_that_fits_without_it():
    grid = [["Name", "Notes"], ["a", words(16)], ["b", words(16)]]
    chunks = split(make_doc(grid, caption=words(20, "caption")), CELLS)
    assert chunks[0].text == words(20, "caption")
    assert [chunk.text for chunk in chunks[1:]] == [chunk.text for chunk in split(make_doc(grid), CELLS)]

    # Here some cells of the first row do fit with the caption, which is no reason to split the row.
    grid = [["Name", "A", "B"], *([[name, words(7), words(7)] for name in "abc"])]
    chunks = [chunk for chunk in split(make_doc(grid, caption=words(8, "caption")), CELLS) if chunk.text]
    assert [chunk.text for chunk in chunks[1:]] == [chunk.text for chunk in split(make_doc(grid), CELLS)]


@pytest.mark.parametrize(
    "grid",
    [
        [["K", words(22, "L"), "B"], [f"key {words(6, 'k')}", "", words(80, "b")]],
        [[words(14, "K"), words(22, "L"), "B"], ["", "", words(80, "b")]],
    ],
)
def test_caption_and_empty_cell_are_counted_together(grid):
    options = TableSplitOptions(strategy=CELLS, max_label_ratio=0.9)
    chunks = split(make_doc(grid, caption=words(14, "caption")), options)
    check_content(grid, chunks, "markdown", CELLS, 1)


def test_caption_that_holds_the_text_of_the_table():
    doc = make_doc([["Name"], [words(60, "e")]], caption=f"All of {words(60, 'e')} in a caption")
    chunks = [chunk for chunk in split(doc, CELLS, fmt="triplet") if chunk.text]
    assert chunks[0].text.startswith("All of e0")
    assert not chunks[0].meta.table_slices
    assert chunks[-1].text.endswith("e59")
    assert sum(chunk.text.count("e59") for chunk in chunks) == 2


@pytest.mark.parametrize("strategy", TableSplitStrategy)
def test_footnote_is_not_read_as_a_row(strategy):
    doc = make_doc([*NOTES[:3]], footnote="Dates are estimates.")
    texts = [chunk.text for chunk in split(doc, strategy)]
    assert texts[-1].endswith("|\n\nDates are estimates.")


def test_caption_and_footnote_are_written_once():
    doc = make_doc(NOTES, heading="Section", caption="Table 1: all items", footnote="Dates are estimates.")
    for strategy in TableSplitStrategy:
        chunks = split(doc, strategy)
        header = "| Name | Status |" if strategy == COLUMNS else "| Name | Status | Notes |"
        assert chunks[0].text.startswith(f"Table 1: all items\n\n{header}\n")
        assert chunks[-1].text.endswith("\n\nDates are estimates.")
        assert sum("Table 1" in chunk.text for chunk in chunks) == 1
        assert sum("estimates" in chunk.text for chunk in chunks) == 1
        assert all(chunk.meta.headings == ["Section"] for chunk in chunks)


def test_large_headings_are_left_out():
    doc = make_doc(NOTES, heading=words(20, "heading"))
    with pytest.warns(UserWarning, match="more than max_label_ratio=0.5 allows"):
        chunks = split(doc, CELLS)
    assert all(chunk.meta.headings is None for chunk in chunks if chunk.meta.table_slices)
    check_content(NOTES, chunks, "markdown", CELLS, 1)


def test_slices_are_not_part_of_the_context():
    doc = make_doc(NOTES, heading="Section")
    chunker = HybridChunker(tokenizer=make_tokenizer("wordpiece", 64), table_split=TableSplitOptions(strategy=CELLS))
    for chunk in chunker.chunk(doc):
        assert chunker.contextualize(chunk) == f"Section\n{chunk.text}"


def test_expanded_chunks_have_no_slices():
    doc = make_doc(NOTES)
    chunk = next(chunk for chunk in split(doc, CELLS) if chunk.meta.table_slices[-1].partial)
    provider = FORMATS["markdown"]
    expanded = TreeChunkExpander().expand(chunk, doc, provider.get_serializer(doc))
    assert "| gamma | ok | x |" in expanded.text
    assert expanded.meta.table_slices is None
    assert chunk.meta.table_slices

    doc.add_page(page_no=1, size=Size(width=100, height=100))
    box = BoundingBox(l=0, t=0, r=1, b=1)
    doc.tables[0].prov = [ProvenanceItem(page_no=1, bbox=box, charspan=(0, 0))]
    chunk = next(chunk for chunk in split(doc, CELLS) if chunk.meta.table_slices[-1].partial)
    expanded = PageChunkExpander().expand(chunk, doc, provider.get_serializer(doc))
    assert "| gamma | ok | x |" in expanded.text
    assert expanded.meta.table_slices is None


def test_merged_chunks_keep_all_slices():
    alone = split(make_doc(NOTES), CELLS, merge_peers=False)
    merged = split(make_doc(NOTES), CELLS, merge_peers=True)
    assert len(merged) < len(alone)
    assert [sl for sl, _ in slices_of(merged)] == [sl for sl, _ in slices_of(alone)]


def test_slices_survive_json():
    chunk = split(make_doc(NOTES), CELLS)[2]
    again = DocChunk.model_validate(chunk.export_json_dict())
    assert again.meta.table_slices == chunk.meta.table_slices
    assert again.meta.table_slices[0].char_end is not None


def test_name_of_a_split_row_belongs_to_its_first_part():
    first, second = split(make_doc(NOTES), CELLS)[1:3]
    assert [(sl.col_start, sl.col_end) for sl in first.meta.table_slices] == [(0, 2)]
    assert [(sl.col_start, sl.col_end) for sl in second.meta.table_slices] == [(2, 3)]

    # The name is not next to the first cell with a value, or that cell is cut.
    chunk = split(make_doc([["Name", "Notes"], ["a", words(90)]]), CELLS)[0]
    name, value = chunk.meta.table_slices
    assert (name.col_start, name.col_end, name.partial) == (0, 1, False)
    assert (value.col_start, value.col_end, value.partial, value.char_start) == (1, 2, True, 0)


# --------------------------------------------------------------- unusual tables


@pytest.mark.parametrize("fmt", FORMATS)
@pytest.mark.parametrize("strategy", TableSplitStrategy)
@pytest.mark.parametrize(
    "grid",
    [
        pytest.param([["Header"], *([f"value {row} {words(4)}"] for row in range(12))], id="one-column"),
        pytest.param([["Header"], [words(200)]], id="one-cell"),
        pytest.param([[words(30, f"h{col}x") for col in range(5)]], id="header-only"),
        pytest.param([["A", "B"], ["a", "x" * 900], ["b", "漢字" * 200], ["c", "👩‍👩‍👧‍👦" * 40]], id="no-whitespace"),
        pytest.param([["A", "B", "C"], *([["", "", ""]] * 60)], id="blank"),
        pytest.param([["A", "B"], ["a", "x|y " * 90], ["b", "\\" * 80], ["c", "a\\|b\n" * 60]], id="escapes"),
        pytest.param([[words(60, "k"), words(60, "h")], [words(60, "n"), words(60, "v")]], id="all-large"),
    ],
)
def test_unusual_tables(grid, strategy, fmt):
    chunks = split(make_doc(grid), strategy, fmt=fmt)
    assert chunks
    if len(grid) > 1:
        check_content(grid, chunks, fmt, strategy, 1)
    else:
        text = squash("".join(chunk.text for chunk in chunks))
        assert all(f"h{col}x29" in text for col in range(5))


@pytest.mark.parametrize("fmt", ["markdown", "padded"])
def test_cells_that_the_serializer_breaks_into_rows(fmt):
    """`tabulate` writes a cell with these characters as several rows, so the cells cannot be told from the text.

    It also drops the end of such a cell, so the chunks are compared with the
    serialized table and not with the cell.
    """
    grid = [["A", "B"], ["a", " ".join(f"one{idx}\u2028two{idx}\x0bthree{idx}\r\nfour{idx}" for idx in range(30))]]
    doc = make_doc(grid)
    with pytest.warns(UserWarning, match="does not tell the cells"):
        chunks = split(doc, CELLS, fmt=fmt)
    assert len(chunks) > 1
    assert all(chunk.meta.table_slices is None for chunk in chunks)
    lines = FORMATS[fmt].get_serializer(doc).serialize(item=doc.tables[0]).text.splitlines()
    assert [line for chunk in chunks for line in chunk.text.splitlines()[2:]] == lines[2:]


def test_label_is_not_later_than_the_cells_of_its_column():
    """A header that is too large to repeat must not turn up on a later part, where it happens to fit."""
    grid = [["Name", words(9, "label")], ["a", words(40, "v")], ["b", "x"]]
    for strategy in TableSplitStrategy:
        options = TableSplitOptions(strategy=strategy, max_label_ratio=0.3)
        chunks = split(make_doc(grid), options)
        text = "".join(chunk.text for chunk in chunks)
        assert text.index("label8") < text.index("v0"), strategy


def test_footnote_is_not_taken_for_a_row():
    """Upstream PR 1074: a footnote made the column split lose all but the first column."""
    chunks = split(make_doc(WIDE, footnote="Dates are estimates."), COLUMNS)
    text = "".join(chunk.text for chunk in chunks)
    assert all(f"Metric {col} " in text for col in range(12))


def test_triplets_do_not_become_markdown():
    """Upstream issue 931: the column split wrapped triplets in Markdown rows."""
    for strategy in TableSplitStrategy:
        assert not any("|" in chunk.text for chunk in split(make_doc(NOTES), strategy, fmt="triplet"))


def test_rich_cells():
    doc = make_doc(NOTES)
    data = doc.tables[0].data
    group = doc.add_text(label=DocItemLabel.TEXT, text=words(80, "rich"), parent=doc.tables[0])
    cell = data.table_cells[8]
    data.table_cells[8] = RichTableCell(**cell.model_dump(), ref=group.get_ref())
    for fmt in FORMATS:
        chunks = split(doc, CELLS, fmt=fmt)
        parts = [chunk.text for sl, _ in slices_of(chunks) for chunk in chunks if [sl] == chunk.meta.table_slices]
        text = " ".join(parts)
        assert all(f"rich{idx}" in text for idx in range(80))


def test_row_that_spans_columns_does_not_change_the_row_name():
    """A title above a group of rows is often marked as a row header of several columns."""
    doc = make_doc(WIDE, row_headers=1)
    data = doc.tables[0].data
    data.table_cells = [
        cell for cell in data.table_cells if cell.start_row_offset_idx != 1 or cell.start_col_offset_idx in (0, 4)
    ]
    title = next(c for c in data.table_cells if (c.start_row_offset_idx, c.start_col_offset_idx) == (1, 0))
    title.col_span, title.end_col_offset_idx = 4, 4
    chunks = split(doc, CELLS)
    assert all(chunk.text.startswith("| Key | Metric ") for chunk in chunks)
    assert all("| item 2 |" in chunk.text for chunk in chunks if "val 2 " in chunk.text)


def test_spanning_cells_are_in_each_row():
    doc = make_doc(WIDE)
    data = doc.tables[0].data
    data.table_cells = [
        cell for cell in data.table_cells if not (cell.start_col_offset_idx == 0 and cell.start_row_offset_idx == 2)
    ]
    first = next(c for c in data.table_cells if (c.start_row_offset_idx, c.start_col_offset_idx) == (1, 0))
    first.row_span, first.end_row_offset_idx = 2, 3
    grid = [row[:] for row in WIDE]
    grid[2][0] = grid[1][0]
    check_content(grid, split(doc, CELLS), "markdown", CELLS, 1)


def test_character_that_does_not_fit():
    class TwoPerChar(FakeTokenizer):
        def count_tokens(self, text: str) -> int:
            return 2 * len(text)

    chunker = HybridChunker(
        tokenizer=TwoPerChar(max_tokens=1), serializer_provider=FORMATS["triplet"], table_split={"strategy": "cells"}
    )
    with pytest.raises(ValueError, match="cannot fit within the token budget"):
        list(chunker.chunk(make_doc([["A", "B"], ["a", "b"]])))


@pytest.mark.parametrize("strategy", TableSplitStrategy)
def test_labels_give_way_to_a_character_that_needs_the_room(strategy):
    class LongCharTokenizer(FakeTokenizer):
        def count_tokens(self, text: str) -> int:
            return len(text) + 19 * text.count("#")

    grid = [["Name", words(5, "h")], ["a", "#" * 5]]
    chunker = HybridChunker(
        tokenizer=LongCharTokenizer(max_tokens=50),
        serializer_provider=FORMATS["markdown"],
        table_split=TableSplitOptions(strategy=strategy, max_label_ratio=0.9),
        merge_peers=False,
    )
    chunks = list(chunker.chunk(make_doc(grid)))
    assert all(chunker.tokenizer.count_tokens(chunk.text) <= 50 for chunk in chunks)
    check_content(grid, chunks, "markdown", ANYWHERE, 1)


# ---------------------------------------------------------- formats without a layout


def test_format_without_cells_is_cut_as_lines():
    chunker = HybridChunker(
        tokenizer=make_tokenizer("wordpiece", 100),
        serializer_provider=SerializerProvider(HTMLTableSerializer()),
        table_split=TableSplitOptions(strategy=CELLS),
        merge_peers=False,
    )
    with pytest.warns(UserWarning, match="HTMLTableSerializer does not tell the cells"):
        chunks = list(chunker.chunk(make_doc(NOTES)))
    assert all(chunker.tokenizer.count_tokens(chunker.contextualize(chunk)) <= 100 for chunk in chunks)
    assert all(chunk.text.startswith("<table><tbody><tr><th>Name</th>") for chunk in chunks)
    assert all(chunk.meta.table_slices is None for chunk in chunks)
    text = "".join(chunk.text for chunk in chunks)
    assert all(re.search(rf"\bn{idx}\b", text) for idx in range(80))


def test_changed_output_of_a_subclass_is_not_replaced():
    """A subclass that changes the text must not get the text of its base class back."""

    class Shouting(TripletTableSerializer):
        def serialize(self, **kwargs):
            res = super().serialize(**kwargs)
            res.text = res.text.upper()
            return res

    class Framed(TripletTableSerializer):
        def serialize(self, **kwargs):
            res = super().serialize(**kwargs)
            res.text = f"Table: {res.text}."
            return res

    doc = make_doc(NOTES)
    chunker = HybridChunker(
        tokenizer=make_tokenizer("wordpiece", 64),
        serializer_provider=SerializerProvider(Framed()),
        table_split=TableSplitOptions(strategy=CELLS),
        merge_peers=False,
    )
    chunks = list(chunker.chunk(doc))
    assert "".join(chunk.text for chunk in chunks).startswith("Table: alpha, Status = ok")
    check_content(NOTES, chunks, "triplet", CELLS, 1)

    class Marked(MarkdownTableSerializer):
        def serialize(self, **kwargs):
            res = super().serialize(**kwargs)
            res.text = res.text.replace("ok", "**ok**")
            return res

    for serializer, expected in ((Shouting(), "ALPHA, STATUS = OK"), (Marked(), "| alpha | **ok** | short |")):
        chunker = HybridChunker(
            tokenizer=make_tokenizer("wordpiece", 64),
            serializer_provider=SerializerProvider(serializer),
            table_split=TableSplitOptions(strategy=CELLS),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            text = "".join(chunk.text for chunk in chunker.chunk(make_doc(NOTES)))
        assert expected in text


def test_escaped_pipes_stay_whole():
    grid = [["A", "B"], ["a", "x|yz" * 200]]
    chunks = split(make_doc(grid), CELLS)
    assert len(chunks) > 4
    for chunk in chunks:
        assert not re.search(r"[&#]|124", chunk.text.replace("&#124;", "")), chunk.text


@pytest.mark.parametrize(
    ("text", "end", "expected"),
    [
        ("one two three", 9, 7),
        ("one two three", 7, 7),
        ("onetwothree", 5, 5),
        ("  onetwo", 5, 5),
        ("one\ttwo\nthree", 9, 7),
        ("ab&#124;cd", 5, 2),
        ("ab&#124;cd", 8, 8),
        ("AT&T-and-more", 3, 3),
        ("&#124;cd", 3, 3),
        (r"ab\|cd", 3, 2),
        (r"ab\\|cd", 4, 4),
    ],
)
def test_find_cut(text, end, expected):
    assert _find_cut(text, 0, end) == expected


class PlainLayout(TableLayout):
    """A layout whose cells are not stripped, as a custom table serializer may have."""

    def render(self, *, header, rows, has_key):
        return "\n".join("\t".join(cells) for cells in [*([header] if header else []), *rows])


def split_layout(layout: TableLayout, count, budget: int, strategy: TableSplitStrategy = CELLS):
    return TableSplitter(
        layout=layout,
        options=TableSplitOptions(strategy=strategy),
        repeat_header=True,
        count=count,
        count_bare=count,
        budget=budget,
        table_ref="#/tables/0",
    ).split()


def test_no_part_is_only_whitespace():
    cell = f"{words(20)}{' ' * 400}"
    pieces = split_layout(PlainLayout(rows=[["a", cell]], key_cols=1), len, 100)
    assert all(piece.text.removeprefix("a\t").strip() for piece in pieces)
    assert pieces[-1].table_slices[-1].char_end == len(cell)


@pytest.mark.parametrize("strategy", TableSplitStrategy)
def test_whitespace_that_fills_chunks_is_skipped(strategy):
    grid = [["Name", "Notes"], ["a", f"{words(30)}{' ' * 5000}{words(30, 'more')}"]]
    chunks = split(make_doc(grid), strategy, tokenizer="char")
    for chunk in chunks:
        if chunk.meta.table_slices[0].row_start == 0:
            continue  # only the header
        body = chunk.text.removeprefix("| Name | Notes |\n| - | - |\n").strip().removeprefix("| a |")
        assert body.strip("| \n"), repr(chunk.text)
    check_content(grid, chunks, "markdown", ANYWHERE, 1)


def test_skipped_whitespace_belongs_to_a_part():
    cell = f"{words(20)}{' ' * 400}{words(20, 'more')}"
    pieces = split_layout(PlainLayout(rows=[["a", cell]], key_cols=1), len, 100)
    parts = [piece.table_slices[-1] for piece in pieces]
    assert [parts[0].char_start, parts[-1].char_end] == [0, len(cell)]
    assert all(left.char_end == right.char_start for left, right in pairwise(parts))


def test_text_after_a_custom_table_is_joined_as_it_is():
    layout = PlainLayout(rows=[["a", "b" * 60], ["c", "d" * 60]], postamble="\t</table>")
    assert split_layout(layout, len, 100)[-1].text == f"c\t{'d' * 60}\t</table>"


def test_characters_that_only_fit_together():
    """Three characters are one token, but each of them alone is 20."""

    def count(text: str) -> int:
        whole = text.count("abc")
        return whole + 20 * (len(text) - 3 * whole)

    pieces = split_layout(PlainLayout(rows=[["abc" * 7]]), count, 1)
    assert [piece.text for piece in pieces] == ["abc"] * 7


def test_cut_is_not_moved_to_whitespace_if_the_shorter_text_has_more_tokens():
    """The two words are one token together, but each of their letters alone is 20."""

    def count(text: str) -> int:
        whole = text.count("ab cd")
        return whole + 20 * (len(text) - 5 * whole)

    pieces = split_layout(PlainLayout(rows=[["ab cd" * 3]]), count, 1)
    assert [piece.text for piece in pieces] == ["ab cd"] * 3


def test_long_text_with_few_tokens_is_not_split():
    grid = [["Name", "Notes"], ["a", " ".join(["y" * 3000] * 3)], ["b", words(60)]]

    class WordTokenizer(FakeTokenizer):
        def count_tokens(self, text: str) -> int:
            return len(text.split())

    chunker = HybridChunker(
        tokenizer=WordTokenizer(max_tokens=40),
        serializer_provider=FORMATS["markdown"],
        table_split={"strategy": "cells"},
    )
    slices = [sl for sl, _ in slices_of(list(chunker.chunk(make_doc(grid))))]
    assert (slices[0].row_start, slices[0].row_end, slices[0].partial) == (1, 2, False)


def test_split_markdown_row():
    assert _split_markdown_row("| a | b |") == ["a", "b"]
    assert _split_markdown_row("|  |  |") == ["", ""]
    assert _split_markdown_row(r"| a\|b | c |") == [r"a\|b", "c"]
    assert _split_markdown_row(r"| a\\| c |") == [r"a\\", "c"]
    assert _split_markdown_row(r"| a \| c |") == [r"a \| c"]


def test_long_words_that_are_one_token_do_not_split_a_row():
    """WordPiece has one token for a word of more than 100 characters, but many for a part of it."""
    row = ["a", " ".join("zq" * 74 for _ in range(19))]
    chunks = split(make_doc([["Name", "Notes"], row, ["b", words(60)]]), CELLS)
    assert f"| a | {row[1]} |\n" in chunks[0].text


def test_option_is_not_ignored_silently():
    class OtherSerializer(BaseDocSerializer):
        """Passes everything on, but is not a `DocSerializer`."""

        def __init__(self, inner):
            self.inner = inner

        def serialize(self, **kwargs):
            return self.inner.serialize(**kwargs)

        def get_excluded_refs(self, **kwargs):
            return self.inner.get_excluded_refs(**kwargs)

        def __getattr__(self, name):
            return getattr(self.inner, name)

    for name in OtherSerializer.__abstractmethods__:
        setattr(OtherSerializer, name, lambda self, *args, _name=name, **kw: getattr(self.inner, _name)(*args, **kw))
    OtherSerializer.__abstractmethods__ = frozenset()

    class Provider(ChunkingSerializerProvider):
        def get_serializer(self, doc):
            return OtherSerializer(FORMATS["markdown"].get_serializer(doc))

    chunker = HybridChunker(
        tokenizer=make_tokenizer("wordpiece", 64), serializer_provider=Provider(), table_split={"strategy": "cells"}
    )
    with pytest.warns(UserWarning, match="table_split is ignored"):
        assert list(chunker.chunk(make_doc(NOTES)))


# --------------------------------------------------------------------- unchanged default


@pytest.mark.parametrize("fmt", FORMATS)
def test_option_does_not_change_tables_that_fit(fmt):
    doc = make_doc(NOTES, heading="Section", caption="Table 1", footnote="Estimates.")
    kwargs = {"tokenizer": make_tokenizer("wordpiece", 2000), "serializer_provider": FORMATS[fmt]}
    default = list(HybridChunker(**kwargs).chunk(doc))
    for strategy in TableSplitStrategy:
        assert list(HybridChunker(**kwargs, table_split={"strategy": strategy}).chunk(doc)) == default


def test_default_does_not_use_the_splitter(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("the splitter was used")

    monkeypatch.setattr(HybridChunker, "_split_table", fail)
    chunker = HybridChunker(tokenizer=make_tokenizer("wordpiece", 64), serializer_provider=FORMATS["markdown"])
    chunks = list(chunker.chunk(make_doc(NOTES)))
    assert len(chunks) > 1
    assert all("table_slices" not in chunk.export_json_dict()["meta"] for chunk in chunks)


# ------------------------------------------------------------------------ work and size


def test_work_grows_linearly_with_one_cell():
    """Counts tokenized characters instead of the time, so that machine load cannot fail it."""

    class Meter(CharTokenizer):
        chars: int = 0

        def count_tokens(self, text: str) -> int:
            self.chars += len(text)
            return len(re.findall(r"\w+|[^\w\s]", text))

    def work(num_words: int) -> int:
        tokenizer = Meter(max_tokens=64)
        chunker = HybridChunker(tokenizer=tokenizer, table_split={"strategy": "cells"}, merge_peers=False)
        doc = make_doc([["Name", "Notes"], ["alpha", words(num_words)]])
        chunker_input = list(chunker._inner_chunker.chunk(doc))
        tokenizer.chars = 0
        for chunk in chunker_input:
            chunker._split_using_plain_text(chunk, chunker.serializer_provider.get_serializer(doc))
        return tokenizer.chars

    assert work(40_000) < 2.3 * work(20_000)


# ----------------------------------------------------------------------- random tables


def random_cell(rng: random.Random, blank: float) -> str:
    if rng.random() < blank:
        return ""
    kind = rng.random()
    if kind < 0.7:
        return words(rng.randint(1, 4), rng.choice(["ab", "Zeta-", "7.", "µ"]))
    if kind < 0.85:
        return words(rng.randint(5, 90), rng.choice(["w", "long.", "über"]))
    if kind < 0.9:
        return rng.choice(["x", "漢", "é", "👍🏽", "-", "\\"]) * rng.randint(1, 150)
    return rng.choice(["a|b ", "c\nd ", "\\| ", "e\u2028f ", "&amp; ", "  g  "]) * rng.randint(1, 40)


def random_case(seed: int) -> dict[str, Any]:
    rng = random.Random(seed)
    num_cols = rng.choice([1, 2, 3, 5, 9, 20])
    blank = rng.choice([0.0, 0.15, 0.15, 0.7, 0.7, 1.0])
    grid = [[random_cell(rng, blank) for _ in range(num_cols)] for _ in range(rng.randint(2, 14))]
    header_rows = rng.choice([0, 1, 1, 1])
    guard = None
    if rng.random() < 0.4:
        guard = TableSplitGuard(
            strategy=rng.choice([ROWS, CELLS, ANYWHERE]),
            max_cell_ratio=rng.choice([None, 0.3, 1.0]),
            max_row_ratio=rng.choice([0.5, 2.0]),
        )
    return {
        "grid": grid,
        "header_rows": header_rows,
        "doc": make_doc(
            grid,
            header_rows=header_rows,
            row_headers=rng.choice([0, 0, 1, 2]) if header_rows else 0,
            heading=rng.choice(["", "Section", words(rng.randint(1, 20), "heading")]),
            caption=rng.choice(["", "Table 1: things", words(rng.randint(1, 40), "caption")]),
            footnote=rng.choice(["", "Estimates.", words(rng.randint(1, 40), "note")]),
        ),
        "options": TableSplitOptions(
            strategy=rng.choice(list(TableSplitStrategy)),
            guard=guard,
            repeat_row_name=rng.random() < 0.8,
            max_label_ratio=rng.choice([0.1, 0.5, 0.5, 0.7, 0.9]),
        ),
        "fmt": rng.choice(list(FORMATS)),
        "max_tokens": rng.choice([24, 40, 64, 150]),
        "repeat_table_header": rng.random() < 0.8,
        "merge_peers": rng.random() < 0.5,
    }


def check_random_case(seed: int, tokenizer: str) -> None:
    case = random_case(seed)
    grid, doc, header_rows = case.pop("grid"), case.pop("doc"), case.pop("header_rows")
    with warnings.catch_warnings(record=True) as issued:
        warnings.simplefilter("always")
        chunks = split(doc, case.pop("options"), tokenizer=tokenizer, **case)
    if any(isinstance(item, SectionHeaderItem) for item in doc.texts):
        assert chunks or issued, "the section is missing"
        if not any("chunks of this table will not have them" in str(warning.message) for warning in issued):
            assert all(chunk.meta.headings for chunk in chunks)
    if not any(chunk.meta.table_slices for chunk in chunks):
        return  # the table fits
    options = random_case(seed)["options"]
    strategies = {options.strategy, *([options.guard.strategy] if options.guard else [])}
    strategy = next((s for s in (COLUMNS, ANYWHERE) if s in strategies), CELLS)
    if COLUMNS not in strategies and ROWS in strategies:
        strategy = ANYWHERE  # a row can be cut
    check_content(grid, chunks, case["fmt"], strategy, header_rows)
    text = squash("".join(chunk.text for chunk in chunks))
    for item in doc.texts:
        if item.label in (DocItemLabel.CAPTION, DocItemLabel.FOOTNOTE):
            assert text.count(squash(item.text)) == 1


@pytest.mark.parametrize("tokenizer", TOKENIZERS)
def test_random_tables(tokenizer):
    for seed in range(60):
        try:
            check_random_case(seed, tokenizer)
        except AssertionError as err:
            raise AssertionError(f"seed {seed} with {tokenizer}: {err}") from err


def test_heading_that_only_the_chunk_of_the_caption_has_is_not_folded_away():
    """A heading that is too large for the chunks of the table stays in the chunk without text."""
    heading = words(14, "heading")
    doc = make_doc(
        [["A", "B"], *[[words(6, "a"), words(6, "b")] for _ in range(12)]], heading=heading, caption="Caption"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chunks = split(doc, TableSplitOptions(strategy=CELLS, max_label_ratio=0.1), max_tokens=80)
    assert any(chunk.meta.headings == [heading] for chunk in chunks)
