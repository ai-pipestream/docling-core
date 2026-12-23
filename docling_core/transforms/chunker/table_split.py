# Copyright © Docling a Series of LF Projects, LLC
# For web site terms of use, trademark policy and other project policies please see https://lfprojects.org.

"""Split tables that are larger than a chunk."""

import re
from collections.abc import Callable, Sequence
from enum import Enum
from heapq import nlargest
from itertools import groupby, pairwise
from typing import Annotated, NamedTuple

from pydantic import BaseModel, ConfigDict, Field, model_validator
from typing_extensions import Self, override

from docling_core.transforms.chunker.doc_chunk import TableSlice
from docling_core.transforms.serializer.base import BaseTableSerializer, TableLayout


class TableSplitStrategy(str, Enum):
    """What to do with a table row that does not fit in a chunk together with the table header.

    Rows that do fit are kept whole, except by ``COLUMNS``. As many of them as
    possible are packed into each chunk.
    """

    ROWS = "rows"
    """Keep the row whole and leave out the header. A row that is too large even so is cut as text.

    The default table format of the chunker writes the labels next to each value, so they cannot be
    left out there. The row is then cut as text, as with ``ANYWHERE``.
    """

    COLUMNS = "columns"
    """Split the whole table into groups of columns, so that its rows fit. Each group repeats the row names."""

    CELLS = "cells"
    """Split only this row, between cells. Each part repeats the row name and the labels of its columns."""

    ANYWHERE = "anywhere"
    """Cut the text of the row wherever the chunk is full, and repeat the header if it is small enough."""


class TableSplitGuard(BaseModel):
    """Handles pathological rows with a strategy of their own.

    The guard looks only at rows that do not fit in a chunk. With
    ``TableSplitStrategy.COLUMNS`` it also keeps such a row from deciding how
    the rest of the table is split.
    """

    model_config = ConfigDict(extra="forbid")

    strategy: Annotated[
        TableSplitStrategy,
        Field(description="How to split a pathological row. `COLUMNS` is not possible for a single row."),
    ]
    max_cell_ratio: Annotated[
        float | None,
        Field(
            gt=0, description="A row is pathological if one of its cells has more than this many times `max_tokens`."
        ),
    ] = None
    max_row_ratio: Annotated[
        float | None,
        Field(gt=0, description="A row is pathological if all of it has more than this many times `max_tokens`."),
    ] = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.strategy == TableSplitStrategy.COLUMNS:
            raise ValueError("A guard splits single rows, so its strategy cannot be COLUMNS. Use CELLS instead.")
        if self.max_cell_ratio is None and self.max_row_ratio is None:
            raise ValueError("A guard needs max_cell_ratio, max_row_ratio or both.")
        return self


class TableSplitOptions(BaseModel):
    """How to split tables that are larger than a chunk.

    The tokenizer and the size of a chunk are not set here. They come from the chunker.
    """

    model_config = ConfigDict(extra="forbid")

    strategy: Annotated[
        TableSplitStrategy,
        Field(description="What to do with a row that does not fit in a chunk together with the table header."),
    ]
    guard: Annotated[
        TableSplitGuard | None,
        Field(description="Handles pathological rows with a strategy of their own. Off by default."),
    ] = None
    repeat_row_name: Annotated[
        bool,
        Field(
            description=(
                "Whether each part of a split row repeats the row name. In Markdown, this is the leading cells marked "
                "as row headers, or else the first cell. The default table format of the chunker writes the first "
                "cell next to each value, so there it is repeated in any case."
            )
        ),
    ] = True
    max_label_ratio: Annotated[
        float,
        Field(
            gt=0,
            lt=1,
            description=(
                "The share of `max_tokens` that the header, a label or a row name may take to be repeated in the "
                "parts of a split row. Section headings and markup in the same chunk count towards it. Above it, it "
                "is written once instead, so that it cannot crowd out the values. Headings that are above it on "
                "their own are left out of the chunks of the table, with a warning."
            ),
        ),
    ] = 0.5


class LineTableLayout(TableLayout):
    """A table that can only be split as lines: each row is one cell, and the header is one label."""

    @classmethod
    def from_text(cls, *, table_text: str, table_serializer: BaseTableSerializer) -> Self:
        """Find the lines that the table serializer reports in the text, and keep all text between them."""
        header_lines, body_lines = table_serializer.get_header_and_body_lines(table_text=table_text)
        starts: list[int] = []
        pos = 0
        for line in [*header_lines, *body_lines]:
            start = table_text.find(line, pos)
            if start < 0:
                # The serializer changed the lines, so they do not tell where to split.
                return cls(rows=[[line] for line in table_text.splitlines(True)])
            starts.append(start)
            pos = start + len(line)
        if not body_lines:
            return cls(rows=[[line] for line in table_text.splitlines(True)])
        body_starts = [*starts[len(header_lines) :], len(table_text)]
        return cls(
            preamble=table_text[: starts[0]],
            header=[table_text[starts[0] : body_starts[0]]] if header_lines else None,
            rows=[[table_text[start:end]] for start, end in pairwise(body_starts)],
        )

    @override
    def render(self, *, header: list[str] | None, rows: list[list[str]], has_key: bool) -> str:
        """Write the header text, if given, and the lines."""
        return "".join([*(header or []), *(row[0] for row in rows)])


class TablePiece(NamedTuple):
    """A part of a table that fits in a chunk."""

    text: str
    table_slices: list[TableSlice]
    """Empty for text outside of the table grid, and if the position is not known."""


class NoRoomError(ValueError):
    """Not even one character fits in a chunk."""


class _Mark(NamedTuple):
    """A point in the output to go back to."""

    num_pieces: int
    lead: str
    shown: frozenset[int]
    late: frozenset[int]


# Search steps that follow the estimate before the search falls back to halving.
_GUIDED_STEPS = 5

# How many of the longest rows are measured to find the width of a group of columns.
_NUM_MEASURED_ROWS = 8

# An HTML entity, e.g. the `&#124;` that Markdown tables have for a pipe.
_ENTITY_RE = re.compile(r"&(#\d{1,7}|#[xX][0-9a-fA-F]{1,6}|[a-zA-Z]\w{1,8});")


class TableSplitter:
    """Splits one table into parts that fit in a chunk.

    Token counts do not add up: the count of two joined texts can be larger or
    smaller than the sum. So each part is counted as the complete text that ends
    up in the chunk, before it is accepted. Estimates only decide what to try next.

    Args:
        layout: The cells of the table.
        options: How to split the table.
        repeat_header: Whether every part shows the labels of its columns. If
            not, only the first part with a column does.
        count: Counts the tokens of a chunk with the given text, including its context.
        count_bare: Counts the tokens of a text on its own.
        budget: The largest number of tokens in a chunk.
        table_ref: The reference of the table, for the metadata.
    """

    def __init__(
        self,
        *,
        layout: TableLayout,
        options: TableSplitOptions,
        repeat_header: bool,
        count: Callable[[str], int],
        count_bare: Callable[[str], int],
        budget: int,
        table_ref: str,
    ) -> None:
        self._layout = layout
        self._options = options
        self._count = count
        self._count_bare = count_bare
        self._budget = budget
        self._table_ref = table_ref

        self._rows = layout.rows
        self._num_cols = len(layout.rows[0]) if layout.rows else len(layout.header or [])
        self._has_cells = not isinstance(layout, LineTableLayout)
        self._inline = layout.inline_labels
        # The inline labels are part of what the serializer writes, so they are not optional.
        self._repeat_header = repeat_header or self._inline
        self._repeat_key = options.repeat_row_name or self._inline
        self._key_cols = layout.key_cols
        self._max_label_tokens = int(options.max_label_ratio * budget)
        # Above this many characters, a text is first checked by its head. It avoids
        # tokenizing megabytes to learn that they do not fit in a few hundred tokens.
        self._window = max(2048, 16 * budget)

        self._pieces: list[TablePiece] = []
        self._lead = ""
        self._shown: set[int] = set()
        self._late: set[int] = set()
        self._label_fits: dict[int, bool] = {}
        self._pathological: dict[int, bool] = {}

    def split(self) -> list[TablePiece]:
        """Split the table.

        Returns:
            The parts, in the order of the table. Together they hold all of its text.

        Raises:
            NoRoomError: If a single character does not fit in a chunk.
        """
        first: set[int] = set()
        if self._options.strategy == TableSplitStrategy.ROWS and self._rows and not self._inline:
            if not self._row_fits(0) and self._strategy_for(0, self._options.strategy) == TableSplitStrategy.ROWS:
                # The table starts with a row that leaves out the header.
                first = self._visible_labels()
        while True:
            self._run(first)
            missing = (self._visible_labels() - self._shown) | self._late
            if not missing:
                return self._pieces
            # The parts had no room for these labels when they were first needed.
            # Start again and write them on their own first.
            first |= missing

    def _run(self, labels_first: set[int]) -> None:
        self._pieces = []
        self._shown = set()
        self._late = set()
        self._lead = self._layout.preamble if self._layout.preamble.strip() else ""
        if labels_first:
            self._emit_labels(sorted(labels_first))
        if self._options.strategy == TableSplitStrategy.COLUMNS and self._has_cells:
            self._split_table_by_columns()
        else:
            self._pack_rows(0, len(self._rows), strategy=self._options.strategy)
        self._flush_lead()
        self._emit_tail()

    # ------------------------------------------------------------------ text

    def _render(self, start: int, stop: int, cols: tuple[int, int], *, labels: bool, key: bool) -> str:
        """Write rows [start, stop) with the columns in `cols`, after the key columns if `key` is set.

        Returns an empty text if all of these cells and labels are blank.
        """
        key_cols = self._key_cols if key else 0
        first, last = cols
        if first == key_cols and last == self._num_cols:
            header, rows = self._layout.header, self._rows[start:stop]
        else:
            header = self._layout.header and [*self._layout.header[:key_cols], *self._layout.header[first:last]]
            rows = [[*row[:key_cols], *row[first:last]] for row in self._rows[start:stop]]
        return self._render_texts(header if labels else None, rows, key)

    def _render_cell(self, row: int, col: int, text: str, *, labels: bool, key: bool) -> str:
        """Write one cell with the given text in place of its own."""
        key_cols = self._key_cols if key else 0
        header = self._layout.header and [*self._layout.header[:key_cols], self._layout.header[col]]
        cells = [*self._rows[row][:key_cols], text]
        return self._render_texts(header if labels else None, [cells], key)

    def _render_texts(self, header: list[str] | None, rows: list[list[str]], has_key: bool) -> str:
        """Write some labels and cells, or nothing if there would only be markup."""
        if not any(text.strip() for texts in [header or [], *rows] for text in texts):
            return ""
        return self._layout.render(header=header, rows=rows, has_key=has_key)

    @property
    def _all_cols(self) -> tuple[int, int]:
        return self._key_cols, self._num_cols

    # ---------------------------------------------------------------- tokens

    def _tokens(self, text: str) -> int:
        """Count the tokens of a chunk with this text.

        For a long text that clearly does not fit, this is an estimate above the budget.
        """
        if len(text) > self._window:
            # Half a word can take more tokens than all of it.
            space = text.rfind(" ", self._window // 2, self._window)
            head = self._count(text[: space if space > 0 else self._window])
            # The margin allows for tokens that change where the text is cut.
            if head > self._budget + 2:
                return head * len(text) // self._window
        return self._count(text)

    def _fits(self, text: str) -> bool:
        return self._tokens(text) <= self._budget

    def _row_fits(self, row: int) -> bool:
        return self._fits(self._render(row, row + 1, self._all_cols, labels=True, key=self._key_cols > 0))

    def _search(self, size: int, tokens_of: Callable[[int], int], hint: int, *, slack: int = 0) -> int:
        """Find how many units fit.

        Args:
            size: The number of units there are.
            tokens_of: Counts the tokens with this many units.
            hint: The number of units to try first.
            slack: Stop when the result is at most ``result // slack`` units
                below the largest one. 0 finds the largest.

        Returns:
            A number of units that was counted and fits, or 0.
        """
        fits, too_many = 0, size + 1
        guess = min(max(hint, 1), size)
        last: tuple[int, int] | None = None
        steps = 0
        while too_many - fits > 1 + (fits // slack if slack else 0):
            tokens = tokens_of(guess)
            if tokens <= self._budget:
                fits = guess
            else:
                too_many = guess
            steps += 1
            if steps <= _GUIDED_STEPS:
                if last is not None and last[0] != guess and last[1] != tokens:
                    # Follow the line through the last two counts, which leaves out the labels.
                    step = (guess - last[0]) / (tokens - last[1])
                else:
                    step = guess / max(tokens, 1)
                last = (guess, tokens)
                guess = int(guess + (self._budget - tokens) * step)
            else:
                guess = (fits + too_many) // 2
            if too_many > size:
                guess = min(guess if steps <= _GUIDED_STEPS else 2 * fits, 8 * fits)
            guess = min(max(guess, fits + 1), too_many - 1)
        return fits

    # ---------------------------------------------------------------- output

    def _emit(self, text: str, slices: list[TableSlice], cols: Sequence[int] = (), *, labels: bool) -> None:
        """Add a part that is known to fit after the pending lead.

        A part without text is left out. This happens to blank cells without a row name, if
        their labels are too large to be repeated.

        Args:
            text: The text of the part.
            slices: The position of the part.
            cols: The columns that the part has text from.
            labels: Whether the part shows the labels of these columns.
        """
        if not text.strip():
            return
        self._pieces.append(TablePiece(self._lead + text, slices))
        self._lead = ""
        if labels:
            self._shown.update(cols)
        else:
            header = self._layout.header or []
            self._late.update(col for col in cols if col not in self._shown and header and header[col].strip())

    def _slices(
        self,
        rows: tuple[int, int],
        *cols: tuple[int, int],
        partial: bool = False,
        chars: tuple[int, int] | None = None,
    ) -> list[TableSlice]:
        """Describe body rows and ranges of columns by their position in the table grid.

        Of several ranges, `partial` and `chars` are for the last one.
        """
        if not self._has_cells:
            return []
        offset = self._layout.first_row
        slices = [
            TableSlice(
                table_ref=self._table_ref,
                row_start=offset + rows[0],
                row_end=offset + rows[1],
                col_start=start,
                col_end=stop,
            )
            for start, stop in cols
        ]
        slices[-1].partial = partial
        if chars:
            slices[-1].char_start, slices[-1].char_end = chars
        return slices

    def _mark(self) -> _Mark:
        return _Mark(len(self._pieces), self._lead, frozenset(self._shown), frozenset(self._late))

    def _go_back(self, mark: _Mark) -> None:
        del self._pieces[mark.num_pieces :]
        self._lead = mark.lead
        self._shown = set(mark.shown)
        self._late = set(mark.late)

    def _flush_lead(self) -> None:
        """Write the text before the table on its own, if it is still pending."""
        lead, self._lead = self._lead.strip("\n"), ""
        if lead:
            self._cut(lead, lambda part: part, lambda start, end: [])

    def _emit_tail(self) -> None:
        """Write the text after the table, on the last part if it fits there."""
        tail = self._layout.postamble
        if not tail.strip():
            return
        if self._pieces:
            text, slices = self._pieces[-1]
            if tail.startswith("\n"):
                # The blank line keeps a footnote from being read as one more row.
                text = text.rstrip("\n") + "\n\n" + tail.lstrip("\n")
            else:
                text += tail
            if self._fits(text):
                self._pieces[-1] = TablePiece(text, slices)
                return
        self._cut(tail.strip("\n"), lambda part: part, lambda start, end: [])

    # ---------------------------------------------------------------- labels

    def _visible_labels(self) -> set[int]:
        """The columns whose labels have text that must be in at least one part."""
        return {col for col, label in enumerate(self._layout.header or []) if label.strip()}

    def _label_is_small(self, col: int) -> bool:
        """Whether the label of a column may be repeated in the parts of a split row."""
        if col not in self._label_fits:
            label = self._layout.header[col] if self._layout.header else ""
            text = self._layout.render(header=[label], rows=[[""]], has_key=False)
            self._label_fits[col] = self._tokens(text) <= self._max_label_tokens
        return self._label_fits[col]

    def _may_label(self, cols: tuple[int, int]) -> bool:
        """Whether a part with these columns shows their labels."""
        return self._layout.header is not None and (
            self._repeat_header or any(col not in self._shown for col in range(*cols))
        )

    def _key_is_small(self, row: int, labels: bool) -> bool:
        """Whether the name of a row may be repeated in its parts."""
        text = self._render(row, row + 1, (self._key_cols, self._key_cols), labels=labels, key=True)
        return self._tokens(text) <= self._max_label_tokens

    def _with_key(self, cols: tuple[int, int], key: bool) -> Sequence[int]:
        return [*range(self._key_cols if key else 0), *range(*cols)]

    def _emit_labels(self, cols: list[int]) -> None:
        """Write column labels as parts of their own."""
        header = self._layout.header or []
        pos = 0
        while pos < len(cols):
            # Only neighbouring columns can share a part, because a slice is a range.
            stop = pos + 1
            while stop < len(cols) and cols[stop] == cols[stop - 1] + 1:
                stop += 1

            def text_of(num: int) -> str:
                labels = [header[col] for col in cols[pos : pos + num]]
                # A header without rows, or the bare labels in formats that have no such thing.
                as_header = self._layout.render(header=labels, rows=[], has_key=False)
                return as_header or self._layout.render(header=None, rows=[labels], has_key=False)

            num = self._search(stop - pos, lambda num: self._tokens(self._lead + text_of(num)), stop - pos)
            if num == 0 and self._lead:
                self._flush_lead()
                continue
            num = max(num, 1)
            slices = self._label_slices((cols[pos], cols[pos + num - 1] + 1))
            if self._fits(self._lead + text_of(num)):
                self._emit(text_of(num), slices, cols[pos : pos + num], labels=True)
            else:
                size = len(header[cols[pos]])
                self._cut(
                    header[cols[pos]],
                    lambda part: self._layout.render(header=None, rows=[[part]], has_key=False),
                    lambda start, end: self._label_slices(
                        (cols[pos], cols[pos] + 1), partial=(start, end) != (0, size)
                    ),
                )
            self._shown.update(cols[pos : pos + num])
            pos += num

    def _label_slices(self, cols: tuple[int, int], *, partial: bool = False) -> list[TableSlice]:
        """Describe the labels of some columns, which can take several rows of the grid."""
        first, stop = self._layout.header_first_row, self._layout.first_row
        if first == stop:
            return []  # a label that is not in the grid
        return self._slices((first - stop, 0), cols, partial=partial)

    # ------------------------------------------------------------------ rows

    def _pack_rows(
        self,
        start: int,
        stop: int,
        *,
        strategy: TableSplitStrategy,
        cols: tuple[int, int] | None = None,
        key: bool = True,
        labels: bool = True,
    ) -> None:
        """Pack whole rows, and split those that do not fit by the given strategy.

        `cols` selects a group of columns, and `key` tells whether it goes with
        the key columns. `labels` can be unset to leave out the header.
        """
        whole = cols is None
        cols = cols or self._all_cols
        key = key and self._key_cols > 0
        row, hint = start, 1
        while row < stop:
            show = labels and self._may_label(self._cols_with_key(cols, key))

            def tokens_of(num: int) -> int:
                return self._tokens(self._lead + self._render(row, row + num, cols, labels=show, key=key))

            num = self._search(stop - row, tokens_of, hint)
            if num == 0 and self._lead and self._fits(self._render(row, row + 1, cols, labels=show, key=key)):
                self._flush_lead()
                continue
            if num == 0:
                row = self._split_overflow(row, stop, cols, strategy=strategy, key=key, labels=labels)
                continue
            if all(self._is_blank(idx, cols, key=key) for idx in range(row, row + num)):
                row, hint = row + num, num
                continue  # this part would only show the labels again
            text = self._render(row, row + num, cols, labels=show, key=key)
            # Later groups of columns only repeat the row names.
            shown = (0, self._num_cols) if whole else self._cols_with_key(cols, key)
            self._emit(text, self._slices((row, row + num), shown), self._with_key(cols, key), labels=show)
            row, hint = row + num, num

    def _cols_with_key(self, cols: tuple[int, int], key: bool) -> tuple[int, int]:
        """The columns that are not only repeated. Key columns count with the first group of columns."""
        return (0, cols[1]) if key and cols[0] == self._key_cols else cols

    def _split_overflow(
        self,
        row: int,
        stop: int,
        cols: tuple[int, int],
        *,
        strategy: TableSplitStrategy,
        key: bool,
        labels: bool,
    ) -> int:
        """Split a row that does not fit with its labels. Returns the next row to handle."""
        if self._is_blank(row, (0, self._num_cols)):
            return row + 1  # its parts would only show the labels again
        chosen = self._strategy_for(row, strategy)
        if chosen == TableSplitStrategy.ROWS:
            return self._keep_rows_whole(row, stop, strategy)
        if chosen == TableSplitStrategy.ANYWHERE:
            self._cut_row(row, with_header=True)
        else:
            self._split_row_by_cells(row, cols, key=key, labels=labels)
        return row + 1

    def _strategy_for(self, row: int, strategy: TableSplitStrategy) -> TableSplitStrategy:
        """The strategy for a row that is known not to fit, where `strategy` is the one for normal rows."""
        if self._options.guard is not None and self._is_pathological(row):
            strategy = self._options.guard.strategy
        if not self._has_cells and strategy != TableSplitStrategy.ROWS:
            return TableSplitStrategy.ANYWHERE
        return strategy

    def _is_pathological(self, row: int) -> bool:
        """Whether the guard applies to this row, which is known not to fit."""
        guard = self._options.guard
        if guard is None:
            return False
        if row not in self._pathological:
            large_row = large_cell = False
            if guard.max_row_ratio is not None:
                text = self._layout.render(header=None, rows=[self._rows[row]], has_key=self._key_cols > 0)
                large_row = self._count_bare(text) > guard.max_row_ratio * self._budget
            if guard.max_cell_ratio is not None and not large_row:
                limit = guard.max_cell_ratio * self._budget
                large_cell = any(self._count_bare(cell) > limit for cell in self._rows[row])
            self._pathological[row] = large_row or large_cell
        return self._pathological[row]

    def _keep_rows_whole(self, row: int, stop: int, strategy: TableSplitStrategy) -> int:
        """Write a row, and the ones after it that are to be kept whole too, without the header.

        `strategy` is the one for normal rows, which can differ from the one that this row got from the guard.
        """
        end = row + 1
        while end < stop and not self._row_fits(end) and self._strategy_for(end, strategy) == TableSplitStrategy.ROWS:
            end += 1
        key = self._key_cols > 0
        hint = 1
        while row < end:

            def tokens_of(num: int) -> int:
                return self._tokens(self._lead + self._render(row, row + num, self._all_cols, labels=False, key=key))

            # Inline labels cannot be left out of a whole row, so there is nothing to gain.
            num = 0 if self._inline else self._search(end - row, tokens_of, hint)
            if num == 0 and self._lead:
                self._flush_lead()
                continue
            if num == 0:
                if not self._is_blank(row, (0, self._num_cols)):
                    self._cut_row(row, with_header=False)
                row += 1
                continue
            text = self._render(row, row + num, self._all_cols, labels=False, key=key)
            self._emit(text, self._slices((row, row + num), (0, self._num_cols)), range(self._num_cols), labels=False)
            row, hint = row + num, num
        return end

    def _cut_row(self, row: int, *, with_header: bool) -> None:
        """Cut the text of a row wherever a chunk is full."""
        key = self._key_cols > 0
        body = self._render(row, row + 1, self._all_cols, labels=self._inline, key=key).rstrip("\n")
        cols, size = (0, self._num_cols), len(body)
        header = ""
        if with_header and self._layout.header is not None and not self._inline:
            header = self._layout.render(header=self._layout.header, rows=[], has_key=False)
            if self._tokens(header) > self._max_label_tokens:
                header = ""

        def write(part: str) -> str:
            return (header if self._may_label(cols) else "") + part

        def slices_of(start: int, end: int) -> list[TableSlice]:
            return self._slices((row, row + 1), cols, partial=(start, end) != (0, size))

        mark = self._mark()
        try:
            self._cut(body, write, slices_of, cols=range(*cols), labels=bool(header) or self._inline)
        except NoRoomError:
            if not header:
                raise
            # The header leaves no room for a character that takes several tokens.
            self._go_back(mark)
            header = ""
            self._cut(body, write, slices_of, cols=range(*cols), labels=False)

    # ----------------------------------------------------------------- cells

    def _split_row_by_cells(self, row: int, cols: tuple[int, int], *, key: bool, labels: bool) -> None:
        """Split a row between cells, and cut the text of cells that do not fit on their own."""
        starts_row = cols[0] == self._key_cols
        if key and not (self._repeat_key and self._key_is_small(row, labels and self._may_label(cols))):
            key = False
            if starts_row:
                cols = (0, cols[1])
        mark = self._mark()
        if self._split_cells(row, cols, key=key, own_key=key and starts_row, labels=labels):
            return
        # The first part has no room for the row name, so it goes before it on its own.
        self._go_back(mark)
        self._split_cells(row, (0, self._key_cols), key=False, own_key=False, labels=labels)
        self._split_cells(row, cols, key=True, own_key=False, labels=labels)

    def _split_cells(self, row: int, cols: tuple[int, int], *, key: bool, own_key: bool, labels: bool) -> bool:
        """Write the cells of a row in parts.

        Args:
            row: The row.
            cols: The columns to write.
            key: Whether to show the row name in each part where there is room for it.
            own_key: Whether the row name was not written before, so that the first part must have it.
            labels: Whether to show the column labels.

        Returns:
            False if `own_key` is set and the first part has no room for the row name. The rest is not written then.
        """
        wanted = [labels and self._label_is_small(col) for col in range(*cols)]
        col, hint = cols[0], 1
        run_end = col
        while col < cols[1]:
            use_labels = wanted[col - cols[0]]
            if run_end <= col:
                # The columns up to here are all shown with their labels, or all without.
                run_end = col + 1
                while run_end < cols[1] and wanted[run_end - cols[0]] == use_labels:
                    run_end += 1

            def text_of(num: int) -> str:
                part = (col, col + num)
                return self._render(row, row + 1, part, labels=use_labels and self._may_label(part), key=key)

            num = self._search(run_end - col, lambda num: self._tokens(self._lead + text_of(num)), hint)
            if num == 0 and self._lead and self._fits(text_of(1)):
                self._flush_lead()
                continue
            if num == 0:
                if not self._cut_cell(row, col, key=key, own_key=own_key, labels=use_labels):
                    return False
                own_key = False
                col += 1
                continue
            text, part = text_of(num), (col, col + num)
            show = use_labels and self._may_label(part)
            if not own_key and not show and self._is_blank(row, part):
                col, hint = col + num, num
                continue  # this part would only show the row name again
            slices = self._slices((row, row + 1), *self._ranges(part, own_key))
            self._emit(text, slices, self._with_key(part, key), labels=show)
            own_key = False
            col, hint = col + num, num
        return True

    def _is_blank(self, row: int, cols: tuple[int, int], *, key: bool = False) -> bool:
        """Whether some cells of a row have no text, and its name neither if `key` is set."""
        cells = self._rows[row]
        return not any(cells[col].strip() for col in self._with_key(cols, key))

    def _ranges(self, cols: tuple[int, int], own_key: bool) -> list[tuple[int, int]]:
        """The ranges of columns in a part, together with the key columns if `own_key` is set."""
        if not own_key:
            return [cols]
        return [(0, cols[1])] if cols[0] == self._key_cols else [(0, self._key_cols), cols]

    def _cut_cell(self, row: int, col: int, *, key: bool, own_key: bool, labels: bool) -> bool:
        """Cut the text of a cell. Returns False if `own_key` is set and the parts have no room for the row name."""
        needs_key = own_key and any(cell.strip() for cell in self._rows[row][: self._key_cols])
        cell, part = self._rows[row][col], (col, col + 1)
        # Prefer both labels. Leave out what would take too much of each part.
        for use_labels, use_key in ((True, True), (True, False), (False, True), (False, False)):
            if (use_labels and not labels) or (use_key and not key):
                continue
            if needs_key and not use_key:
                return False
            if use_labels or use_key:
                context = self._render_cell(row, col, "", labels=use_labels, key=use_key)
                if self._tokens(context) > self._max_label_tokens:
                    continue

            def write(part: str) -> str:
                show = use_labels and self._may_label((col, col + 1))
                return self._render_cell(row, col, part, labels=show, key=use_key)

            def slices_of(start: int, end: int) -> list[TableSlice]:
                if (start, end) == (0, len(cell)):
                    return self._slices((row, row + 1), *self._ranges(part, own_key))
                ranges = [(0, self._key_cols), part] if own_key and start == 0 else [part]
                return self._slices((row, row + 1), *ranges, partial=True, chars=(start, end))

            cols = self._with_key(part, use_key)
            mark = self._mark()
            try:
                if cell.strip():
                    self._cut(cell, write, slices_of, cols=cols, labels=use_labels)
                elif use_labels or own_key:
                    self._write_blank(write, slices_of(0, len(cell)), cols, labels=use_labels)
            except NoRoomError:
                if not use_labels and not use_key:
                    raise
                self._go_back(mark)
                continue
            return True
        return False

    def _write_blank(
        self, write: Callable[[str], str], slices: list[TableSlice], cols: Sequence[int], *, labels: bool
    ) -> None:
        """Write a cell without text, for the labels and markup around it."""
        if self._lead and not self._fits(self._lead + write("")):
            self._flush_lead()
        text = write("")
        if not self._fits(text):
            raise NoRoomError(f"An empty cell cannot fit within the token budget of {self._budget}")
        self._emit(text, slices, cols, labels=labels)

    def _cut(
        self,
        text: str,
        write: Callable[[str], str],
        slices_of: Callable[[int, int], list[TableSlice]],
        *,
        cols: Sequence[int] = (),
        labels: bool = False,
    ) -> None:
        """Cut a text into parts that fit, at whitespace if there is any.

        Args:
            text: The text to cut.
            write: Writes a part of the text together with its labels.
            slices_of: Describes the part between two positions.
            cols: The columns that the text is from.
            labels: Whether `write` shows the labels of these columns.

        Raises:
            NoRoomError: If a single character does not fit.
        """
        first = pos = 0
        hint = 4 * self._budget
        # Whitespace at the end does not get a part of its own.
        stop = len(text.rstrip())
        while pos < stop:

            def tokens_of(num: int) -> int:
                return self._tokens(self._lead + write(text[pos : pos + num]))

            left = stop - pos
            num = self._search(left, tokens_of, hint, slack=64)
            if num == 0:
                # More text can take fewer tokens, for example the parts of one composed character.
                num = next((more for more in range(2, min(left, 32) + 1) if tokens_of(more) <= self._budget), 0)
            if num == 0 and self._lead:
                self._flush_lead()
                continue
            if num == 0:
                raise NoRoomError(f"Character {text[pos]!r} cannot fit within the token budget of {self._budget}")
            hint = num
            if num < left:
                shorter = _find_cut(text, pos, pos + num) - pos
                if shorter < num and tokens_of(shorter) <= self._budget:
                    num = shorter
            end = pos + num
            if not text[pos:end].strip():
                # More whitespace than fits in a chunk. The next part starts after it.
                pos = stop - len(text[pos:stop].lstrip())
                continue
            self._emit(write(text[pos:end]), slices_of(first, end if end < stop else len(text)), cols, labels=labels)
            first = pos = end

    # --------------------------------------------------------------- columns

    def _split_table_by_columns(self) -> None:
        """Split the table into groups of columns, except for the rows that the guard takes out."""
        fits = [self._row_fits(row) for row in range(len(self._rows))]
        start = 0
        while start < len(self._rows):
            stop = start
            while stop < len(self._rows) and (fits[stop] or not self._is_pathological(stop)):
                stop += 1
            if all(fits[start:stop]):
                self._pack_rows(start, stop, strategy=TableSplitStrategy.CELLS)
            else:
                self._split_rows_by_columns(start, stop)
            if stop < len(self._rows):
                self._split_overflow(
                    stop,
                    stop + 1,
                    self._all_cols,
                    strategy=TableSplitStrategy.CELLS,
                    key=self._key_cols > 0,
                    labels=True,
                )
            start = stop + 1

    def _split_rows_by_columns(self, start: int, stop: int) -> None:
        """Write some rows once for each group of columns."""
        named: set[int] = set()
        if self._key_cols > 0 and self._repeat_key and all(self._label_is_small(col) for col in range(self._key_cols)):
            named = {row for row in range(start, stop) if self._key_is_small(row, True)}
        # Rows whose name is too large to be repeated go apart from the others. They have it in the first group.
        runs = [(key, list(rows)) for key, rows in groupby(range(start, stop), key=named.__contains__)]
        first_col = self._key_cols if named else 0
        col, hint = first_col, 1
        while col < self._num_cols:
            labels = self._label_is_small(col)
            limit = col + 1
            while limit < self._num_cols and self._label_is_small(limit) == labels:
                limit += 1

            def tokens_of(num: int) -> int:
                """Count the largest of the longest rows. The others are checked when they are packed."""
                part = (col, col + num)
                longest = nlargest(
                    _NUM_MEASURED_ROWS,
                    named or range(start, stop),
                    key=lambda row: sum(map(len, self._rows[row][slice(*part)])),
                )
                most = 0
                for row in longest:
                    most = max(most, self._tokens(self._render(row, row + 1, part, labels=labels, key=bool(named))))
                    if most > self._budget:
                        break
                return most

            num = max(self._search(limit - col, tokens_of, hint), 1)
            for key, rows in runs:
                self._pack_rows(
                    rows[0],
                    rows[-1] + 1,
                    strategy=TableSplitStrategy.CELLS,
                    cols=(col if key or col > first_col else 0, col + num),
                    key=key,
                    labels=labels,
                )
            col, hint = col + num, num


def _find_cut(text: str, start: int, end: int) -> int:
    """Move a cut before `end` back to whitespace, or at least out of an escape sequence."""
    for pos in range(end, start, -1):
        # The whitespace itself goes to the next part.
        if text[pos].isspace():
            if text[start:pos].strip():
                return pos
            break
    if text[end - 1] == "\\" and (end - start - len(text[start:end].rstrip("\\"))) % 2 == 1:
        return end - 1 if end - 1 > start else end
    ampersand = text.rfind("&", max(start + 1, end - 10), end)
    if ampersand > 0 and (entity := _ENTITY_RE.match(text, ampersand)) and entity.end() > end:
        return ampersand
    return end
