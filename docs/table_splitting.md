# Splitting oversized tables

`HybridChunker` keeps a table in one chunk if it fits in `max_tokens`. The `table_split` setting
controls what happens to a table that does not.

```python
from docling_core.transforms.chunker import (
    HybridChunker,
    TableSplitGuard,
    TableSplitOptions,
    TableSplitStrategy,
)

chunker = HybridChunker(
    tokenizer=tokenizer,  # your tokenizer and your max_tokens, as before
    table_split=TableSplitOptions(strategy=TableSplitStrategy.CELLS),
)
```

`table_split` is not set by default. Tables are then split exactly as before the setting was added.

## Strategies

With `table_split`, as many whole rows as possible are packed into each chunk below the repeated table header. The
strategy decides what happens to a row that does not fit in a chunk with the header:

| Strategy | A row that does not fit | Other rows |
|---|---|---|
| `ROWS` | stays whole, without the header; if it is still too large, its text is cut | stay whole |
| `COLUMNS` | is split into groups of columns, with the row name in each | are split into the same groups |
| `CELLS` | is split between cells; each part has the row name and the labels of its columns | stay whole |
| `ANYWHERE` | is cut wherever the chunk is full, below the repeated header if that is small enough | stay whole |

A single cell that is larger than a chunk is cut at whitespace where possible, and anywhere otherwise.
With `COLUMNS` and `CELLS`, each part of the cell has its row name and column label, as long as both together
[leave enough room](#labels-and-headings) for the text. If they do not, the column label is preferred.

The default table format of the chunker writes `row name, column label = value` for each value. The labels cannot be
left out there, so `ROWS` cuts a row that does not fit as text, exactly like `ANYWHERE`.

For example, this row does not fit in a chunk:

```
| Name  | Price | Description          |
| - | - | - |
| Alpha | 12    | A long description … |
```

`CELLS` writes it as

```
| Name | Price |
| - | - |
| Alpha | 12 |
```

```
| Name | Description |
| - | - |
| Alpha | A long description … |
```

### Which one to use

- `CELLS` is a good first choice. It keeps every value next to its labels and does not touch the rows that fit.
- `COLUMNS` does the same for the values, with fewer chunks if most rows are too large. A single row that is too
  large makes it split all the others too; a guard avoids that for pathological rows.
- `ROWS` is for Markdown tables whose values are clear without their column labels. It keeps rows in one piece and
  gives few chunks, but the rows that do not fit lose the labels.
- `ANYWHERE` is the last resort. Values can be cut in two and end up without their row name. In a Markdown table,
  the header does not line up with the later parts of a row below it. A part of a row can also hold nothing but markup,
  such as the `|` of blank cells. The same goes for rows that `ROWS` has to cut.

See [Measurements](#measurements) for what this means for speed, the number of chunks and retrieval.

## Guard for pathological rows

A guard gives rows with extreme content, such as an embedded file or a whole article in one cell, a strategy
of their own:

```python
TableSplitOptions(
    strategy=TableSplitStrategy.COLUMNS,
    guard=TableSplitGuard(strategy=TableSplitStrategy.CELLS, max_cell_ratio=4),
)
```

- `max_cell_ratio`: the row is pathological if one of its cells has more than this many times `max_tokens`.
- `max_row_ratio`: the same for the whole row. At least one of the two is needed.

The limits are ratios, so they keep their meaning when the chunk size changes. The guard looks only at rows that do
not fit in a chunk. Its strategy cannot be `COLUMNS`, because it splits single rows.

The guard matters most with `COLUMNS`, where one huge cell would otherwise decide how the whole table is split.
With the other strategies such a row does not affect the rest of the table.

## Labels and headings

- `HybridChunker.repeat_table_header=False` writes each column label once instead of in every chunk.
- `TableSplitOptions.repeat_row_name=False` writes the row name once instead of in every part of a split row.
- `TableSplitOptions.max_label_ratio` (default 0.5) limits the share of `max_tokens` that the header, a label or a
  row name may take to be repeated in the parts of a split row. The section headings and the markup in the same chunk
  count towards it, so long headings leave less room for labels. Above the limit, a label is written once, so that it
  cannot crowd out the values. Section headings that are above it on their own are left out of the chunks of the
  table, with a warning.

In Markdown, the row name is the text of the leading cells marked as row headers, or else of the first cell. With
`COLUMNS`, rows whose name is too large to be repeated are written apart from the others, with the name in the first
group only.

In the default table format, the row name is always the first cell. The labels are part of the format, so the first
two settings do not change it, but a label above `max_label_ratio` is still written once. For a table with one
column, this format uses the first body row as the label of the others, so that row is treated as a label.

`omit_header_on_overflow` belongs to the behavior without `table_split`. Setting both is an error; use `ROWS`.

## Metadata

`DocMeta.table_slices` tells which part of a table a chunk holds, for the chunks of a table that was split:

| Field | Meaning |
|---|---|
| `table_ref` | `self_ref` of the table |
| `row_start`, `row_end`, `col_start`, `col_end` | half-open ranges over `TableItem.data.grid` |
| `partial` | the text of these cells was cut, so the chunk does not hold all of it |
| `char_start`, `char_end` | for a single cell that was cut, the position in its serialized text |

Each body cell with text is in the slice of exactly one chunk, or of consecutive chunks if it was cut. Where a header
or a row name is only repeated, it is not in the slice. So the slices tell where a cell is without counting it twice.
(After `merge_peers`, a chunk can list the same slice twice if a cut row ended in a piece with only markup.)
A chunk can have more than one slice. In a table with one column in the default format, the first body row counts as a
label.

A chunk without slices holds the table in full, or text around it such as a caption, or lines whose position is not
known (see below). The caption and the footnotes of a table that was split are in `doc_items` of its first and last
chunk. The slices are left out of the text for embedding and for the LLM. `TreeChunkExpander` and
`PageChunkExpander` remove them, because an expanded chunk holds the whole table.

`DocMeta` keeps its version 1.0.0, because older releases refuse a newer one. `export_json_dict()` leaves the field
out if it is not set; `model_dump()` has it as `None`.

## What is guaranteed

- Every chunk is counted as the complete text that `contextualize()` returns, with headings, before it is accepted.
  Token counts of parts are used only to guess where to cut, because they do not add up: the count of two joined
  texts can be larger or smaller than the sum.
- The chunks of a table hold all of the cells and labels that the serializer writes, the caption and the footnotes, in
  the order of the table. `COLUMNS` goes through the rows once for each group of columns. Only whitespace and markup
  between them can differ. (The default table format never writes the label of the first column.)
- Cells without text do not get a chunk of their own that would show only markup, only column labels or only a row name
  again. So blank rows that would be alone in a chunk are left out. A table without any text gives one chunk with its
  headings and no text, or none if it has no headings.
- If not even one character fits, a `ValueError` is raised.

For a text much longer than a chunk, only its beginning is counted to decide that it does not fit. In rare cases, such
as thousands of characters that become very few tokens, a row that would have fit is split for this reason.

## Table serializers

Splitting between cells needs to know where the cells are in the serialized text. A table serializer tells this with
`get_table_layout()`. The Markdown serializer and the default serializer of the chunker implement it, and check that
the text is what they expect.

For other formats, such as HTML, and for text that is not a table of the expected size any more, the table is split as
lines. Lines are packed whole, and the header is repeated if the serializer reports header lines with
`get_header_and_body_lines()`. A line that does not fit is cut anywhere, with `ROWS` only if it does not fit without the
header either. `CELLS` and `COLUMNS` issue a warning then, and the chunks have no slices. To support a format, implement
`get_table_layout()` and return an object of your own subclass of `TableLayout`, whose `render()` writes some rows and
columns in that format.

A subclass of the Markdown serializer that changes the order of rows has to override `get_table_layout()` as well,
because the order is not checked. Without that, the slices would name the wrong rows.

Split Markdown tables are always written compactly and without alignment marks, even with `compact_tables=False`.

## Measurements

The commands, inputs and full results are in
[`receipts/2026-12-23-table-split.md`](receipts/2026-12-23-table-split.md).

### Speed and chunks

A table of 2,000 rows and 8 columns in the default format, chunks of 256 tokens (MiniLM tokenizer):

| | Tokenizer calls | Characters counted | CPU time | Chunks | Fill | Values with label and row name | Rows in one chunk |
|---|---:|---:|---:|---:|---:|---:|---:|
| default path | 30,444 | 1,600 M | 1,028 s | 1,083 | 99% | 93.2% | 46.9% |
| `ROWS`, `CELLS`, `ANYWHERE` | 10,004 | 6.7 M | 3.0 to 3.6 s | 2,000 | 53% | 100% | 100% |
| `COLUMNS` | 12,004 | 7.5 M | 3.6 s | 2,000 | 53% | 100% | 100% |

The default path fills each chunk to the brim and cuts rows for it. `table_split` keeps rows whole, which here takes
almost twice as many chunks: one of these rows takes a little more than half of a chunk.

In Markdown, the default path does not have this problem. It takes 2.0 s for the same table, `table_split` between 1.1
and 1.3 s, and both write the same number of chunks (502). For some wide Markdown tables, `table_split` needs more
tokenizer calls than PR #14 and takes longer, for example 40 rows x 12 with 40-word labels (`CELLS`: 339 ms against
276 ms with the MiniLM tokenizer); the receipt lists the combinations. The times are from a busy machine (the default
path took 509 s for the first table in an earlier run with less load), so they are only good for rough comparisons.
The other numbers do not depend on that.

A Markdown table of 40 rows and 60 columns, where no row fits in a chunk. The shares are of all values, and tell how
many are in a chunk together with their label or row name:

| | Chunks | Fill | With column label | With row name | With both |
|---|---:|---:|---:|---:|---:|
| default path | 127 | 96% | 100% | 28.8% | 28.8% |
| `ROWS`, `ANYWHERE` | 82 | 64% | 0% | 78.3% | 0% |
| `COLUMNS` | 134 | 94% | 100% | 100% | 100% |
| `CELLS` | 160 | 84% | 100% | 100% | 100% |

The header of this table is too large to be repeated by `ANYWHERE`, so it gives the same result as `ROWS`.

One cell with 200,000 characters in a table of 200 rows shows what the guard is for: without it, `COLUMNS` splits all
rows by columns, and none is in one chunk. With it, 99.5% are.

### Retrieval

The questions are from [HiTab](https://github.com/microsoft/HiTab), which names the cells that answer each question:
2,611 questions about 884 real tables, all searched together with `bge-small-en-v1.5`. Another 644 questions were left
out: 632 because an answer cell is in the header or the first column (so it is a label), and 12 because they name no
cells. A question counts as covered if the best chunks that fit in 512 tokens show each of its values with its row name
and its column label, in one chunk. In brackets is the 95% interval of the difference to the default path (resampling
whole tables).

| Format, tokens in a chunk | Default | `ROWS` | `COLUMNS` | `CELLS` | `ANYWHERE` |
|---|---:|---:|---:|---:|---:|
| default format, 256 | 52.8% | 62.6% (+7.7 to +12.0) | 63.0% (+8.0 to +12.4) | 62.7% (+7.7 to +12.1) | 62.6% (+7.7 to +12.0) |
| default format, 128 | 52.2% | 65.2% (+10.9 to +15.3) | 68.6% (+14.2 to +18.5) | 68.8% (+14.5 to +18.8) | 65.2% (+10.9 to +15.3) |
| default format, 96 | 50.9% | 62.4% (+9.3 to +13.7) | 67.1% (+14.0 to +18.5) | 67.5% (+14.4 to +19.0) | 62.4% (+9.3 to +13.7) |
| Markdown, 256 | 63.7% | 64.0% (+0.0 to +0.7) | 64.0% (+0.1 to +0.6) | 64.1% (+0.1 to +0.7) | 64.0% (+0.0 to +0.7) |
| Markdown, 128 | 52.5% | 47.5% (-8.1 to -1.9) | 67.4% (+11.6 to +18.7) | 67.1% (+11.0 to +18.4) | 47.5% (-8.1 to -1.9) |
| Markdown, 96 | 38.7% | 25.4% (-16.5 to -10.4) | 63.0% (+20.5 to +28.2) | 62.7% (+20.0 to +28.2) | 25.4% (-16.5 to -10.4) |

At 256 tokens, 23 of the 2,611 questions are about a row that does not fit in a chunk; at 128 it is 989, at 96 it is
1,780.

- In the default format, all strategies cover more, and at every size, also for the questions about rows that fit in a
  chunk: at 256 tokens the gain for them is +9.9 points (+7.7 to +12.1) for `CELLS`. The default path cuts rows at the
  end of a chunk; `table_split` does not. Smaller chunks are not the reason: the default path with chunks about as large
  on average as those of `CELLS` (204, 99 and 75 tokens, which give 52.0%, 52.5% and 46.3%) does not cover clearly more than with full chunks (the intervals of the
  differences include 0 or are negative). Why the search finds the evidence better in whole rows was not examined.
- In Markdown, the default path writes the rows that fit as `table_split` does. At 256 tokens, the difference is below
  one point for all strategies. At 128 and 96 tokens, `COLUMNS` and `CELLS` gain from the rows that do not fit: the
  default path splits them by columns too, but without the row name. For the questions about rows that fit, the gain
  is +2.3 (+0.3 to +4.5) and +2.8 (+0.2 to +5.4) points for `CELLS`.
- `COLUMNS` and `CELLS` cover equally much (differences between -0.4 and +0.4 points; each interval includes 0 or ends at it).
  In Markdown, `COLUMNS` writes 21% fewer chunks than `CELLS` at 128 tokens (12,278 against 15,467) and 26% fewer at 96
  (17,882 against 24,082).
- In Markdown, `ROWS` loses the column labels of the rows that do not fit, and `ANYWHERE` did the same here, because
  the header of most of these tables is too large to be repeated. If only the value and the row name are asked for,
  they cover as much as `CELLS` (65.4% and 65.9% against 67.7% at 128 tokens, 65.7% and 65.4% against 65.9% at 96).
- The right table is found about equally well in the default format and at 256 tokens (the intervals of the difference in mean
  reciprocal rank lie between -0.015 and +0.025). In Markdown at 96 tokens, `COLUMNS` and `CELLS` find it better: 0.763 and 0.756 against 0.727
  (+0.022 to +0.05 and +0.014 to +0.04). For `ROWS` and `ANYWHERE`, the interval is between -0.03 and +0.01.
- Without `repeat_row_name`, `CELLS` covers less in Markdown: 61.1% at 128 tokens and 49.9% at 96, against 67.1% and
  62.7%. The default format has the row name in every triplet, so nothing changes there.
- `max_label_ratio=0.25` was clearly worse than 0.5 at 128 and 96 tokens, in both formats (for example -9.3 points
  in Markdown at 128, -22.6 at 96). 0.75 made no clear difference, except for Markdown at 96 tokens: 65.4% against
  62.7% (+1.0 to +4.6), with 8% more chunks.

This is one dataset and one embedding model. Whether a language model gives better answers from these chunks was not
measured.

## Decisions and open questions

| Decision | Reason | Change it if |
|---|---|---|
| `table_split` is off by default, and `strategy` has no default | chunks of existing indexes must not change without being asked for | you want a new default for a major release; the numbers above favor `CELLS` and `COLUMNS`, and `CELLS` leaves the rows that fit alone |
| rows are always packed whole, also with `ANYWHERE` | a row cut in two loses its name or its labels | the number of chunks matters more than that; the default path fills the chunks |
| the guard is off by default | what counts as pathological depends on the data | you use `COLUMNS` on tables you do not know; then set one |
| the limits are ratios of `max_tokens` | they keep their meaning with another tokenizer or chunk size | |
| `max_label_ratio` is 0.5 | 0.25 was worse, and 0.75 only better in Markdown at 96 tokens | your chunks are very small and your labels long |
| a label or header above the limit is written once, not shortened | a shortened label could be taken for another one | |
| each body cell belongs to one chunk, or to consecutive parts | citations and expansion need to know where a cell is | |
| `DocMeta` stays at version 1.0.0 | older releases refuse a newer version | |

Known limits:

- A table format without `get_table_layout()`, such as HTML, is split as lines.
- A heading that is left out of the chunks of a table stays in one chunk without text, if the chunk of a caption was the
  only one that had it.
- If two tables share a caption, the chunk that holds only this caption is not folded into one of them and stays without
  text.
- After `merge_peers`, a chunk can list the same slice twice if a cut row ended in a piece with only markup. No text is
  repeated.
- A caption that is longer than a chunk is listed in `doc_items` of its first chunk only.
- A part may start in the middle of a word if a long caption comes before it in the same chunk.
- `LineBasedTokenChunker`, when used on its own, does not have the setting.
- `docling`, `docling-jobkit` and `docling-serve` do not pass on `table_split` or `table_slices` yet, so the setting
  can only be used from Python.
