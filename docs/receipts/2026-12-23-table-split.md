# Table split receipt, 2026-12-23 (America/New_York)

- Fork: ai-pipestream/docling-core, branch `feat/table-overflow-strategy`
- Base: fork main `596e0a3` (docling-core 2.110.0)
- Measured code: `faf0caf`, the head of the branch, for the speed and chunk tables and all tests. The chunks of the
  retrieval runs were made with `add43d5`; with `faf0caf` they are the same texts for all 42 setups and sizes
  (checked). Commits `fe952ab` to `faf0caf` are the code; the documentation, this receipt and the benchmark scripts
  come after it and do not change the code.
- Compared with: the base, and PR #14 at `5d49429`. PR #14 was only fetched and run, not changed or merged.
- What the setting does and why: [`docs/table_splitting.md`](../table_splitting.md)
- All result tables: [`2026-12-23-table-split-results.md`](2026-12-23-table-split-results.md)

## Environment

- AMD Ryzen 9 9950X (32 threads), 64 GB, Ubuntu 26.10, Linux 7.3.0-15-generic
- Python 3.14.7, transformers 5.24.1, tokenizers 0.23.3, tiktoken 0.14.0, pydantic 2.14.4
- Embedding: torch 2.16.0+cpu, transformers 5.27.1, numpy 2.5.5, in a separate environment
- MiniLM tokenizer: `sentence-transformers/all-MiniLM-L6-v2` at `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`
- Embedding model: `BAAI/bge-small-en-v1.5` at `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a`
- **The machine was busy with other work during all runs** (load average between 52 and 301, median 121, on 32
  threads). Times are CPU time, which leaves out waiting but still gets longer when cores are shared. Tokenizer calls,
  characters and everything about the chunks do not depend on the load.

## Checks

| Check | Result |
|---|---|
| `pytest tests`, base `596e0a3` | 2137 passed, 13 skipped, 67 xfailed |
| `pytest tests`, `faf0caf` | 2398 passed, 13 skipped, 67 xfailed |
| `tests/test_table_split.py`, part of the line above | 246 passed |
| `tests/test_table_split.py`, `test_hybrid_chunker.py`, `test_hierarchical_chunker.py` on Python 3.10.20 | 327 passed |
| Hooks (`pre-commit run --from-ref 596e0a3 --to-ref HEAD`) | passed (whitespace, ruff, ty, docs) |
| Random tables with 6 tokenizers, seeds 0 to 3,999 | 24,000 cases, 0 failures |
| Chunks without `table_split`, `fe952ab` against the base | 5,344 runs, 327,174 chunks, 0 different |
| Chunks without `table_split`, `faf0caf` against the base | 5,344 runs, 327,174 chunks, 0 different |
| Faults put into the code on purpose, at `e7ecc30` | 63 changes: 60 made a test fail, 3 did not, see below |
| `get_table_layout()` on the tables of HiTab, `fe952ab` | found for all 1,078 tables in both formats |
| Trial merge of `faf0caf` with upstream main `c652f35`; tests of the chunkers | no conflicts, 362 passed |
| Trial merge of `faf0caf` with PR #14 `5d49429`; tests of the chunkers | no conflicts, 387 passed in each of 3 runs |

The 3 faults that no test noticed: (1) a condition that is always true at that point, which the commit `add43d5` then
removed, so that change does not alter the behavior; (2) the guard measures a row with `_render()` instead of
`layout.render()`; the two differ only for rows without any text, which the guard does not get to see (judged by
reading, not proven); (3) `_NUM_MEASURED_ROWS` of 1 instead of 8, which changes only which rows are counted first to
find the width of a group of columns; every part is counted in full before it is accepted, so the result stays valid
(judged by reading, no test covers the size of the groups).

Reviews by other agents than the author, all with their own scripts: the documentation and scripts (two rounds, 15 and
14 findings, all worked in), and the code at `add43d5` (several thousand random documents in each of several runs, among them many with several
tables, pictures, text, shared and missing captions; chunks without `table_split` against the base; a chunk over the
limit never occurred). That review found one defect, which `faf0caf` fixes with a test: a heading that only the chunk
of a caption has could be folded away. The fix itself was not reviewed again. The other findings are in the known
limits.

The random tables check the content, order, slices and token limit of each chunk. Neither they nor the fault and
compatibility scripts are in the repository. The tests in `tests/test_table_split.py` include a smaller version of
the random tables.

## Speed and chunks

The tables are generated from a fixed seed. Each version ran them in turns on one core, for two rounds:

```
taskset -c 12 .venv/bin/python -P scripts/benchmark_table_split.py --only CASE --budget 5 --output OUT.json
PYTHONPATH=CHECKOUT taskset -c 12 .venv/bin/python -P scripts/benchmark_table_split.py ...   # base and PR #14
.venv/bin/python -P scripts/benchmark_table_split.py --report *.json
```

The new code ran only the modes with `table_split`, because its default path gives the same chunks as the base. The
base and PR #14 ran earlier (at `596e0a3` and `5d49429`), with a limit of 20 s in these rounds. The base ran on other
cores once more with a limit of 900 s, and the four slowest tables a third time, default mode only, with a limit of
5,400 s. The best time of all runs counts. Of 484 combinations of table, format, tokenizer and mode, 6 were stopped by
the limit, all of the base (5 at 900 s, and the default path on 300 rows x 200 in the default format at 5,400 s). No
chunk is over the token limit.

An excerpt with the MiniLM tokenizer and 256 tokens. *Value with label and name* is the share of values that are in one
chunk with their column label and row name. *Full rows* is the share of rows that are in one chunk with all labels.

### Default format, MiniLM, 256 tokens

| Table | Version | CPU time | Tokenizer calls | Characters | Chunks | Fill | Value with label and name | Full rows |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ordinary: 2,000 rows x 8 | base | 1,028 s | 30,444 | 1599.7 M | 1,083 | 99% | 93.2% | 46.9% |
| ordinary: 2,000 rows x 8 | PR #14 | 10.4 s | 20,542 | 19.4 M | 1,083 | 99% | 93.3% | 46.9% |
| ordinary: 2,000 rows x 8 | `ROWS` | 3.3 s | 10,004 | 6.7 M | 2,000 | 53% | 100.0% | 100.0% |
| ordinary: 2,000 rows x 8 | `COLUMNS` | 3.6 s | 12,004 | 7.5 M | 2,000 | 53% | 100.0% | 100.0% |
| ordinary: 2,000 rows x 8 | `COLUMNS`, guard | 3.8 s | 12,004 | 7.5 M | 2,000 | 53% | 100.0% | 100.0% |
| ordinary: 2,000 rows x 8 | `CELLS` | 3.6 s | 10,004 | 6.7 M | 2,000 | 53% | 100.0% | 100.0% |
| wide: 40 rows x 60 | base | 29.7 s | 4,466 | 45.9 M | 175 | 99% | 94.4% | 0.0% |
| wide: 40 rows x 60 | PR #14 | 1.4 s | 3,314 | 3.2 M | 175 | 99% | 94.5% | 0.0% |
| wide: 40 rows x 60 | `ROWS` | 532 ms | 1,390 | 1.4 M | 200 | 86% | 94.6% | 0.0% |
| wide: 40 rows x 60 | `COLUMNS` | 381 ms | 1,156 | 1.3 M | 186 | 92% | 100.0% | 0.0% |
| wide: 40 rows x 60 | `COLUMNS`, guard | 477 ms | 3,556 | 1.3 M | 186 | 92% | 100.0% | 0.0% |
| wide: 40 rows x 60 | `CELLS` | 438 ms | 1,217 | 1.2 M | 200 | 85% | 100.0% | 0.0% |
| wide: 300 rows x 200 | base | stopped after 5400 s | | | | | | |
| wide: 300 rows x 200 | PR #14 | 43.9 s | 85,251 | 81.8 M | 4,491 | 99% | 94.2% | 0.0% |
| wide: 300 rows x 200 | `ROWS` | 20.8 s | 32,573 | 33.7 M | 4,528 | 97% | 94.3% | 0.0% |
| wide: 300 rows x 200 | `COLUMNS` | 15.4 s | 25,732 | 29.7 M | 4,798 | 92% | 100.0% | 0.0% |
| wide: 300 rows x 200 | `COLUMNS`, guard | 14.4 s | 85,732 | 30.1 M | 4,798 | 92% | 100.0% | 0.0% |
| wide: 300 rows x 200 | `CELLS` | 14.2 s | 25,535 | 27.1 M | 4,789 | 92% | 100.0% | 0.0% |
| pathological: 200 rows x 6, one 200k-char cell | base | 63.0 s | 5,400 | 109.1 M | 205 | 100% | 94.2% | 62.5% |
| pathological: 200 rows x 6, one 200k-char cell | PR #14 | 2.6 s | 4,267 | 7.0 M | 205 | 100% | 94.3% | 62.5% |
| pathological: 200 rows x 6, one 200k-char cell | `ROWS` | 870 ms | 1,435 | 2.5 M | 227 | 89% | 99.9% | 99.5% |
| pathological: 200 rows x 6, one 200k-char cell | `COLUMNS` | 727 ms | 1,899 | 2.7 M | 219 | 96% | 99.9% | 0.0% |
| pathological: 200 rows x 6, one 200k-char cell | `COLUMNS`, guard | 999 ms | 1,636 | 2.8 M | 227 | 89% | 99.9% | 99.5% |
| pathological: 200 rows x 6, one 200k-char cell | `CELLS` | 1.0 s | 1,542 | 2.7 M | 235 | 89% | 99.9% | 99.5% |
| pathological: same, cell without spaces | base | 535 s | 14,235 | 284.5 M | 553 | 100% | 93.5% | 62.0% |
| pathological: same, cell without spaces | PR #14 | 10.5 s | 10,079 | 7.1 M | 556 | 100% | 94.1% | 62.0% |
| pathological: same, cell without spaces | `ROWS` | 3.6 s | 3,927 | 2.6 M | 573 | 96% | 99.9% | 99.5% |
| pathological: same, cell without spaces | `COLUMNS` | 3.3 s | 4,541 | 2.9 M | 590 | 98% | 99.9% | 0.0% |
| pathological: same, cell without spaces | `COLUMNS`, guard | 3.3 s | 4,128 | 2.9 M | 573 | 96% | 99.9% | 99.5% |
| pathological: same, cell without spaces | `CELLS` | 3.6 s | 4,190 | 2.8 M | 606 | 96% | 99.9% | 99.5% |

### Markdown, MiniLM, 256 tokens

| Table | Version | CPU time | Tokenizer calls | Characters | Chunks | Fill | Value with label and name | Full rows |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| ordinary: 2,000 rows x 8 | base | 2.0 s | 7,016 | 3.8 M | 502 | 98% | 100.0% | 100.0% |
| ordinary: 2,000 rows x 8 | PR #14 | 2.7 s | 6,583 | 3.7 M | 502 | 98% | 100.0% | 100.0% |
| ordinary: 2,000 rows x 8 | `ROWS` | 1.1 s | 2,523 | 2.2 M | 502 | 98% | 100.0% | 100.0% |
| ordinary: 2,000 rows x 8 | `COLUMNS` | 1.3 s | 4,522 | 2.8 M | 502 | 98% | 100.0% | 100.0% |
| ordinary: 2,000 rows x 8 | `COLUMNS`, guard | 1.5 s | 4,522 | 2.8 M | 502 | 98% | 100.0% | 100.0% |
| ordinary: 2,000 rows x 8 | `CELLS` | 1.3 s | 2,522 | 2.2 M | 502 | 98% | 100.0% | 100.0% |
| wide: 40 rows x 60 | base | 497 ms | 1,369 | 1.0 M | 127 | 96% | 28.8% | 0.0% |
| wide: 40 rows x 60 | PR #14 | 448 ms | 1,235 | 0.9 M | 127 | 96% | 28.8% | 0.0% |
| wide: 40 rows x 60 | `ROWS` | 144 ms | 597 | 0.4 M | 82 | 64% | 78.3% | 0.0% |
| wide: 40 rows x 60 | `COLUMNS` | 212 ms | 882 | 0.7 M | 134 | 94% | 100.0% | 0.0% |
| wide: 40 rows x 60 | `COLUMNS`, guard | 290 ms | 3,282 | 0.7 M | 134 | 94% | 100.0% | 0.0% |
| wide: 40 rows x 60 | `CELLS` | 266 ms | 1,051 | 0.7 M | 160 | 84% | 100.0% | 0.0% |
| wide: 300 rows x 200 | base | 13.5 s | 34,704 | 28.4 M | 3,354 | 96% | 8.5% | 0.0% |
| wide: 300 rows x 200 | PR #14 | 13.6 s | 31,297 | 26.3 M | 3,354 | 96% | 8.5% | 0.0% |
| wide: 300 rows x 200 | `ROWS` | 4.6 s | 10,624 | 8.4 M | 1,507 | 84% | 23.2% | 0.0% |
| wide: 300 rows x 200 | `COLUMNS` | 8.3 s | 19,678 | 17.3 M | 3,690 | 93% | 100.0% | 0.0% |
| wide: 300 rows x 200 | `COLUMNS`, guard | 9.2 s | 79,678 | 17.7 M | 3,690 | 93% | 100.0% | 0.0% |
| wide: 300 rows x 200 | `CELLS` | 8.0 s | 20,036 | 17.1 M | 3,600 | 95% | 100.0% | 0.0% |
| pathological: 200 rows x 6, one 200k-char cell | base | 35.8 s | 5,392 | 59.4 M | 166 | 98% | 40.0% | 0.0% |
| pathological: 200 rows x 6, one 200k-char cell | PR #14 | 2.7 s | 4,309 | 6.9 M | 166 | 98% | 40.0% | 0.0% |
| pathological: 200 rows x 6, one 200k-char cell | `ROWS` | 880 ms | 1,146 | 2.3 M | 167 | 96% | 99.7% | 99.5% |
| pathological: 200 rows x 6, one 200k-char cell | `COLUMNS` | 1.0 s | 1,720 | 2.5 M | 187 | 98% | 99.9% | 0.0% |
| pathological: 200 rows x 6, one 200k-char cell | `COLUMNS`, guard | 802 ms | 1,630 | 2.8 M | 198 | 97% | 99.7% | 99.5% |
| pathological: 200 rows x 6, one 200k-char cell | `CELLS` | 636 ms | 1,251 | 2.3 M | 181 | 97% | 99.9% | 99.5% |
| pathological: same, cell without spaces | base | 359 s | 14,337 | 201.6 M | 525 | 100% | 40.0% | 0.0% |
| pathological: same, cell without spaces | PR #14 | 12.0 s | 10,271 | 7.2 M | 526 | 100% | 40.0% | 0.0% |
| pathological: same, cell without spaces | `ROWS` | 3.0 s | 3,635 | 2.3 M | 513 | 99% | 99.7% | 99.5% |
| pathological: same, cell without spaces | `COLUMNS` | 3.9 s | 4,551 | 2.8 M | 575 | 99% | 99.9% | 0.0% |
| pathological: same, cell without spaces | `COLUMNS`, guard | 4.3 s | 4,688 | 3.3 M | 634 | 99% | 99.7% | 99.5% |
| pathological: same, cell without spaces | `CELLS` | 3.4 s | 4,088 | 2.7 M | 569 | 99% | 99.9% | 99.5% |

- In the default format, the time of the base grows much faster than the table, because it counts the rest of the text
  again and again. An earlier run of the same tables with less load took 509 s for 2,000 rows x 8 (1,028 s here), and
  241 s for 5 rows x 2,000 (606 s here). PR #14 fixes this for the default path.
- In the default format, without the guard, every new strategy needs fewer calls, fewer characters and less time than
  PR #14, for every table and both tokenizers (88 combinations). With the guard, characters and time are still lower,
  but the calls are higher in 21 of 66 combinations, because the guard counts every cell of a row that does not fit.
- In Markdown, the new strategies need fewer or about equal calls, characters and time for the ordinary tables and
  those with large cells. For some wide tables they need more calls: 11 of 88 combinations without the guard, and 27 of
  66 with it. Time is higher than PR #14 in 7 of the 88 and 5 of the 66, by a few milliseconds except for 40 rows x 12
  with 40-word labels (`CELLS`: 339 ms against 276 ms with MiniLM; 36 ms against 15 ms with tiktoken). Why `COLUMNS`
  and `CELLS` need more calls for these wide tables was not examined; they write more chunks in some of them (44 of
  the 88 combinations have more chunks than PR #14), but not in all.
- In the default format the new strategies fill chunks less (mean fill 53% against 99% for 2,000 rows x 8), because they
  do not cut rows that fit; this takes almost twice as many chunks. In Markdown, the fill is about the same for ordinary
  tables (98%); on 40 rows x 60 it is 64% for `ROWS` and 84% for `CELLS`, against 96% for the default path.
- The guard makes `COLUMNS` keep the other 199 rows whole. With the other strategies it changes little in these tables.

## Retrieval

```
python -P scripts/benchmark_table_retrieval.py chunk --data HITAB --model BGE --tokens 256 --control 204 --out chunks.json
python -P scripts/benchmark_table_retrieval.py score --workers 14 --model BGE --chunks chunks.json --out scores.json
```

The same with `--tokens 128 --control 99 --control 117` and `--tokens 96 --control 75 --control 84`. The chunks were
made with a checkout of `add43d5` on `PYTHONPATH`, and scored with a wrapper around `score` that reuses the
embedding of a text that was embedded before (an embedding depends on its text only). Inputs, from <https://github.com/microsoft/HiTab>:

```
567530ce270422d1f1bde767a732f5cb44ef2c717eacdfe43cb3ca6f990c2475  dev_samples.jsonl
cfb8296a23d4481757e1e9f63874085c90bc498386aa0b522c9ef3df65c1f339  test_samples.jsonl
c26f72f4a318c2a1a2c177f17d7cbc27db9e0bb4d30f0a7f53c037b0a15770b5  tables.zip
```

Of 3,255 questions, 2,611 were used, about 884 tables. 644 were left out: 632 have an answer cell in the header or the
first column, and 12 name no cells. The number of header rows of a table is `max(row_index over the top tree) + 1`
in the raw HiTab JSON. (An earlier version of the script used `top_header_rows_num`, which is one too many, and all
retrieval numbers from before this version were wrong; they were made again and are not used anywhere.)

Share of questions whose evidence is in the best chunks of all tables that fit in 512 tokens (*all@512*):

| Setup | 256 tokens | 128 tokens | 96 tokens |
|---|---:|---:|---:|
| default format, default path | 52.8% | 52.2% | 50.9% |
| default format, default path with smaller chunks | 52.0% (at 204) | 52.5% (at 99) | 46.3% (at 75) |
| default format, `ROWS` | 62.6% | 65.2% | 62.4% |
| default format, `COLUMNS` | 63.0% | 68.6% | 67.1% |
| default format, `CELLS` | 62.7% | 68.8% | 67.5% |
| Markdown, default path | 63.7% | 52.5% | 38.7% |
| Markdown, default path with smaller chunks | 60.6% (at 204) | 40.5% (at 99) | 26.1% (at 75) |
| Markdown, `ROWS` | 64.0% | 47.5% | 25.4% |
| Markdown, `COLUMNS` | 64.0% | 67.4% | 63.0% |
| Markdown, `CELLS` | 64.1% | 67.1% | 62.7% |

Intervals, other setups and other measures are in the file with all results. What follows from them is in
[`docs/table_splitting.md`](../table_splitting.md#retrieval).

Check of the claim that smaller chunks are not the reason in the default format: the default path with chunks as
large on average as those of `CELLS` does not cover clearly more than the default path at full size (at 128 tokens, with
limits of 99 and 117: 52.5% and 53.6%, against 52.2%), so it does not reach the 68.8% of `CELLS`. At 96 tokens it is lower (46.3% at 75
tokens, 49.2% at 84, against 50.9%).

In the default format, the lead of `CELLS` over the default path is between 9.9 and 16.6 points at the three sizes. In
Markdown it is 0.4 points at 256 tokens and 14.6 and 24.0 points at 128 and 96 tokens.

## Known failures and limits

- With the same chunks, 2 of the 484 speed combinations differ in the *+column*/*+both* share by 0.2 points between
  the first and the final run (Markdown, `ROWS`, cell without spaces), because the script now resets the header at a
  blank line between merged parts. The final numbers are used.
- The trial merge with PR #14 at `fe952ab` failed one test in 2 of 4 runs: PR #14's own
  `test_chunk_text_linear_scaling_on_long_single_line` has a limit of 2 s of wall time and took 2.151 s on the busy
  machine; the output of the other failure was not kept. At `faf0caf` the merge passed in 3 of 3 runs, on a less busy
  machine.
- Upstream PR #1109 changes the text of the default table format. It conflicts with this branch in
  `hierarchical_chunker.py`. With the conflict resolved, 27 tests of this branch fail, because the text is no longer
  recognized and is split as lines. `TripletTableSerializer.get_table_layout()` has to be adapted when it is merged.
  (Measured at `fe952ab`, not repeated.)
- Upstream PR #1108 conflicts with fork main and upstream main in `line_chunker.py`, with or without this branch.
- `COLUMNS` needs more chunks than one would expect if long and short row names alternate, because rows with a long
  name are written apart from the others.
- The guard counts the tokens of every cell of a row that does not fit. This adds one tokenizer call for each such cell.
- Findings of the last review that are documented as limits and not fixed: two tables that share a caption leave a
  chunk with only that caption; a merged chunk can list a slice twice; a part can start in the middle of a word if a
  long caption comes before it; a caption longer than a chunk is in `doc_items` of its first chunk only.

Found in the existing code, and not changed here:

- `HybridChunker` with `merge_peers=False` writes empty chunks for the caption and the footnotes of a table.
- The default path writes `| - |` before each part of a table in the default format.
- With the default path and the Markdown serializer, `get_header_and_body_lines()` splits at U+2028 and a vertical
  tab (`splitlines`). A row then gets short and the split by columns drops whole columns (checked: column B is missing
  for `one\u2028two`). `table_split` is not affected. The Markdown serializer itself loses the text after `\r` in a
  header cell with compact tables.
- The default format drops the real header of a table with one column.
- `HybridChunker` also writes tables inside list items on the old path, with and without `table_split`.

## Not done

- No answers were generated, so the effect on the answers of a language model is not known.
- Retrieval was measured with one dataset and one embedding model.
- Times on an idle machine were not measured.
- `docling`, `docling-jobkit` and `docling-serve` were not changed. They do not pass on the setting or the slices.
- The fix in `faf0caf` was reviewed by nobody but its author. `TreeChunkExpander` and `PageChunkExpander` were not
  checked by the last review (the tests of the expanders pass).
- The setting was not tried on a real document set other than HiTab.
