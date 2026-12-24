"""Measure how the ways to split a table affect retrieval of the cells that answer a question.

The data is HiTab (https://github.com/microsoft/HiTab, files data/dev_samples.jsonl,
data/test_samples.jsonl and data/tables.zip), which marks these cells for each question.

    python scripts/benchmark_table_retrieval.py chunk --data HITAB_DIR --model MODEL_DIR --tokens 128 --out chunks.json
    python scripts/benchmark_table_retrieval.py score --model MODEL_DIR --chunks chunks.json --out scores.json

`score` needs torch and numpy, which docling-core does not depend on. The model
has to be one that uses the first token as the embedding, such as bge-small-en-v1.5.

A question counts as covered if, for each of its cells, one of the retrieved chunks
of the right table shows the value together with its column label and row name. The
columns with "no label" ask only for the value and the row name.
Chunks are taken by rank for as long as their tokens fit in a fixed number, so ways
that write more or larger chunks have no advantage.
"""

import argparse
import ast
import json
import sys
import warnings
from collections import Counter
from collections.abc import Iterator
from multiprocessing import get_context
from pathlib import Path
from typing import Any

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
CONTEXT_SIZES = (256, 512, 1024)


# ---------------------------------------------------------------------- chunk


def count_header_rows(table: dict[str, Any]) -> int:
    """Count the header rows: those in the tree of column labels, and all that their merged cells reach.

    The tree leaves out a row with the units, although the first cell of the header covers it too.
    The field "top_header_rows_num" has one row too many in the other tables.
    """

    def walk(node: dict[str, Any]) -> Iterator[int]:
        yield node["row_index"]
        for child in node.get("children", []):
            yield from walk(child)

    num_rows = max(walk(table["top_root"])) + 1
    for region in sorted(table["merged_regions"], key=lambda region: region["first_row"]):
        if region["first_row"] < num_rows:
            num_rows = max(num_rows, region["last_row"] + 1)
    return num_rows


def make_doc(table: dict[str, Any]) -> Any:
    from docling_core.types.doc import DoclingDocument, TableCell, TableData

    grid, num_header, num_key = table["texts"], count_header_rows(table), table["left_header_columns_num"]
    spans = {(region["first_row"], region["first_column"]): region for region in table["merged_regions"]}
    covered = {
        (row, col)
        for region in table["merged_regions"]
        for row in range(region["first_row"], region["last_row"] + 1)
        for col in range(region["first_column"], region["last_column"] + 1)
    } - set(spans)
    data = TableData(num_rows=len(grid), num_cols=len(grid[0]))
    for row, texts in enumerate(grid):
        for col, text in enumerate(texts):
            if (row, col) in covered:
                continue
            region = spans.get((row, col), {"last_row": row, "last_column": col})
            end_row, end_col = region["last_row"] + 1, region["last_column"] + 1
            data.table_cells.append(
                TableCell(
                    text=str(text),
                    start_row_offset_idx=row,
                    end_row_offset_idx=end_row,
                    row_span=end_row - row,
                    start_col_offset_idx=col,
                    end_col_offset_idx=end_col,
                    col_span=end_col - col,
                    column_header=row < num_header,
                    row_header=row >= num_header and col < num_key,
                )
            )
    doc = DoclingDocument(name="table")
    if table["title"].strip():
        doc.add_heading(table["title"])
    doc.add_table(data=data)
    return doc


def find_evidence(text: str, name: str, label: str, value: str, *, triplet: bool) -> tuple[bool, bool]:
    """Whether a chunk shows a value with its row name, and whether the column label is there too."""
    if triplet:
        wanted = f"{name}, {label} = {value}"
        start = text.find(wanted)
        while start >= 0:
            after = text[start + len(wanted) :]
            if not after or after.startswith((". ", "\n", " |")) or after == ".":
                return True, True
            start = text.find(wanted, start + 1)
        return False, False
    from docling_core.transforms.serializer.markdown import MARKDOWN_SEPARATOR_ROW_RE, _split_markdown_row

    header: list[str] = []
    named = False
    lines = text.split("\n")
    for idx, line in enumerate(lines):
        if not line.startswith("|"):
            header = []
            continue
        if MARKDOWN_SEPARATOR_ROW_RE.match(line):
            continue
        cells = _split_markdown_row(line)
        if idx + 1 < len(lines) and MARKDOWN_SEPARATOR_ROW_RE.match(lines[idx + 1]):
            header = cells
        elif name in cells and value in cells:
            named = True
            if len(cells) == len(header) and (value, label) in zip(cells, header):
                return True, True
    return named, False


def chunk(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    from docling_core.transforms.chunker import HybridChunker, TableSplitOptions, TableSplitStrategy
    from docling_core.transforms.chunker.hierarchical_chunker import ChunkingDocSerializer, ChunkingSerializerProvider
    from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
    from docling_core.transforms.serializer.markdown import MarkdownParams, MarkdownTableSerializer

    class MarkdownProvider(ChunkingSerializerProvider):
        def get_serializer(self, doc: Any) -> ChunkingDocSerializer:
            params = MarkdownParams(image_placeholder="", compact_tables=True)
            return ChunkingDocSerializer(doc=doc, table_serializer=MarkdownTableSerializer(), params=params)

    providers = {"triplet": ChunkingSerializerProvider(), "markdown": MarkdownProvider()}
    modes: dict[str, dict[str, Any]] = {"default": {}, "default, omit_header_on_overflow": {}}
    modes["default, omit_header_on_overflow"]["omit_header_on_overflow"] = True
    for strategy in TableSplitStrategy:
        modes[strategy.value] = {"table_split": TableSplitOptions(strategy=strategy)}
    modes["cells, no row name"] = {
        "table_split": TableSplitOptions(strategy=TableSplitStrategy.CELLS, repeat_row_name=False)
    }
    for ratio in (0.25, 0.75):
        options = TableSplitOptions(strategy=TableSplitStrategy.CELLS, max_label_ratio=ratio)
        modes[f"cells, max_label_ratio={ratio}"] = {"table_split": options}

    hf_tokenizer = AutoTokenizer.from_pretrained(args.model)
    tokenizer = HuggingFaceTokenizer(tokenizer=hf_tokenizer, max_tokens=args.tokens)
    for limit in args.control or []:
        smaller = HuggingFaceTokenizer(tokenizer=hf_tokenizer, max_tokens=limit)
        modes[f"default, {limit} tokens"] = {"tokenizer": smaller}
    questions: dict[str, list[dict[str, Any]]] = {}
    skipped: Counter[str] = Counter()
    for split in ("dev", "test"):
        for line in (args.data / f"{split}_samples.jsonl").read_text().splitlines():
            sample = json.loads(line)
            cells = [ast.literal_eval(cell) for cell in sample["reference_cells_map"].values()]
            questions.setdefault(sample["table_id"], []).append({"question": sample["question"], "cells": cells})

    result: dict[str, Any] = {"tokens": args.tokens, "questions": [], "setups": {}}
    tables = {}
    for table_id, samples in questions.items():
        table = json.loads(next(args.data.glob(f"**/raw/{table_id}.json")).read_text())
        doc = make_doc(table)
        num_header, num_cols = count_header_rows(table), len(table["texts"][0])
        layouts = {}
        for name, provider in providers.items():
            serializer = provider.get_serializer(doc)
            text = serializer.serialize(item=doc.tables[0]).text
            layouts[name] = serializer.table_serializer.get_table_layout(
                table_text=text,
                item=doc.tables[0],
                doc_serializer=serializer,
                doc=doc,
                **serializer.params.model_dump(),
            )
        kept = []
        for sample in samples:
            # Only values, not labels.
            if not sample["cells"]:
                skipped["no cells"] += 1
            elif any(row < num_header or col == 0 for row, col in sample["cells"]):
                skipped["a cell in the header or the first column"] += 1
            elif not all(layouts.values()) or any(
                row >= len(table["texts"]) or col >= num_cols for row, col in sample["cells"]
            ):
                skipped["other"] += 1
            else:
                kept.append(sample)
        if not kept:
            continue
        tables[table_id] = (doc, layouts, kept)
        for sample in kept:
            markdown = layouts["markdown"]
            sizes = []
            for row, _ in sample["cells"]:
                row_text = markdown.render(
                    header=markdown.header, rows=[markdown.rows[row - markdown.first_row]], has_key=True
                )
                sizes.append(tokenizer.count_tokens(f"{table['title']}\n{row_text}"))
            sample["row_too_large"] = max(sizes) > args.tokens
            result["questions"].append({"table": table_id, **sample})

    for format_name, provider in providers.items():
        for mode, mode_args in modes.items():
            chunker = HybridChunker(**{"tokenizer": tokenizer, "serializer_provider": provider, **mode_args})
            chunks, evidence = [], []
            for table_id, (doc, layouts, samples) in tables.items():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    parts = list(chunker.chunk(doc))
                first = len(chunks)
                for part in parts:
                    text = chunker.contextualize(part)
                    chunks.append({"table": table_id, "text": text, "tokens": tokenizer.count_tokens(text)})
                layout = layouts[format_name]
                for sample in samples:
                    named_holders, holders = [], []
                    for row, col in sample["cells"]:
                        cells = layout.rows[row - layout.first_row]
                        wanted = (cells[0], layout.header[col], cells[col])
                        found = [find_evidence(part.text, *wanted, triplet=format_name == "triplet") for part in parts]
                        named_holders.append([first + idx for idx, (named, _) in enumerate(found) if named])
                        holders.append([first + idx for idx, (_, labelled) in enumerate(found) if labelled])
                    evidence.append((named_holders, holders))
            result["setups"][f"{format_name}; {mode}"] = {"chunks": chunks, "evidence": evidence}
            mean_tokens = sum(item["tokens"] for item in chunks) / len(chunks)
            print(f"{format_name}; {mode}: {len(chunks)} chunks, {mean_tokens:.1f} tokens", file=sys.stderr, flush=True)
    print(f"{len(tables)} tables, {len(result['questions'])} questions, skipped: {dict(skipped)}", file=sys.stderr)
    result["tables"], result["skipped"] = len(tables), skipped
    args.out.write_text(json.dumps(result))


# ---------------------------------------------------------------------- score


MODEL: list[Any] = []


def load_model(path: str) -> None:
    """Load the embedding model in a worker."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    torch.set_num_threads(1)
    MODEL[:] = [AutoTokenizer.from_pretrained(path), AutoModel.from_pretrained(path).eval()]


def embed(texts: list[str]) -> Any:
    """Embed a batch of texts in a worker."""
    import torch

    tokenizer, model = MODEL
    with torch.inference_mode():
        batch = tokenizer(texts, padding=True, truncation=True, return_tensors="pt")
        hidden = model(**batch).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(hidden, dim=1).numpy()


def score(args: argparse.Namespace) -> None:
    import numpy as np

    data = json.loads(args.chunks.read_text())
    questions = data["questions"]
    queries = [QUERY_PREFIX + question["question"] for question in questions]
    texts = {chunk["text"] for content in data["setups"].values() for chunk in content["chunks"]}
    # Setups share many chunks, so each text is embedded once. Texts of similar length go together.
    distinct = sorted({*queries, *texts}, key=lambda text: (len(text), text))
    batches = [distinct[start : start + 64] for start in range(0, len(distinct), 64)]
    parts = []
    with get_context("spawn").Pool(args.workers, load_model, (args.model,)) as pool:
        for part in pool.imap(embed, batches):
            parts.append(part)
            if len(parts) % 100 == 0:
                print(f"{len(parts)} of {len(batches)} batches", file=sys.stderr, flush=True)
    vectors = np.concatenate(parts)
    position = {text: idx for idx, text in enumerate(distinct)}

    query_vectors = vectors[[position[query] for query in queries]]
    too_large = np.array([question["row_too_large"] for question in questions])
    output: dict[str, Any] = {"tokens": data["tokens"], "questions": len(questions), "too_large": int(too_large.sum())}
    output["setups"] = {}
    for setup, content in data["setups"].items():
        chunks = content["chunks"]
        chunk_vectors = vectors[[position[chunk["text"]] for chunk in chunks]]
        tokens = np.array([chunk["tokens"] for chunk in chunks])
        table_of = np.array([chunk["table"] for chunk in chunks])
        rows = []
        for idx, question in enumerate(questions):
            similarity = chunk_vectors @ query_vectors[idx]
            order = np.argsort(-similarity, kind="stable")
            own = table_of[order] == question["table"]
            named_holders, holders = content["evidence"][idx]
            row = {"possible": all(holders), "rank": int(np.argmax(own)) + 1}
            for scope, ranked in (("all", order), ("table", order[own])):
                spent = np.cumsum(tokens[ranked])
                for size in CONTEXT_SIZES:
                    taken = set(ranked[: int(np.searchsorted(spent, size, side="right"))].tolist())
                    row[f"{scope}@{size}"] = all(taken.intersection(holder) for holder in holders)
                    row[f"{scope}@{size}, no label"] = all(taken.intersection(holder) for holder in named_holders)
            rows.append(row)
        output["setups"][setup] = {
            "chunks": len(chunks),
            "mean_tokens": float(tokens.mean()),
            "max_tokens": int(tokens.max()),
            "rows": {key: [row[key] for row in rows] for key in rows[0]},
        }
        print(setup, "scored", file=sys.stderr, flush=True)
    output["row_too_large"] = too_large.tolist()
    output["tables"] = [question["table"] for question in questions]
    args.out.write_text(json.dumps(output))
    report(output)


def report(output: dict[str, Any]) -> None:
    """Print shares of covered questions, with the difference to the default path of the same format."""
    import numpy as np

    table_ids = sorted(set(output["tables"]))
    table_index = np.array([table_ids.index(table) for table in output["tables"]])
    # Questions about the same table are not independent, so whole tables are drawn.
    draws = np.random.default_rng(0).integers(0, len(table_ids), size=(2000, len(table_ids)))
    weights = np.stack([np.bincount(draw, minlength=len(table_ids)) for draw in draws])
    large = np.array(output["row_too_large"])
    for title, subset in (("All questions", np.ones_like(large)), ("Questions whose row does not fit", large)):
        print(f"\n### {title} ({int(subset.sum())}), chunks of at most {output['tokens']} tokens\n")
        columns = ["possible", "all@512", "all@1024", "table@512", "all@512, no label", "table@512, no label"]
        print("| Setup | Chunks | Mean tokens | MRR of table | " + " | ".join(columns) + " |")
        print("|---|---:|---:|---:|" + "---:|" * len(columns))
        for setup, content in output["setups"].items():
            base = output["setups"][f"{setup.split(';')[0]}; default"]["rows"]
            parts = [setup, f"{content['chunks']:,}", f"{content['mean_tokens']:.0f}"]
            for column in ("rank", *columns):
                values, others = (np.array(rows[column], dtype=float) for rows in (content["rows"], base))
                if column == "rank":
                    values, others = 1 / values, 1 / others
                text = f"{values[subset].mean():.3f}" if column == "rank" else f"{values[subset].mean():.1%}"
                if content["rows"] is not base:
                    sums = np.bincount(table_index, weights=(values - others) * subset, minlength=len(table_ids))
                    counts = np.bincount(table_index, weights=subset.astype(float), minlength=len(table_ids))
                    low, high = np.percentile((weights @ sums) / (weights @ counts), [2.5, 97.5])
                    if column == "rank":
                        text += f" ({low:+.3f} to {high:+.3f})"
                    else:
                        text += f" ({low * 100:+.1f} to {high * 100:+.1f})"
                parts.append(text)
            print("| " + " | ".join(parts) + " |")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    chunk_parser = commands.add_parser("chunk", help="split the tables in every way")
    chunk_parser.add_argument("--data", type=Path, required=True, help="directory with the HiTab files")
    chunk_parser.add_argument("--tokens", type=int, required=True, help="the largest number of tokens in a chunk")
    chunk_parser.add_argument(
        "--control",
        type=int,
        action="append",
        help="also run the default path with this smaller limit; can be repeated",
    )
    chunk_parser.add_argument("--model", required=True)
    chunk_parser.add_argument("--out", type=Path, required=True)
    chunk_parser.set_defaults(run=chunk)
    score_parser = commands.add_parser("score", help="embed chunks and questions, and compare")
    score_parser.add_argument("--chunks", type=Path, required=True)
    score_parser.add_argument("--model", required=True)
    score_parser.add_argument("--out", type=Path, required=True)
    score_parser.add_argument("--workers", type=int, default=8, help="processes that embed, with one thread each")
    score_parser.set_defaults(run=score)
    report_parser = commands.add_parser("report", help="print the scores again")
    report_parser.add_argument("scores", type=Path)
    report_parser.set_defaults(run=lambda args: report(json.loads(args.scores.read_text())))
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
