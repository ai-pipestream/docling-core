"""Benchmark how HybridChunker splits tables that are larger than a chunk.

Times the paths without `table_split`, and each strategy of `table_split` if the
checkout has it. So the same script also runs on older checkouts:

    taskset -c 4 .venv/bin/python -P scripts/benchmark_table_split.py --output new.json
    PYTHONPATH=/path/to/older taskset -c 4 .venv/bin/python -P scripts/benchmark_table_split.py --output old.json
    .venv/bin/python -P scripts/benchmark_table_split.py --report old.json new.json

On a busy machine, run the checkouts in turns, case by case with `--only`, and more than
once. The report takes the best time of all files for the same revision.

The tables are generated from a fixed seed. Each value is unique, so what a chunk
holds is read from its text, in the same way for all paths. A value has its column
label and row name if they are next to it in the text, or in the header above it and
in the same line. Times are taken without the wrapper that counts tokenizer calls,
unless a case takes longer than `--budget`.
"""

import argparse
import json
import platform
import random
import re
import signal
import subprocess
import sys
import time
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from itertools import zip_longest
from pathlib import Path
from statistics import mean
from typing import Any

import tiktoken
from transformers import AutoTokenizer

import docling_core
from docling_core.transforms.chunker.hierarchical_chunker import ChunkingDocSerializer, ChunkingSerializerProvider
from docling_core.transforms.chunker.hybrid_chunker import HybridChunker
from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.transforms.chunker.tokenizer.openai import OpenAITokenizer
from docling_core.transforms.serializer.markdown import MarkdownParams, MarkdownTableSerializer
from docling_core.types.doc import DoclingDocument, TableCell, TableData

try:
    from docling_core.transforms.chunker.table_split import TableSplitGuard, TableSplitOptions, TableSplitStrategy
except ImportError:
    TableSplitGuard = TableSplitOptions = TableSplitStrategy = None

Grid = list[list[str]]

VALUE_RE = re.compile(r"(?<![0-9A-Za-z+/])\d{7}")

WORDS = (
    "account annual average balance capital change city coal cost country credit current demand district energy export "
    "factor final fixed forecast fuel gross growth height import income index interest labor level limit local margin "
    "market material mean median monthly net number operating output paid period plan power price product profit public "
    "quarter rate ratio region report reserve result revenue river sales sample season sector segment service share "
    "source station stock supply target tax total trade transport unit urban value volume wage water weight yield"
).split()


# ---------------------------------------------------------------------- tables


class Maker:
    """Makes tables in which every label and value is unique."""

    def __init__(self) -> None:
        self.random = random.Random(20261223)
        self.serial = 0

    def words(self, num: int) -> str:
        return " ".join(self.random.choice(WORDS) for _ in range(num))

    def value(self) -> str:
        self.serial += 1
        return f"{self.serial * 7919 % 1_000_003:07d}"

    def text(self, num_chars: int) -> str:
        """Sentences that start with a unique value."""
        text = self.value()
        while len(text) < num_chars:
            text += f" {self.words(self.random.randint(6, 14))}."
        return text[:num_chars].rstrip()

    def code(self, num_chars: int) -> str:
        """Characters without any whitespace, like an embedded image."""
        chars = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
        return self.value() + "".join(self.random.choices(chars, k=num_chars - 7))

    def grid(self, rows: int, cols: int, *, value: Callable[[], str] | None = None, label_words: int = 2) -> Grid:
        value = value or self.value
        header = ["Name", *(f"C{col:04d} {self.words(label_words)}" for col in range(1, cols))]
        return [header, *([f"R{row:05d} {self.words(2)}", *(value() for _ in range(1, cols))] for row in range(rows))]


def make_tables() -> dict[str, tuple[str, Grid]]:
    """Each case has a kind, for the report, and a table."""
    make = Maker()
    cases: dict[str, tuple[str, Grid]] = {}
    cases["ordinary: 60 rows x 6"] = "ordinary", make.grid(60, 6)
    cases["ordinary: 2,000 rows x 8"] = "ordinary", make.grid(2000, 8)
    cases["ordinary: 40 rows x 4, 300-char cells"] = "ordinary", make.grid(40, 4, value=lambda: make.text(300))
    cases["wide: 40 rows x 60"] = "wide", make.grid(40, 60)
    cases["wide: 5 rows x 2,000"] = "wide", make.grid(5, 2000)
    cases["wide: 300 rows x 200"] = "wide", make.grid(300, 200)
    cases["wide: 40 rows x 12, 40-word labels"] = "wide", make.grid(40, 12, label_words=40)

    grid = make.grid(200, 6)
    grid[100][3] = make.text(200_000)
    cases["pathological: 200 rows x 6, one 200k-char cell"] = "pathological", grid
    grid = make.grid(200, 6)
    grid[100][3] = make.code(200_000)
    cases["pathological: same, cell without spaces"] = "pathological", grid
    grid = make.grid(200, 6)
    grid[100][1:] = [make.text(20_000) for _ in range(5)]
    cases["pathological: 200 rows x 6, one row of 20k-char cells"] = "pathological", grid
    grid = make.grid(40, 60)
    grid[20][30] = make.text(200_000)
    cases["pathological: 40 rows x 60, one 200k-char cell"] = "pathological", grid
    return cases


def make_doc(grid: Grid) -> DoclingDocument:
    doc = DoclingDocument(name="benchmark")
    doc.add_heading("Quarterly figures")
    data = TableData(num_rows=len(grid), num_cols=len(grid[0]))
    for row, texts in enumerate(grid):
        for col, text in enumerate(texts):
            data.table_cells.append(
                TableCell(
                    text=text,
                    start_row_offset_idx=row,
                    end_row_offset_idx=row + 1,
                    start_col_offset_idx=col,
                    end_col_offset_idx=col + 1,
                    column_header=row == 0,
                )
            )
    doc.add_table(data=data)
    return doc


# ---------------------------------------------------------------------- setups


class MarkdownProvider(ChunkingSerializerProvider):
    def get_serializer(self, doc: DoclingDocument) -> ChunkingDocSerializer:
        return ChunkingDocSerializer(
            doc=doc,
            table_serializer=MarkdownTableSerializer(),
            params=MarkdownParams(image_placeholder="", compact_tables=True),
        )


FORMATS = {"triplet": ChunkingSerializerProvider(), "markdown": MarkdownProvider()}


def make_tokenizers() -> dict[str, BaseTokenizer]:
    minilm = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2", local_files_only=True)
    return {
        "MiniLM WordPiece, 256": HuggingFaceTokenizer(tokenizer=minilm, max_tokens=256),
        "tiktoken o200k_base, 512": OpenAITokenizer(tokenizer=tiktoken.get_encoding("o200k_base"), max_tokens=512),
    }


def make_modes() -> dict[str, dict[str, Any]]:
    modes: dict[str, dict[str, Any]] = {
        "default": {},
        "default, omit_header_on_overflow": {"omit_header_on_overflow": True},
    }
    if TableSplitOptions is not None:
        guard = TableSplitGuard(strategy=TableSplitStrategy.ANYWHERE, max_cell_ratio=4)
        for strategy in TableSplitStrategy:
            modes[strategy.value] = {"table_split": TableSplitOptions(strategy=strategy)}
            if strategy != TableSplitStrategy.ANYWHERE:
                options = TableSplitOptions(strategy=strategy, guard=guard)
                modes[f"{strategy.value}, guard anywhere at 4x"] = {"table_split": options}
    return modes


class CountingTokenizer(BaseTokenizer):
    """Records the calls to another tokenizer."""

    inner: BaseTokenizer
    calls: int = 0
    chars: int = 0

    def count_tokens(self, text: str) -> int:
        self.calls += 1
        self.chars += len(text)
        return self.inner.count_tokens(text)

    def get_max_tokens(self) -> int:
        return self.inner.get_max_tokens()

    def get_tokenizer(self) -> Any:
        return self.inner.get_tokenizer()


# ---------------------------------------------------------------- measurements


class CaseTimeout(Exception):
    """A case took too long."""


@contextmanager
def time_limit(seconds: int) -> Iterator[None]:
    def stop(signum: int, frame: Any) -> None:
        raise CaseTimeout

    previous = signal.signal(signal.SIGALRM, stop)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def find_values(
    text: str, format_name: str, label_of: dict[str, str], name_of: dict[str, str]
) -> Iterator[tuple[str, bool, bool]]:
    """Find the values of a table in a chunk, and whether each one has its column label and its row name."""
    if format_name == "triplet":
        for match in VALUE_RE.finditer(text):
            key = match.group()
            before = text[: match.start()]
            label, name = label_of.get(key), name_of.get(key)
            if label is not None and name is not None:
                column = before.endswith(f"{label} = ")
                yield key, column, before.endswith((f"{name}, {label} = ", f"{name} = "))
        return
    header: list[str] = []
    lines = [[cell.strip() for cell in line.strip().removeprefix("|").split("|")] for line in text.split("\n")]
    for idx, cells in enumerate(lines):
        if cells == [""]:
            header = []  # the end of this part of the table
            continue
        if idx + 1 < len(lines) and lines[idx + 1][0] == "-":
            header = cells
            continue
        for label, cell in zip_longest(header[: len(cells)], cells, fillvalue=""):
            match = VALUE_RE.match(cell)
            if match and match.group() in label_of:
                key = match.group()
                yield key, label == label_of[key], name_of[key] in cells


def describe_chunks(
    grid: Grid, format_name: str, texts: list[str], embed_texts: list[str], tokenizer: BaseTokenizer
) -> dict[str, Any]:
    """Read from the text of the chunks how much of the table they keep together."""
    budget = tokenizer.get_max_tokens()
    tokens = [tokenizer.count_tokens(text) for text in embed_texts]
    header, *rows = grid
    # The first seven digits of each value are unique.
    value_of = {value[:7]: value for row in rows for value in row[1:]}
    label_of = {value[:7]: label for row in rows for label, value in zip(header[1:], row[1:])}
    name_of = {value[:7]: row[0] for row in rows for value in row[1:]}
    whole, with_column, with_row = set(), set(), set()
    with_both: dict[str, set[int]] = {}
    for idx, text in enumerate(texts):
        for key, column, named in find_values(text, format_name, label_of, name_of):
            if value_of[key] not in text:
                continue
            whole.add(key)
            if column:
                with_column.add(key)
            if named:
                with_row.add(key)
            if column and named:
                with_both.setdefault(key, set()).add(idx)
    full_rows = sum(bool(set.intersection(*(with_both.get(value[:7], set()) for value in row[1:]))) for row in rows)
    return {
        "chunks": len(texts),
        "tokens": sum(tokens),
        "max_tokens": max(tokens),
        "min_tokens": min(tokens),
        "fill": mean(tokens) / budget,
        "over_budget": sum(count > budget for count in tokens),
        "values": len(value_of),
        "whole": len(whole) / len(value_of),
        "with_column": len(with_column) / len(value_of),
        "with_row": len(with_row) / len(value_of),
        "with_both": len(with_both) / len(value_of),
        "full_rows": full_rows / len(rows),
    }


def run_case(
    doc: DoclingDocument, grid: Grid, format_name: str, chunker_args: dict[str, Any], args: argparse.Namespace
) -> dict[str, Any]:
    tokenizer = chunker_args.pop("tokenizer")
    result: dict[str, Any] = {}
    try:
        with time_limit(args.timeout), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            counter = CountingTokenizer(inner=tokenizer)
            chunker = HybridChunker(tokenizer=counter, **chunker_args)
            wall_start, cpu_start = time.perf_counter(), time.process_time()
            chunks = list(chunker.chunk(doc))
            cpu, wall = [time.process_time() - cpu_start], [time.perf_counter() - wall_start]
            result["calls"], result["chars"] = counter.calls, counter.chars
            embed_texts = [chunker.contextualize(chunk) for chunk in chunks]
            result |= describe_chunks(grid, format_name, [chunk.text for chunk in chunks], embed_texts, tokenizer)

            chunker = HybridChunker(tokenizer=tokenizer, **chunker_args)
            if wall[0] < args.budget:
                # The first run was with the wrapper. It only counts if a case is too slow to be repeated.
                cpu, wall = [], []
            started = time.perf_counter()
            while not wall or (wall[0] < args.budget and len(wall) < args.repeat):
                if time.perf_counter() - started > args.budget:
                    break
                wall_start, cpu_start = time.perf_counter(), time.process_time()
                for _ in chunker.chunk(doc):
                    pass
                cpu.append(time.process_time() - cpu_start)
                wall.append(time.perf_counter() - wall_start)
            result |= {"wall": min(wall), "cpu": min(cpu), "runs": wall}
            serialize = []
            for _ in range(3):
                cpu_start = time.process_time()
                for _ in chunker._inner_chunker.chunk(doc):
                    pass
                serialize.append(time.process_time() - cpu_start)
            result["cpu_serialize"] = min(serialize)
    except CaseTimeout:
        result["timeout"] = args.timeout
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"[:300]
    return result


def describe_environment() -> dict[str, Any]:
    root = Path(docling_core.__file__).parents[1]

    def git(*command: str) -> str:
        return subprocess.run(["git", "-C", str(root), *command], capture_output=True, text=True).stdout.strip()

    cpu = next((line.split(":")[1].strip() for line in open("/proc/cpuinfo") if line.startswith("model name")), "")
    return {
        "revision": git("rev-parse", "--short", "HEAD"),
        "changed_files": git("status", "--short", "--", "docling_core").splitlines(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": cpu,
        "load": Path("/proc/loadavg").read_text().split()[:3],
    }


def run(args: argparse.Namespace) -> None:
    results = []
    environment = describe_environment()
    print(environment, file=sys.stderr)
    tables = {name: case for name, case in make_tables().items() if args.only in name}
    for name, (kind, grid) in tables.items():
        doc = make_doc(grid)
        for tokenizer_name, tokenizer in make_tokenizers().items():
            for format_name, provider in FORMATS.items():
                for mode, mode_args in make_modes().items():
                    if args.mode and mode not in args.mode:
                        continue
                    chunker_args = {"tokenizer": tokenizer, "serializer_provider": provider, **mode_args}
                    result = run_case(doc, grid, format_name, chunker_args, args)
                    key = {"case": name, "kind": kind, "tokenizer": tokenizer_name, "format": format_name, "mode": mode}
                    results.append(key | result)
                    print(*key.values(), summarize(result), sep=" | ", file=sys.stderr, flush=True)
    environment["load_at_end"] = Path("/proc/loadavg").read_text().split()[:3]
    Path(args.output).write_text(json.dumps({"environment": environment, "results": results}, indent=1))


def summarize(result: dict[str, Any]) -> str:
    if "timeout" in result:
        return f"stopped after {result['timeout']} s"
    if "error" in result:
        return result["error"]
    return (
        f"{result['wall'] * 1000:.1f} ms | {result['calls']} calls | {result['chars'] / 1000:.0f}k chars | "
        f"{result['chunks']} chunks | {result['fill']:.0%} fill | {result['over_budget']} over | "
        f"{result['whole']:.1%} whole | {result['with_column']:.1%} column | {result['with_row']:.1%} row | "
        f"{result['with_both']:.1%} both | {result['full_rows']:.1%} full rows"
    )


def report(paths: list[str]) -> None:
    """Print the results as Markdown tables."""
    rows: dict[tuple[str, str, str], dict[str, dict[str, Any]]] = {}
    for path in paths:
        data = json.loads(Path(path).read_text())
        for result in data["results"]:
            key = (result["case"], result["tokenizer"], result["format"])
            label = f"{result['mode']} ({data['environment']['revision']})"
            others = rows.setdefault(key, {})
            if label not in others or rank(result) < rank(others[label]):
                others[label] = result
    for (case, tokenizer, format_name), results in rows.items():
        print(f"\n### {case}; {format_name}; {tokenizer}\n")
        print(
            "| Mode | CPU time | Tokenizer calls | Characters | Chunks | Fill | Over budget | Whole | +column | +row | +both | Full rows |"
        )
        print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for label, result in results.items():
            print(f"| {label} | {summarize_row(result)} |")


def rank(result: dict[str, Any]) -> tuple[bool, float]:
    """Put the fastest result first, and those without a complete one last."""
    if "timeout" in result or "error" in result:
        return True, -result.get("timeout", 0)
    return False, result["cpu"]


def summarize_row(result: dict[str, Any]) -> str:
    if "timeout" in result or "error" in result:
        return " | ".join([summarize(result), *[""] * 10])
    shares = [f"{result[key]:.1%}" for key in ("whole", "with_column", "with_row", "with_both", "full_rows")]
    return " | ".join(
        [
            f"{result['cpu'] * 1000:,.1f} ms",
            f"{result['calls']:,}",
            f"{result['chars']:,}",
            f"{result['chunks']:,}",
            f"{result['fill']:.0%}",
            f"{result['over_budget']:,}",
            *shares,
        ]
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output", default="benchmark_table_split.json")
    parser.add_argument("--only", default="", help="run the cases with this text in their name")
    parser.add_argument("--mode", action="append", help="run only this mode; can be repeated")
    parser.add_argument("--repeat", type=int, default=10, help="most timed runs of a case; the best one counts")
    parser.add_argument("--budget", type=float, default=10, help="seconds after which a case is not repeated")
    parser.add_argument("--timeout", type=int, default=300, help="seconds after which a case is stopped")
    parser.add_argument("--report", nargs="+", metavar="JSON", help="print results as Markdown instead of measuring")
    args = parser.parse_args()
    if args.report:
        report(args.report)
    else:
        run(args)


if __name__ == "__main__":
    main()
