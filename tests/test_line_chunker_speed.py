"""Tests that pin how much tokenizer work the line chunker does.

They count tokenizer calls and tokenized characters, so they do not depend on
how fast the machine is.
"""

from typing import Any

import pytest
import tiktoken
from transformers import AutoTokenizer

from docling_core.transforms.chunker.line_chunker import LineBasedTokenChunker
from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.transforms.chunker.tokenizer.openai import OpenAITokenizer

EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"


class CountingTokenizer(BaseTokenizer):
    """Wraps a tokenizer and records each `count_tokens` call."""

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

    def reset(self) -> None:
        self.calls = 0
        self.chars = 0


@pytest.fixture(scope="module")
def wordpiece() -> BaseTokenizer:
    return HuggingFaceTokenizer(tokenizer=AutoTokenizer.from_pretrained(EMBED_MODEL_ID), max_tokens=512)


@pytest.fixture(scope="module")
def bpe() -> BaseTokenizer:
    return OpenAITokenizer(tokenizer=tiktoken.get_encoding("cl100k_base"), max_tokens=8192)


def _row(index: int, cells: int = 6) -> str:
    return "| " + " | ".join(f"cell {index} {c} value" for c in range(cells)) + " |\n"


def test_fitting_lines_cost_at_most_one_count_each(wordpiece):
    """Lines that all fit in one chunk need no more than one count per line."""
    counting = CountingTokenizer(inner=wordpiece)
    chunker = LineBasedTokenChunker(tokenizer=counting, max_tokens_override=512)
    lines = [_row(i, cells=2) for i in range(12)]
    assert wordpiece.count_tokens("".join(lines)) <= 512

    counting.reset()
    chunks = chunker.chunk_text(lines)

    assert chunks == ["".join(lines)]
    assert counting.calls <= len(lines)


def _greedy_reference(tokenizer: BaseTokenizer, lines: list[str], max_tokens: int, prefix: str) -> list[str]:
    """Pack lines one at a time, counting the whole chunk for each line.

    Only valid when every line fits into a fresh chunk.
    """
    chunks: list[str] = []
    current = prefix
    for line in lines:
        if tokenizer.count_tokens(current + line) <= max_tokens:
            current += line
        else:
            chunks.append(current)
            current = prefix + line
    if current != prefix:
        chunks.append(current)
    return chunks


@pytest.mark.parametrize("tokenizer_name", ["wordpiece", "bpe"])
@pytest.mark.parametrize("max_tokens", [48, 200, 512])
@pytest.mark.parametrize("prefix", ["", "| a | b |\n| --- | --- |\n"])
def test_batched_lines_match_line_by_line_packing(tokenizer_name, max_tokens, prefix, request):
    """Taking several lines per count gives the same chunks as taking one line per count."""
    tokenizer = request.getfixturevalue(tokenizer_name)
    lines = [_row(i, cells=1 + i % 4) for i in range(150)]
    chunker = LineBasedTokenChunker(tokenizer=tokenizer, max_tokens_override=max_tokens, prefix=prefix)

    chunks = chunker.chunk_text(lines)

    assert chunks == _greedy_reference(tokenizer, lines, max_tokens, prefix)


@pytest.mark.parametrize("max_tokens", [512, 8192])
def test_fitting_lines_are_not_recounted_per_line(bpe, max_tokens):
    """The work for short lines must not grow with the number of lines in a chunk."""
    counting = CountingTokenizer(inner=bpe)
    chunker = LineBasedTokenChunker(tokenizer=counting, max_tokens_override=max_tokens)
    lines = [_row(i) for i in range(1000)]
    text = "".join(lines)

    counting.reset()
    chunks = chunker.chunk_text(lines)

    assert "".join(chunks) == text
    assert all(bpe.count_tokens(chunk) <= max_tokens for chunk in chunks)
    # One count per line of the growing chunk costs about 15 times the input at
    # 512 tokens and about 200 times at 8192.
    assert counting.chars <= 8 * len(text)
    assert counting.calls <= 8 * len(chunks) + 8


def test_lines_without_tokens_are_batched(wordpiece):
    """Lines that add no tokens give no tokens-per-character estimate, and must still be taken."""
    counting = CountingTokenizer(inner=wordpiece)
    chunker = LineBasedTokenChunker(tokenizer=counting, max_tokens_override=16)
    lines = ["\n"] * 200 + ["word\n"] * 40
    assert wordpiece.count_tokens("\n" * 200) == 0

    counting.reset()
    chunks = chunker.chunk_text(lines)

    assert "".join(chunks) == "".join(lines)
    assert all(wordpiece.count_tokens(chunk) <= 16 for chunk in chunks)
    assert chunks == _greedy_reference(wordpiece, lines, 16, "")
    assert counting.calls < len(lines)


@pytest.mark.parametrize("tokenizer_name", ["wordpiece", "bpe"])
def test_long_line_work_grows_linearly(tokenizer_name, request):
    """Doubling the length of one long line must double the tokenizer work, not quadruple it."""
    tokenizer = request.getfixturevalue(tokenizer_name)
    counting = CountingTokenizer(inner=tokenizer)
    prefix = "H: "
    chunker = LineBasedTokenChunker(tokenizer=counting, max_tokens_override=512, prefix=prefix)

    work_per_char = []
    for words in (20_000, 40_000):
        line = "word " * words
        counting.reset()
        chunks = chunker.chunk_text([line])
        work_per_char.append(counting.chars / len(line))

        assert "".join(chunk.removeprefix(prefix) for chunk in chunks) == line
        assert all(tokenizer.count_tokens(chunk) <= 512 for chunk in chunks)

    # Searching the whole rest of the line for each chunk costs about 94 and 173
    # times the input at these two lengths.
    assert work_per_char[0] <= 30
    assert work_per_char[1] <= 1.15 * work_per_char[0]


def test_lines_without_line_ends_match_line_by_line_packing(wordpiece):
    """Without a line end the next line joins the last word, so the count can drop when a line is added."""
    lines = [" " * 1000 + "zqxv" * 22 + "zq", "xyzxyzxyz", "zq"]
    assert wordpiece.count_tokens(lines[0]) <= 95 < wordpiece.count_tokens("".join(lines[:2]))
    assert wordpiece.count_tokens("".join(lines)) == 1
    chunker = LineBasedTokenChunker(tokenizer=wordpiece, max_tokens_override=95)

    chunks = chunker.chunk_text(lines)

    assert chunks == _greedy_reference(wordpiece, lines, 95, "")
    assert len(chunks) == 2


@pytest.mark.parametrize("tokenizer_name", ["wordpiece", "bpe"])
@pytest.mark.parametrize(
    "lines",
    [
        pytest.param([_row(i, cells=20) for i in range(200)], id="few-lines-per-chunk"),
        pytest.param(
            [_row(i) if i % 2 else "|" + (" " * 30 + "|") * 6 + "\n" for i in range(600)], id="dense-and-padded"
        ),
        pytest.param(
            ["0123456789abcdef" * 20 + "\n" if i % 18 == 0 else _row(i) for i in range(600)], id="hex-and-rows"
        ),
    ],
)
def test_no_more_work_than_counting_line_by_line(tokenizer_name, lines, request):
    """Lines of mixed density, or few lines per chunk, must not cost more than one count per line."""
    counting = CountingTokenizer(inner=request.getfixturevalue(tokenizer_name))
    expected = _greedy_reference(counting, lines, 512, "")
    line_by_line = counting.chars
    chunker = LineBasedTokenChunker(tokenizer=counting, max_tokens_override=512)

    counting.reset()
    chunks = chunker.chunk_text(lines)

    assert chunks == expected
    assert counting.chars <= line_by_line


def test_guess_that_ends_on_a_line_without_a_line_end(wordpiece):
    """The line after it joins its last word, so only a count of the joined text can tell if it fits."""
    lines = [f"| cell {i} value |\n" for i in range(3)] + ["zqxv" * 20 + "zq", "xyz" * 12 + " tail words here\n"]
    assert wordpiece.count_tokens("".join(lines[:4])) + wordpiece.count_tokens(lines[4]) > 110 + 8
    assert wordpiece.count_tokens("".join(lines)) <= 110
    chunker = LineBasedTokenChunker(tokenizer=wordpiece, max_tokens_override=110)

    assert chunker.chunk_text(lines) == ["".join(lines)]


@pytest.mark.parametrize("tokenizer_name", ["wordpiece", "bpe"])
@pytest.mark.parametrize("prefix", ["", "| head |\n"])
@pytest.mark.parametrize(("cells", "max_tokens"), [(1, 16), (1, 24), (2, 32), (2, 40), (3, 40), (3, 64), (6, 90)])
def test_no_more_work_at_small_budgets(tokenizer_name, prefix, cells, max_tokens, request):
    """With one to four lines per chunk there is little to save, but it must not cost more either."""
    counting = CountingTokenizer(inner=request.getfixturevalue(tokenizer_name))
    lines = [_row(i, cells=cells) for i in range(200)]
    expected = _greedy_reference(counting, lines, max_tokens, prefix)
    # Line by line, the line that starts a chunk is counted twice more: to see that it fits, and to add it.
    line_by_line = counting.chars + 2 * sum(len(prefix) + len(lines[0]) for _ in expected[1:])
    chunker = LineBasedTokenChunker(tokenizer=counting, max_tokens_override=max_tokens, prefix=prefix)

    counting.reset()
    chunks = chunker.chunk_text(lines)

    assert chunks == expected
    assert counting.chars <= line_by_line


def test_full_chunk_is_not_searched_for_room(wordpiece):
    """When the chunk is full, only the word that joins its last word can still fit, not any part of a long line."""
    counting = CountingTokenizer(inner=wordpiece)
    lines = [_row(i, cells=10) for i in range(100, 112)]
    assert wordpiece.count_tokens(lines[0]) > 32
    chunker = LineBasedTokenChunker(tokenizer=counting, max_tokens_override=32)

    counting.reset()
    chunks = chunker.chunk_text(lines)

    assert "".join(chunks) == "".join(lines)
    assert all(wordpiece.count_tokens(chunk) <= 32 for chunk in chunks)
    # Trying every end of the line one after the other takes more than 20 calls for each chunk.
    assert counting.calls <= 14 * len(chunks)
