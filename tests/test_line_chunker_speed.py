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
