"""Tests for lines longer than the token budget, prefixes and unusual tokenizers."""

import warnings
from typing import Any

import pytest
import tiktoken
from transformers import AutoTokenizer

from docling_core.transforms.chunker.line_chunker import LineBasedTokenChunker
from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer
from docling_core.transforms.chunker.tokenizer.huggingface import HuggingFaceTokenizer
from docling_core.transforms.chunker.tokenizer.openai import OpenAITokenizer

EMBED_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
MAX_TOKENS = 25


@pytest.fixture(scope="module")
def default_tokenizer():
    return HuggingFaceTokenizer(
        tokenizer=AutoTokenizer.from_pretrained(EMBED_MODEL_ID),
        max_tokens=MAX_TOKENS,
    )


def test_chunk_text_keeps_a_long_single_line():
    """Verify lossless reconstruction of a 500k-char single line.

    `test_line_chunker_speed.py` pins the linear work, without reading the clock.
    """
    tokenizer = OpenAITokenizer(
        tokenizer=tiktoken.get_encoding("cl100k_base"),
        max_tokens=8192,
    )
    max_tokens = 512
    prefix = "HDR: "
    chunker = LineBasedTokenChunker(
        tokenizer=tokenizer,
        max_tokens_override=max_tokens,
        prefix=prefix,
    )

    line = ("word " * 100_000)[:500_000]

    chunks = chunker.chunk_text([line])

    assert len(chunks) > 1
    assert all(tokenizer.count_tokens(c) <= max_tokens for c in chunks)
    assert "".join(c.removeprefix(prefix) for c in chunks) == line


def test_split_by_token_limit_prefer_word_boundary_toggle():
    """Compare prefer_word_boundary=True vs False on exact boundary."""
    tokenizer = OpenAITokenizer(
        tokenizer=tiktoken.get_encoding("cl100k_base"),
        max_tokens=8192,
    )
    chunker = LineBasedTokenChunker(tokenizer=tokenizer)
    text = "alpha beta gamma delta epsilon zeta"

    head_wb, tail_wb = chunker.split_by_token_limit(text, token_limit=4, prefer_word_boundary=True)
    head_exact, tail_exact = chunker.split_by_token_limit(text, token_limit=4, prefer_word_boundary=False)

    assert head_wb + tail_wb == text
    assert head_exact + tail_exact == text
    assert tokenizer.count_tokens(head_wb) <= 4
    assert tokenizer.count_tokens(head_exact) <= 4
    assert head_wb == "alpha beta gamma"
    assert len(head_exact) > len(head_wb)


def test_omit_prefix_on_overflow_emits_warning_exactly_once(default_tokenizer):
    """Verify omit_prefix_on_overflow=True emits the warning only once across multiple overflowing lines."""
    prefix = "PREFIX: "
    chunker = LineBasedTokenChunker(
        tokenizer=default_tokenizer,
        prefix=prefix,
        omit_prefix_on_overflow=True,
    )
    long_line = "word " * (MAX_TOKENS * 2)

    with warnings.catch_warnings(record=True) as recorded:
        warnings.simplefilter("always")
        chunks = chunker.chunk_text([long_line, long_line])

    prefix_warnings = [w for w in recorded if "Prefix omitted for at least one line" in str(w.message)]
    assert len(prefix_warnings) == 1
    assert all(default_tokenizer.count_tokens(c) <= MAX_TOKENS for c in chunks)


def test_oversized_prefix_sets_prefix_len_zero(default_tokenizer):
    """Verify oversized prefix sets prefix_len == 0 and does not repeat on body chunks."""
    long_prefix = "oversized prefix token " * 20
    with pytest.warns(UserWarning, match="Chunks prefix is too long"):
        chunker = LineBasedTokenChunker(tokenizer=default_tokenizer, prefix=long_prefix)

    assert chunker.prefix_len == 0
    assert len(chunker.prefix_chunks) > 1

    body = ["hello world\n", "second line"]
    chunks = chunker.chunk_text(body)
    assert chunks[: len(chunker.prefix_chunks)] == chunker.prefix_chunks
    assert "".join(chunks[len(chunker.prefix_chunks) :]) == "".join(body)
    assert all(default_tokenizer.count_tokens(c) <= MAX_TOKENS for c in chunks)


def test_compressible_spaces_and_cjk_multibyte():
    """Verify highly compressible repeated spaces and multi-byte/CJK text."""
    tokenizer = OpenAITokenizer(
        tokenizer=tiktoken.get_encoding("cl100k_base"),
        max_tokens=8192,
    )

    # 10,000 spaces + "end" is ~100 tokens, so it fits in 512 tokens despite len > 512 * 8
    chunker_512 = LineBasedTokenChunker(tokenizer=tokenizer, max_tokens_override=512)
    spaces_text = " " * 10000 + "end"
    assert tokenizer.count_tokens(spaces_text) <= 512
    assert chunker_512.chunk_text([spaces_text]) == [spaces_text]

    # When budget is smaller than total tokens, repeated spaces must still split cleanly
    chunker_5 = LineBasedTokenChunker(tokenizer=tokenizer, max_tokens_override=5)
    space_chunks = chunker_5.chunk_text([spaces_text])
    assert len(space_chunks) > 1
    assert "".join(space_chunks) == spaces_text
    assert all(tokenizer.count_tokens(c) <= 5 for c in space_chunks)

    # Multi-byte CJK + emoji
    cjk_text = ("日本語のテスト文字列🙂" * 40) + "\n"
    chunker_16 = LineBasedTokenChunker(tokenizer=tokenizer, max_tokens_override=16, prefix="C: ")
    cjk_chunks = chunker_16.chunk_text([cjk_text])
    assert len(cjk_chunks) > 1
    assert all(c.startswith("C: ") for c in cjk_chunks)
    assert all(tokenizer.count_tokens(c) <= 16 for c in cjk_chunks)
    assert "".join(c.removeprefix("C: ") for c in cjk_chunks) == cjk_text


def test_non_monotonic_mock_tokenizer_shrink_and_fallback():
    """Verify non-monotonic tokenizer triggers both the shrink loop and fallback scan."""

    class _NonMonotonicTokenizer(BaseTokenizer):
        def count_tokens(self, text: str) -> int:
            if not text:
                return 0
            # Trigger fallback scan in split_by_token_limit:
            # For "abcde" with limit=2, mid=2 ("ab") -> 3, mid=0 ("") -> 0, mid=1 ("a") -> 3,
            # leaving best_idx=0 while "abcd" (len 4) fits in 2 tokens.
            if text == "abcd":
                return 2
            if text in ("a", "ab", "abc", "abcde"):
                return 3
            # Trigger shrink loop in chunk_text:
            # "P" (1) + "xy" (3) -> "Pxy" (5 > 4), forcing shrink to "x" (1) -> "Px" (2 <= 4).
            if text == "Pxy":
                return 5
            if text == "xy":
                return 3
            return len(text)

        def get_max_tokens(self) -> int:
            return 4

        def get_tokenizer(self) -> Any:
            return self

    tok = _NonMonotonicTokenizer()
    chunker = LineBasedTokenChunker(tokenizer=tok, max_tokens_override=4, prefix="P")

    # 1. Fallback scan in split_by_token_limit
    head, tail = chunker.split_by_token_limit("abcde", token_limit=2, prefer_word_boundary=False)
    assert head == "abcd"
    assert tail == "e"

    # 2. Shrink loop in chunk_text
    chunks = chunker.chunk_text(["xy"])
    assert chunks == ["Px", "Py"]


def test_single_unsplittable_character_exact_error_message():
    """Verify exact ValueError message when a single character exceeds max_tokens."""
    tokenizer = OpenAITokenizer(
        tokenizer=tiktoken.get_encoding("cl100k_base"),
        max_tokens=8192,
    )
    chunker = LineBasedTokenChunker(tokenizer=tokenizer, max_tokens_override=1)

    with pytest.raises(ValueError) as info:
        chunker.chunk_text(["🙂"])
    assert str(info.value) == "Character '🙂' cannot fit within the token budget of 1"


@pytest.mark.parametrize(
    ("max_tokens", "line"),
    [
        # A word of more than 100 characters is one unknown token to WordPiece. Cut short, the same word is dozens
        # of tokens, so the head of these lines has many more tokens than the whole line.
        pytest.param(20, "id " + "q" * 950 + " " + "0123456789abcdef" * 125 + "\n", id="two-long-words"),
        pytest.param(512, "a " * 500 + " " * 950 + "zqxv" * 24 + "zqxyz" + " " * 7000, id="word-grows-past-100"),
    ],
)
def test_fitting_line_with_a_denser_head_stays_whole(default_tokenizer, max_tokens, line):
    """A line that fits the budget is not split, also when its first part alone would not fit."""
    assert default_tokenizer.count_tokens(line) <= max_tokens
    chunker = LineBasedTokenChunker(tokenizer=default_tokenizer, max_tokens_override=max_tokens)

    assert chunker.chunk_text([line]) == [line]
    assert chunker.split_by_token_limit(line, max_tokens) == (line, "")


def test_character_that_does_not_fit_beside_the_prefix_is_an_error():
    """A character that fits alone but not after the prefix raises, and does not repeat the prefix forever."""

    class _CappedTokenizer(OpenAITokenizer):
        calls: int = 0

        def count_tokens(self, text: str) -> int:
            self.calls += 1
            assert self.calls < 1000, "the chunker does not finish"
            return super().count_tokens(text)

    tokenizer = _CappedTokenizer(tokenizer=tiktoken.get_encoding("cl100k_base"), max_tokens=8192)
    chunker = LineBasedTokenChunker(tokenizer=tokenizer, max_tokens_override=2, prefix="P")
    assert tokenizer.count_tokens("🙂") == 2

    with pytest.raises(ValueError, match="cannot fit within the token budget of 2"):
        chunker.chunk_text(["🙂"])
