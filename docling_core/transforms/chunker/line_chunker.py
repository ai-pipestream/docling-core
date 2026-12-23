# Copyright © Docling a Series of LF Projects, LLC
# For web site terms of use, trademark policy and other project policies please see https://lfprojects.org.

import warnings
from bisect import bisect_right
from collections.abc import Iterator
from functools import cached_property
from itertools import accumulate
from typing import Annotated, Any

from pydantic import ConfigDict, Field, computed_field

from docling_core.transforms.chunker import BaseChunk, BaseChunker, DocChunk, DocMeta
from docling_core.transforms.chunker.hierarchical_chunker import (
    ChunkingSerializerProvider,
)
from docling_core.transforms.chunker.tokenizer.base import BaseTokenizer
from docling_core.transforms.chunker.tokenizer.huggingface import get_default_tokenizer
from docling_core.transforms.serializer.base import (
    BaseSerializerProvider,
)
from docling_core.types import DoclingDocument

# How far the token count of a joined text may differ from the sum of its two parts. Joining or cutting a
# word changes the tokens of that word only, and a WordPiece word has at most 100 tokens: a longer one
# becomes a single unknown token.
_SPLICE_TOKENS = 128

# The same at a line end, where a tokenizer starts a new word. Only a run of blank lines can merge here.
_LINE_JOINT_TOKENS = 8


class LineBasedTokenChunker(BaseChunker):
    """Tokenization-aware chunker that preserves line boundaries.

    This chunker serializes the document content into text and attempts to keep lines
    intact within chunks. It only splits a line if it exceeds the maximum token limit on
    its own. This is particularly useful for structured content like tables, code, or logs
    where line boundaries are semantically important.

    The chunker supports adding a repeated prefix to each chunk, which can be useful for
    keeping context like headers or metadata, while also offering flexibility when unusually
    long lines appear. If a line is too large to fit alongside the prefix, the chunker
    can either split the line across multiple prefixed chunks to maintain a consistent
    format, or temporarily drop the prefix for that line to preserve the line's
    integrity.

    Note:
        If the prefix itself exceeds max_tokens, it will be split into multiple
        standalone chunks and only included at the beginning of the output.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    tokenizer: Annotated[
        BaseTokenizer,
        Field(
            default_factory=get_default_tokenizer,
            description="The tokenizer to use; either instantiated object or name or path of respective pretrained model",
        ),
    ]

    max_tokens_override: Annotated[
        int | None,
        Field(
            gt=0, description="Optional token limit override to constrain chunk size independently of the tokenizer."
        ),
    ] = None

    prefix: Annotated[
        str,
        Field(
            default="",
            description="Text that appears at the beginning of each chunk. Useful for adding context like table headers",
        ),
    ]

    omit_prefix_on_overflow: Annotated[
        bool,
        Field(default=False, description="When True, omit prefix for lines that would overflow with it. "),
    ]

    serializer_provider: Annotated[
        BaseSerializerProvider,
        Field(
            default_factory=ChunkingSerializerProvider,
            description="Provider for document serialization during chunking",
        ),
    ]

    @computed_field  # type: ignore[misc]
    @cached_property
    def prefix_chunks(self) -> list[str]:
        """Cached list of prefix chunks, computed during initialization.

        If the prefix is larger than max_tokens, it will be split into multiple chunks.
        """
        if not self.prefix:
            return []

        token_count = self.tokenizer.count_tokens(self.prefix)
        if token_count >= self.max_tokens:
            warnings.warn(
                f"Chunks prefix is too long ({token_count} tokens) for chunk size {self.max_tokens}. "
                f"It will be split into multiple chunks and only included in the first chunk(s). "
                f"Consider increasing max_tokens to accommodate the full prefix in each chunk."
            )
            # Split the prefix into chunks using a temporary chunker with no prefix
            temp_chunker = LineBasedTokenChunker(
                tokenizer=self.tokenizer,
                max_tokens_override=self.max_tokens_override,
                prefix="",
                omit_prefix_on_overflow=False,
                serializer_provider=self.serializer_provider,
            )
            return temp_chunker.chunk_text([self.prefix])

        return [self.prefix]

    @computed_field  # type: ignore[misc]
    @cached_property
    def prefix_len(self) -> int:
        """Cached token count of the prefix that fits in a single chunk.

        Returns 0 if prefix needs to be split into multiple chunks.
        """
        if not self.prefix:
            return 0

        token_count = self.tokenizer.count_tokens(self.prefix)
        if token_count >= self.max_tokens:
            return 0
        return token_count

    @property
    def max_tokens(self) -> int:
        """Maximum number of tokens allowed in a chunk.

        Returns max_tokens_override if set, otherwise the maximum tokens
        reported by the tokenizer.
        """
        return self.max_tokens_override or self.tokenizer.get_max_tokens()

    def model_post_init(self, __context) -> None:
        # Trigger computation of prefix_chunks to validate prefix length
        _ = self.prefix_chunks
        # Track whether we've warned about prefix omission
        self._prefix_omitted_warned = False

    def chunk(self, dl_doc: DoclingDocument, **kwargs: Any) -> Iterator[BaseChunk]:
        """Chunk the provided document using line-based token-aware chunking.

        Args:
            dl_doc (DoclingDocument): document to chunk

        Yields:
            Iterator[BaseChunk]: iterator over extracted chunks
        """
        my_doc_ser = self.serializer_provider.get_serializer(doc=dl_doc)
        ser_res = my_doc_ser.serialize()

        if not ser_res.text:
            return

        text_chunks = self.chunk_text(lines=ser_res.text.splitlines(True))

        for chunk_text in text_chunks:
            yield DocChunk(
                text=chunk_text,
                meta=DocMeta(
                    doc_items=ser_res.get_unique_doc_items(),
                    headings=None,
                    origin=dl_doc.origin,
                ),
            )

    def chunk_text(self, lines: list[str]) -> list[str]:
        chunks = []

        # Handle prefix chunks - add them first if prefix is too large
        if self.prefix_chunks and self.prefix_len == 0:
            # Prefix is too large, add prefix chunks first
            chunks.extend(self.prefix_chunks)
            # Continue with regular chunking without prefix
            current = ""
            current_len = 0
        else:
            # Check if first line would overflow with prefix when omit_prefix_on_overflow=True
            # If yes, add prefix as a standalone chunk first to ensure it's visible
            if self.omit_prefix_on_overflow and self.prefix_len > 0 and lines:
                # If first line would overflow with prefix, add prefix as standalone chunk
                if self.tokenizer.count_tokens(self.prefix + lines[0]) > self.max_tokens:
                    chunks.append(self.prefix)
                    current = ""
                    current_len = 0
                else:
                    # First line fits with prefix, use normal flow
                    current = self.prefix
                    current_len = self.prefix_len
            else:
                # Normal case: prefix fits in a single chunk or no prefix
                current = self.prefix
                current_len = self.prefix_len

        # Running end offset of each line, used to estimate how many lines fit.
        line_ends = list(accumulate(len(line) for line in lines))
        index = 0
        chars_per_token: float | None = None  # of the lines taken last

        while index < len(lines):
            # Take every whole line that fits into the current chunk in one go.
            taken, taken_tokens, next_tokens, next_is_exact = self._count_fitting_lines(
                lines, line_ends, index, current, current_len, chars_per_token
            )
            if taken:
                current += "".join(lines[index : index + taken])
                current_len = taken_tokens
                chars_per_token = len(current) / current_len if current_len else None
                index += taken
                if index == len(lines):
                    break

            line = lines[index]
            index += 1
            pos = 0
            # Fewest tokens that `line[pos:]` can have, or None while it has not been counted.
            rest_min = next_tokens
            # At a line end the two counts add up, so a clear excess needs no count of the whole chunk.
            fits_current: bool | None = None
            if next_tokens is not None and current_len + next_tokens > self.max_tokens + _LINE_JOINT_TOKENS:
                fits_current = False

            while True:
                available = self.max_tokens - current_len

                # If the remaining part fits entirely into current chunk → append and stop
                if rest_min is not None and rest_min > self.max_tokens + _SPLICE_TOKENS:
                    fits_current = False
                if fits_current is None:
                    combined_tokens = self.tokenizer.count_tokens(current + line[pos:])
                    if combined_tokens <= self.max_tokens:
                        current += line[pos:]
                        current_len = combined_tokens
                        break
                    if rest_min is None:
                        rest_min = combined_tokens - current_len - _SPLICE_TOKENS
                fits_current = None

                # Remaining does NOT fit into current chunk.
                # If it CAN fit into a fresh chunk → flush current and start new one.
                fresh_prefix = self.prefix if self.prefix_len > 0 else ""
                if rest_min is None or rest_min <= self.max_tokens + _SPLICE_TOKENS:
                    if next_is_exact and next_tokens is not None and pos == 0 and not fresh_prefix:
                        fresh_tokens = next_tokens
                    else:
                        fresh_tokens = self.tokenizer.count_tokens(fresh_prefix + line[pos:])
                    if fresh_tokens <= self.max_tokens:
                        if current:
                            chunks.append(current)
                        # Only add prefix to new chunks if it fits (prefix_len > 0)
                        current = fresh_prefix + line[pos:]
                        current_len = fresh_tokens
                        break
                    rest_min = fresh_tokens - (self.prefix_len + _SPLICE_TOKENS if fresh_prefix else 0)

                # Check if omitting prefix would allow the line to fit
                # (only if line itself is not larger than max_tokens)
                bare_tokens = (
                    self.tokenizer.count_tokens(line[pos:])
                    if self.omit_prefix_on_overflow and self.prefix_len > 0 and rest_min <= self.max_tokens
                    else None
                )
                if bare_tokens is not None and bare_tokens <= self.max_tokens:
                    # Warn once when prefix is actually omitted
                    if not self._prefix_omitted_warned:
                        warnings.warn(
                            f"Prefix omitted for at least one line due to omit_prefix_on_overflow=True. "
                            f"Line would overflow with prefix ({self.prefix_len} tokens) but fits without it "
                            f"within max_tokens ({self.max_tokens}). This may result in inconsistent chunk formatting.",
                            UserWarning,
                            stacklevel=4,
                        )
                        self._prefix_omitted_warned = True

                    # Omit prefix for this line to make it fit
                    # Only append current if it contains more than just the prefix
                    if current and current != self.prefix:
                        chunks.append(current)
                    current = line[pos:]
                    current_len = bare_tokens
                    break

                # Remaining is too large even for an empty chunk → split it.
                # Split off the first segment that fits into current.
                end = self._find_split_end(
                    line,
                    start=pos,
                    token_limit=available,
                    prefer_word_boundary=True,
                    prefix="",
                )
                take = line[pos:end]

                while take and self.tokenizer.count_tokens(current + take) > self.max_tokens:
                    take_limit = self.tokenizer.count_tokens(take) - 1
                    end = self._find_split_end(
                        line,
                        start=pos,
                        token_limit=take_limit,
                        prefer_word_boundary=True,
                        prefix="",
                    )
                    take = line[pos:end]

                fresh = self.prefix if self.prefix_len > 0 and not self.omit_prefix_on_overflow else ""
                if not take:
                    # Joined to the last word of a full chunk, the rest of that word can still fit.
                    end = self._find_split_end(
                        line,
                        start=pos,
                        token_limit=self.max_tokens,
                        prefer_word_boundary=True,
                        prefix=current,
                        scan_word_only=current != fresh,
                    )
                    take = line[pos:end]

                if not take:
                    # Retry in a fresh chunk, unless this one is fresh already.
                    if current != fresh:
                        chunks.append(current)
                        current = fresh
                        current_len = self.prefix_len if fresh else 0
                        continue
                    raise ValueError(f"Character {line[pos]!r} cannot fit within the token budget of {self.max_tokens}")

                # Add the taken part and advance cursor
                current += take
                pos = end
                # `take` had at most max_tokens, give or take the word that was cut.
                rest_min -= self.max_tokens + _SPLICE_TOKENS

                # flush the current chunk (full)
                chunks.append(current)

                # Determine whether to add prefix to the next chunk
                # If omit_prefix_on_overflow is True, don't add prefix for overflow chunks
                if self.prefix_len > 0 and not self.omit_prefix_on_overflow:
                    current = self.prefix
                    current_len = self.prefix_len
                else:
                    # Warn once when prefix is omitted for overflow chunks
                    if self.omit_prefix_on_overflow and self.prefix_len > 0 and not self._prefix_omitted_warned:
                        warnings.warn(
                            f"Prefix omitted for at least one line due to omit_prefix_on_overflow=True. "
                            f"Line would overflow with prefix ({self.prefix_len} tokens) but fits without it "
                            f"within max_tokens ({self.max_tokens}). This may result in inconsistent chunk formatting.",
                            UserWarning,
                            stacklevel=4,
                        )
                        self._prefix_omitted_warned = True
                    current = ""
                    current_len = 0

            # end while for this line

        # push final chunk if non-empty
        # Check against both empty string and prefix (for when prefix fits)
        if current and (self.prefix_len == 0 or current != self.prefix):
            chunks.append(current)

        return chunks

    def _count_fitting_lines(
        self,
        lines: list[str],
        line_ends: list[int],
        index: int,
        current: str,
        current_len: int,
        chars_per_token: float | None,
    ) -> tuple[int, int, int | None, bool]:
        """Find how many whole lines from `lines[index:]` fit into `current`.

        Returns `(n, tokens, next_tokens, next_is_exact)`. `tokens` is the token count of `current` plus those `n` lines.
        `next_tokens` is the token count of the line after them on its own when that line looks too large
        for the chunk, and None when it was not looked at. The caller then counts the next line itself, together
        with the whole chunk: so it does when `current` ends in the middle of a line. `next_is_exact` tells that
        the line was counted alone, and that `next_tokens` is not a difference of two counts.

        A tokenizer starts a new word after a line end, so the counts of separate blocks of lines add up.
        The search therefore counts each block of new lines on its own, not the growing chunk, and guesses
        the block size from the tokens per character seen so far: at first `chars_per_token`, which is that of
        the chunk before, and then that of the lines taken. The chosen lines are counted once more
        together with `current`, so the result always fits.
        """
        budget = self.max_tokens
        if current and not current.endswith(("\n", "\r")):
            return 0, current_len, None, False

        # Lines without a line end can join the next line's first word, so the search stops behind one.
        start = line_ends[index] - len(lines[index])
        taken, tokens = 0, current_len
        limit = len(lines) - index
        too_many, too_many_tokens = limit + 1, 0  # smallest line count known not to fit, and its new tokens
        too_many_exact = False
        bisect_next = False

        while taken < limit and taken + 1 < too_many:
            taken_end = line_ends[index + taken - 1] if taken else start
            if too_many <= limit:
                guess = (taken + too_many) // 2
                if not bisect_next:
                    block_chars = line_ends[index + too_many - 1] - taken_end
                    fit_chars = block_chars * (budget - tokens) / max(too_many_tokens, 1)
                    guess = bisect_right(line_ends, taken_end + fit_chars, index, len(lines)) - index
                bisect_next = not bisect_next
            else:
                guess = 4 * taken + 1
                if tokens > 0 and (taken or chars_per_token is None):
                    chars_per_token = (len(current) + taken_end - start) / tokens
                if chars_per_token is not None:
                    fit_chars = chars_per_token * (budget - tokens)
                    fit_lines = bisect_right(line_ends, taken_end + fit_chars, index, len(lines)) - index
                    next_chars = line_ends[index + taken] - taken_end
                    close = fit_lines == taken and next_chars <= fit_chars + chars_per_token * _LINE_JOINT_TOKENS
                    if tokens and (close or (fit_lines == 1 and not taken)):
                        # The last line that fits, or one close to the limit: the caller has to count the whole
                        # chunk with it anyway.
                        break
                    guess = min(guess, fit_lines)
            guess = max(taken + 1, min(guess, too_many - 1))
            joint = next(
                (n for n in range(taken + 1, guess + 1) if not lines[index + n - 1].endswith(("\n", "\r"))), None
            )
            if joint is not None:
                guess = limit = joint
                too_many, too_many_tokens = limit + 1, 0

            block_tokens = self.tokenizer.count_tokens("".join(lines[index + taken : index + guess]))
            if tokens + block_tokens <= budget:
                taken, tokens = guess, tokens + block_tokens
                too_many_tokens -= block_tokens
                too_many_exact = False
            else:
                too_many, too_many_tokens = guess, block_tokens
                too_many_exact = guess == taken + 1

        next_tokens = too_many_tokens if too_many <= limit else None
        if not taken:
            return 0, current_len, next_tokens, too_many_exact

        if current or taken > 1:
            tokens = self.tokenizer.count_tokens(current + "".join(lines[index : index + taken]))
            if tokens > budget:
                # This tokenizer's counts do not add up at a line end.
                return 0, current_len, None, False
        return taken, tokens, next_tokens, too_many_exact

    def split_by_token_limit(
        self,
        text: str,
        token_limit: int,
        prefer_word_boundary: bool = True,
    ) -> tuple[str, str]:
        """Split `text` into (head, tail) where `head` has at most `token_limit` tokens,
        and `tail` is the remainder. Uses binary search on character indices to minimize
        calls to `count_tokens`.

        Args:
            text: Input string to split.
            token_limit: Maximum number of tokens allowed in the head.
            prefer_word_boundary: If True, try to end the head on a whitespace boundary (without violating
                the token limit). If no boundary exists in range, fall back to the
                exact max index found by search.

        Returns:
           (head, tail) where `head` contains at most `token_limit` tokens, `tail` is the remaining suffix. If `token_limit <= 0`, returns ("", text).
        """
        if token_limit > 0 and self.tokenizer.count_tokens(text) <= token_limit:
            return text, ""
        return self._split_by_token_limit(
            text,
            token_limit=token_limit,
            prefer_word_boundary=prefer_word_boundary,
            prefix="",
        )

    def _find_split_end(
        self,
        text: str,
        start: int,
        token_limit: int,
        prefer_word_boundary: bool,
        prefix: str,
        scan_word_only: bool = False,
    ) -> int:
        """Return end index in `[start, len(text)]` whose slice fits `token_limit` in O(C log C).

        If the search finds no end, every end is tried, or only those in the first word.
        """
        if token_limit <= 0 or start >= len(text):
            return start

        lo = start
        step = max(64, token_limit * 4)
        while start + step < len(text):
            end = start + step
            tok_count = self.tokenizer.count_tokens(prefix + text[start:end])
            if tok_count <= token_limit:
                lo = end
                step *= 2
            elif tok_count <= token_limit + 2:
                step *= 2
            else:
                hi = end
                break
        else:
            if self.tokenizer.count_tokens(prefix + text[start:]) <= token_limit:
                return len(text)
            hi = len(text)

        search_hi = hi
        if scan_word_only:
            search_hi = next((index for index in range(start + 1, hi) if text[index].isspace()), hi)
        best_idx: int | None = lo if lo > start else None
        while lo <= hi:
            mid = (lo + hi) // 2
            tok_count = self.tokenizer.count_tokens(prefix + text[start:mid])
            if tok_count <= token_limit:
                best_idx = mid
                lo = mid + 1
            else:
                hi = mid - 1

        if best_idx is None or best_idx <= start:
            best_idx = next(
                (
                    index
                    for index in range(min(search_hi, len(text) - 1), start, -1)
                    if self.tokenizer.count_tokens(prefix + text[start:index]) <= token_limit
                ),
                None,
            )
            if best_idx is None:
                return start

        if prefer_word_boundary:
            last_space_index = text.rfind(" ", start, best_idx)
            if (
                last_space_index > start
                and self.tokenizer.count_tokens(prefix + text[start:last_space_index]) <= token_limit
            ):
                best_idx = last_space_index

        return best_idx

    def _split_by_token_limit(
        self,
        text: str,
        token_limit: int,
        prefer_word_boundary: bool,
        prefix: str,
    ) -> tuple[str, str]:
        end = self._find_split_end(
            text,
            start=0,
            token_limit=token_limit,
            prefer_word_boundary=prefer_word_boundary,
            prefix=prefix,
        )
        return text[:end], text[end:]
