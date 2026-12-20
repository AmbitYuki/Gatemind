"""Text side of the prompt: event lines and the fixed instruction prefix."""
from __future__ import annotations

import re
import zlib
from typing import List, Protocol, Sequence, Tuple

import numpy as np

PREFIX_TEXT = ("You command a team of quadrotors in a gate contest. Read the scene tokens and the event lines, "
               "then emit one objective and one maneuver mode for every vehicle of your team.")

_WORD = re.compile(r"[A-Za-z]+|\d+|[^\sA-Za-z\d]")


class TextTokenizer(Protocol):
    vocab_size: int
    pad_id: int

    def encode(self, text: str, max_len: int) -> List[int]: ...


class HashTokenizer:
    """Deterministic word-level tokenizer with hashed ids; sufficient for the scaled-down backbone and for tests."""

    pad_id = 0
    unk_id = 1

    def __init__(self, vocab_size: int = 4096):
        self.vocab_size = vocab_size

    def encode(self, text: str, max_len: int) -> List[int]:
        ids = [2 + zlib.crc32(w.lower().encode()) % (self.vocab_size - 2) for w in _WORD.findall(text)]
        return ids[:max_len]


class HFTokenizerAdapter:
    def __init__(self, name: str):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name)
        self.vocab_size = len(self.tok)
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else 0

    def encode(self, text: str, max_len: int) -> List[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"][:max_len]


def pad_ids(ids: Sequence[int], length: int, pad_id: int) -> Tuple[np.ndarray, np.ndarray]:
    out = np.full(length, pad_id, dtype=np.int64)
    mask = np.zeros(length, dtype=bool)
    n = min(len(ids), length)
    out[:n] = ids[:n]
    mask[:n] = True
    return out, mask


def encode_event_lines(lines: Sequence[Tuple[int, str]], tokenizer: TextTokenizer, n_lines: int, n_tokens: int) -> Tuple[np.ndarray, np.ndarray]:
    ids = np.full((n_lines, n_tokens), tokenizer.pad_id, dtype=np.int64)
    mask = np.zeros((n_lines, n_tokens), dtype=bool)
    for r, (_, text) in enumerate(lines[:n_lines]):
        ids[r], mask[r] = pad_ids(tokenizer.encode(text, n_tokens), n_tokens, tokenizer.pad_id)
    return ids, mask


def encode_prefix(tokenizer: TextTokenizer, length: int) -> Tuple[np.ndarray, np.ndarray]:
    return pad_ids(tokenizer.encode(PREFIX_TEXT, length), length, tokenizer.pad_id)


def build_text_tokenizer(kind: str, name: str | None, vocab_size: int) -> TextTokenizer:
    if kind == "hf":
        return HFTokenizerAdapter(name or "Qwen/Qwen2.5-1.5B")
    return HashTokenizer(vocab_size)
