"""Turn `fact_values.txt` into token-id sequences for the per-token loss.

Each line is one value (a name, a year, a term). A value is encoded twice —
plain and with a leading space — because the tokenizer treats `Paris` and
` Paris` as different tokens. Multi-token values like `1789` become a short
token sequence, so the loss boost lands exactly on those tokens in the text.

Run standalone to see what will be boosted:

  python sampler_v2/fact_values.py
"""

from __future__ import annotations

import sys
from pathlib import Path

DEFAULT_PATH = Path(__file__).with_name("fact_values.txt")
TOKENIZER_NAME = "NousResearch/Llama-2-7b-hf"
DEFAULT_MIN_CHARS = 4
DEFAULT_MIN_DIGITS = 4


def is_fact_value(
    value: str,
    min_chars: int = DEFAULT_MIN_CHARS,
    min_digits: int = DEFAULT_MIN_DIGITS,
) -> bool:
    """Keep real values, drop tokenizer fragments and short digit pairs.

    `00`, `01`, `90`, `di`, `int`, `am` are in the file but they fire inside
    ordinary text (any number, any word). Years stay because `1789` is a fact;
    `90` is not. Lowering the thresholds on purpose brings those back.
    """
    if value.isdigit():
        return len(value) >= min_digits
    return len(value) >= min_chars


def load_ngrams(
    path: str | Path = DEFAULT_PATH,
    tokenizer=None,
    max_tokens: int = 8,
    min_chars: int = DEFAULT_MIN_CHARS,
    min_digits: int = DEFAULT_MIN_DIGITS,
) -> list[tuple[int, ...]]:
    """Unique token-id sequences for every value in the file.

    The leading whitespace token is dropped, so the boost lands only on real
    content tokens (`1789`, not the space before it).
    """
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME, use_fast=False)

    grams: set[tuple[int, ...]] = set()
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        value = line.strip()
        if not value or not is_fact_value(value, min_chars, min_digits):
            continue
        for text in (value, " " + value):
            ids = [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]
            while ids and not tokenizer.decode([ids[0]]).strip():
                ids = ids[1:]
            if 0 < len(ids) <= max_tokens:
                grams.add(tuple(ids))
    return sorted(grams)


def describe(ngrams: list[tuple[int, ...]]) -> str:
    """`values=.. single=.. multi=.. longest=..` for the startup log line."""
    single = sum(1 for gram in ngrams if len(gram) == 1)
    longest = max((len(gram) for gram in ngrams), default=0)
    return (
        f"ngrams={len(ngrams)} single={single} multi={len(ngrams) - single} "
        f"longest={longest}"
    )


if __name__ == "__main__":
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME, use_fast=False)
    ngrams = load_ngrams(tokenizer=tokenizer)
    print(f"[fact] {describe(ngrams)}")
    print("example single:", tokenizer.decode(ngrams[0]))
    print("example longest:", tokenizer.decode(max(ngrams, key=len)))
    sys.exit(0)
