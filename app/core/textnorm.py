"""Optional Persian text normalization.

The raw model output is always kept untouched. These helpers only produce a
separate normalized view when the user enables the option.
"""

from __future__ import annotations

import re

_ARABIC_TO_PERSIAN = str.maketrans({
    "\u064a": "\u06cc",  # ي -> ی
    "\u0643": "\u06a9",  # ك -> ک
    "\u0629": "\u0647",  # ة -> ه
    "\u0649": "\u06cc",  # ى -> ی
    "\u06f0": "\u06f0",
})

_ASCII_TO_PERSIAN = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
_ARABIC_INDIC = str.maketrans("٠١٢٣٤٥٦٧٨٩", "۰۱۲۳۴۵۶۷۸۹")
_PERSIAN_TO_ASCII = str.maketrans("۰۱۲۳۴۵۶۷۸۹٠١٢٣٤٥٦٧٨٩", "01234567890123456789")


def normalize_persian_chars(text: str) -> str:
    """Fold Arabic letter variants to Persian and tidy spaces.

    Does not rewrite words, remove ZWNJ, or change digits.
    """
    if not text:
        return ""
    out = text.translate(_ARABIC_TO_PERSIAN)
    # Collapse spaces/tabs only, keep newlines.
    out = re.sub(r"[ \t\u00a0]+", " ", out)
    out = "\n".join(line.strip() for line in out.split("\n"))
    return out.strip()


def to_persian_digits(text: str) -> str:
    return text.translate(_ARABIC_INDIC).translate(_ASCII_TO_PERSIAN)


def to_ascii_digits(text: str) -> str:
    return text.translate(_PERSIAN_TO_ASCII)


def normalize_text(text: str, letters: bool = True, digits: bool = False) -> str:
    out = normalize_persian_chars(text) if letters else text
    if digits:
        out = to_persian_digits(out)
    return out
