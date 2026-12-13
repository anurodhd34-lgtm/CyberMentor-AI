"""Small input/output safety helpers used by the user interface."""
from __future__ import annotations

import html
import re
import unicodedata

MAX_QUERY = 60


def escape_html(text) -> str:
    """Escape text before it is embedded in HTML so ontology or user text cannot inject markup or scripts."""
    return html.escape(str(text if text is not None else ""), quote=True)


def sanitise_query(text: str | None, max_len: int = MAX_QUERY) -> str:
    """Normalise free-text search input: Unicode NFKC, strip control characters, collapse spaces, limit length."""
    if not text:
        return ""
    text = unicodedata.normalize("NFKC", str(text))
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C")
    text = re.sub(r"\s+", " ", text).strip()
    return text[:max_len]
