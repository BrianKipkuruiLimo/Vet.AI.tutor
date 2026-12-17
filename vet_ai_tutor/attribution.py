"""Source attribution: document name + author, falling back to the origin.

Every answer cites the documents it used by name and author. When a document
has no real author (empty, or a placeholder such as "Unknown lecturer"), the
citation names where the document came from instead: a recorded
`source_origin` (URL or named provider), else an https `source_url`. Local
`file://` paths are not origins: they only say where the file sits on disk.
"""
from typing import Optional
from urllib.parse import urlparse

# Author values that say "we don't know" rather than naming anyone.
PLACEHOLDER_AUTHORS = {
    "", "unknown", "unknown lecturer", "unknown author", "anonymous", "n/a", "na",
    "none", "-", "author", "lecturer", "user", "admin", "owner",
}


def real_author(meta: dict) -> str:
    """The document's author, or "" when it is missing or a placeholder."""
    author = str(meta.get("author") or "").strip()
    return "" if author.lower() in PLACEHOLDER_AUTHORS else author


def https_url(url: str) -> str:
    """The URL when it is a well-formed https link, else ""."""
    parsed = urlparse(str(url or "").strip())
    return parsed.geturl() if parsed.scheme == "https" and parsed.hostname else ""


def origin(meta: dict) -> str:
    """Where the document was obtained: a recorded origin, else an https source URL."""
    recorded = str(meta.get("source_origin") or "").strip()
    if recorded:
        return recorded
    return https_url(meta.get("source_url", ""))


def origin_url(meta: dict) -> str:
    """A link for the origin, when the origin is an https URL."""
    return https_url(meta.get("source_origin", "")) or https_url(meta.get("source_url", ""))


def title(meta: dict) -> str:
    return str(meta.get("source_title") or meta.get("source") or meta.get("source_file") or "Untitled source").strip()


def attribution(meta: Optional[dict]) -> dict:
    """Name, author (or origin fallback) and a one-line citation label."""
    meta = meta or {}
    name = title(meta)
    author = real_author(meta)
    source = origin(meta)
    if author:
        credit, kind = author, "author"
    elif source:
        credit, kind = f"from {_short_origin(source)}", "origin"
    else:
        credit, kind = "author and origin not recorded", "missing"
    return {"title": name, "author": author, "origin": source, "origin_url": origin_url(meta),
            "credit": credit, "credit_kind": kind, "label": f"{name} — {credit}"}


def _short_origin(value: str) -> str:
    """A URL is shown by its site name; a named provider is shown as written."""
    parsed = urlparse(value)
    if parsed.scheme in {"http", "https"} and parsed.hostname:
        return parsed.hostname.removeprefix("www.")
    return value
