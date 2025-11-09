import re
from typing import Dict, Any, List, Tuple

SECTION_RE = re.compile(r'(s\.?\s*\d+(?:\(\d+\))*)', re.IGNORECASE)

def detect_section(text: str) -> str:
    m = SECTION_RE.search(text or '')
    return m.group(1).replace(' ', '') if m else ''

def format_citation(meta: Dict[str, Any]) -> str:
    doc = meta.get("doc", "UNK")
    page = meta.get("page")
    sec = meta.get("section") or ''
    if sec:
        return f"({doc}, {sec}, p. {page})"
    return f"({doc}, p. {page})"

def merge_pages(metas: List[Dict[str, Any]]) -> List[int]:
    pages = sorted({m.get("page") for m in metas if m.get("page") is not None})
    return pages
