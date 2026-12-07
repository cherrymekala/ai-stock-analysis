"""Research documents (factsheets, SIDs, annual reports, concalls) -> page sections.

The manifest (eval/corpus_in.json, or your own) lists public URLs, the date
each document describes (as_of) and which pages belong to which entity.
PDFs and extracted text live under data/docs/ (gitignored): documents are
fetched, never committed.

Each PDF page becomes one FilingSection whose `ticker` field carries the
entity id and whose `filing_date` is the document's as_of, so page numbers
are citable and the RAG can filter by entity and date.
"""
from __future__ import annotations

import json
from pathlib import Path

from finkit.filings import FilingSection

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "data" / "docs"
MANIFEST = ROOT / "eval" / "corpus_in.json"


def page_ranges(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        a, _, b = part.strip().partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


def page_entity_map(doc: dict, manifest: dict) -> dict[int, str]:
    layout = manifest.get("layouts", {}).get(doc.get("layout", ""), {})
    m = {}
    for entity, spec in layout.items():
        for p in page_ranges(spec):
            if p in m:
                raise ValueError(f"page {p} mapped twice in layout {doc.get('layout')}")
            m[p] = entity
    return m


def pdf_pages(path: Path) -> list[str]:
    from pypdf import PdfReader
    return [(p.extract_text() or "") for p in PdfReader(str(path)).pages]


def clean(text: str) -> str:
    # pypdf emits one line per text run; join runs into sentences but keep
    # blank-line paragraph breaks for the chunker.
    lines = [ln.strip() for ln in text.replace("’", "'").splitlines()]
    return "\n\n".join(p for p in (" ".join(block.split()) for block in
                                   "\n".join(lines).split("\n\n")) if p)


def doc_sections(doc: dict, pages: list[str], manifest: dict) -> list[FilingSection]:
    emap = page_entity_map(doc, manifest)
    out = []
    for n, text in enumerate(pages, 1):
        text = clean(text)
        if len(text) < 80:
            continue
        entity = emap.get(n, doc["default_entity"])
        out.append(FilingSection(
            doc_id=f"{doc['id']}-p{n}", ticker=entity, filing_type=doc["doc_type"],
            filing_date=doc["as_of"], item=f"p{n}", title=f"{doc['doc_type']} page {n}",
            text=text, url=f"{doc['url']}#page={n}"))
    return out


def fetch(manifest_path: Path = MANIFEST, docs_dir: Path = DOCS) -> list[str]:  # pragma: no cover - network
    from ingest.http import get
    manifest = json.loads(Path(manifest_path).read_text())
    got = []
    for d in manifest["documents"]:
        p = docs_dir / d["path"]
        if p.exists():
            continue
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(get(d["url"]).content)
        got.append(d["id"])
    return got


def load_corpus(manifest_path: Path = MANIFEST, docs_dir: Path = DOCS) -> list[FilingSection]:
    """Sections for every manifest document present on disk. Extraction is
    cached next to the PDF as JSON so the eval loop does not re-parse PDFs."""
    manifest = json.loads(Path(manifest_path).read_text())
    out: list[FilingSection] = []
    missing = []
    for d in manifest["documents"]:
        pdf = docs_dir / d["path"]
        if not pdf.exists():
            missing.append(d["id"])
            continue
        cache = pdf.with_suffix(".pages.json")
        if cache.exists() and cache.stat().st_mtime >= pdf.stat().st_mtime:
            pages = json.loads(cache.read_text())
        else:
            pages = pdf_pages(pdf)
            cache.write_text(json.dumps(pages))
        out += doc_sections(d, pages, manifest)
    if missing and not out:
        raise FileNotFoundError(f"no documents on disk ({', '.join(missing)}); run `python cli.py fetch-docs`")
    return out
