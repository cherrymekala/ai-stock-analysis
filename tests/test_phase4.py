"""Phase 4: entity resolution, page-aware documents, point-in-time retrieval.
Synthetic pages; the real-corpus exit check is `python cli.py eval-in`."""
import json
from datetime import date
from pathlib import Path

import pytest

from finkit.embeddings import TfidfEmbedder
from finkit.entities import Entity, EntityResolver, parse_as_of
from finkit.evaluate import load_golden
from finkit.pipeline import IN_DEFAULT, FilingRAG, RagConfig
from ingest.documents import doc_sections, page_entity_map, page_ranges

MANIFEST = {
    "entities": {
        "AMC:X": {"type": "amc", "aliases": ["X Mutual Fund"]},
        "MF:XF": {"type": "mf", "amfi": [111111], "aliases": ["X Flexi Cap Fund", "XFCF"]},
        "MF:XL": {"type": "mf", "aliases": ["X Liquid Fund"]},
    },
    "layouts": {"x": {"MF:XF": "2-3", "MF:XL": "4"}},
}
PAGES = {
    "2025-09-30": ["X Mutual Fund outlook for the month, cash levels and market views " * 2,
                   "X Flexi Cap Fund exit load 2% within 365 days; AUM 100 crores; manager A " * 2,
                   "X Flexi Cap Fund portfolio: HDFC Bank 8.08% of net assets " * 2,
                   "X Liquid Fund exit load day 1 0.0070%; AUM 50 crores; manager B " * 2],
    "2025-10-31": ["X Mutual Fund outlook for the month, cash levels and market views " * 2,
                   "X Flexi Cap Fund exit load 2% within 365 days; AUM 120 crores; manager A " * 2,
                   "X Flexi Cap Fund portfolio: HDFC Bank 8.02% of net assets " * 2,
                   "X Liquid Fund exit load day 1 0.0070%; AUM 60 crores; manager B " * 2],
}


def sections():
    out = []
    for as_of, pages in PAGES.items():
        doc = {"id": f"x-{as_of[:7]}", "url": "https://example.invalid/x.pdf", "doc_type": "factsheet",
               "as_of": as_of, "default_entity": "AMC:X", "layout": "x"}
        out += doc_sections(doc, pages, MANIFEST)
    return out


@pytest.fixture(scope="module")
def rag():
    secs = sections()
    cfg = RagConfig(name="t", chunker="section_aware", retrieval="hybrid", rerank=False, top_k=3,
                    ticker_filter=True, point_in_time=True, require_entity=True)
    return FilingRAG(secs, cfg, embedder=TfidfEmbedder(dim=128), reranker=None,
                     resolver=EntityResolver.from_manifest(MANIFEST))


def test_page_ranges_and_map():
    assert page_ranges("2-4,19-20") == [2, 3, 4, 19, 20]
    assert page_entity_map({"layout": "x"}, MANIFEST) == {2: "MF:XF", 3: "MF:XF", 4: "MF:XL"}
    with pytest.raises(ValueError, match="mapped twice"):
        page_entity_map({"layout": "y"}, {"layouts": {"y": {"A": "1-2", "B": "2"}}})


def test_doc_sections_carry_entity_date_and_page_link():
    s = {x.doc_id: x for x in sections()}
    p = s["x-2025-10-p2"]
    assert (p.ticker, p.filing_date, p.item) == ("MF:XF", "2025-10-31", "p2")
    assert p.url.endswith("#page=2") and s["x-2025-10-p1"].ticker == "AMC:X"


def test_resolver_prefers_codes_then_longest_alias():
    r = EntityResolver([Entity("MF:XF", "mf", ["X Flexi Cap Fund", "X Flexi"], ["111111"]),
                        Entity("AMC:X", "amc", ["X Mutual Fund", "X"])])
    assert r("exit load of X Flexi Cap Fund?") == "MF:XF"
    assert r("what does scheme 111111 charge") == "MF:XF"
    assert r("who runs X Mutual Fund") == "AMC:X"
    assert r("x-flexi cap fund's benchmark") == "MF:XF"            # punctuation-insensitive
    assert r("HDFC Flexi Cap Fund") is None


@pytest.mark.parametrize("q,expected", [
    ("AUM in September 2025?", date(2025, 9, 30)),
    ("as of Sep 2025", date(2025, 9, 30)),
    ("holdings on 15 October 2025", date(2025, 10, 15)),
    ("portfolio for 2025-02", date(2025, 2, 28)),
    ("what is the exit load", None),
    ("may I invest 500", None),
])
def test_parse_as_of(q, expected):
    assert parse_as_of(q) == expected


def test_latest_document_answers_undated_questions(rag):
    r = rag.query("What is the AUM of X Flexi Cap Fund?")
    assert r["retrieved_doc_ids"] and all(d.startswith("x-2025-10") for d in r["retrieved_doc_ids"])
    assert set(r["retrieved_tickers"]) == {"MF:XF"}


def test_dated_question_never_sees_later_documents(rag):
    r = rag.query("What was the AUM of X Flexi Cap Fund in September 2025?")
    assert r["retrieved_doc_ids"] and all(d.startswith("x-2025-09") for d in r["retrieved_doc_ids"])


def test_entity_scoping_keeps_sibling_funds_out(rag):
    r = rag.query("What is the exit load of X Liquid Fund?")
    assert r["retrieved_doc_ids"] == ["x-2025-10-p4"] or set(r["retrieved_tickers"]) == {"MF:XL"}


def test_unknown_entity_abstains(rag):
    r = rag.query("What is the exit load of HDFC Flexi Cap Fund?")
    assert r["abstain"] and r["retrieved_doc_ids"] == [] and r["abstain_reason"]


def test_golden_set_is_well_formed():
    root = Path(__file__).resolve().parents[1]
    cases = load_golden(root / "eval" / "golden_in.jsonl")
    manifest = json.loads((root / "eval" / "corpus_in.json").read_text())
    scored = [c for c in cases if not c.should_refuse]
    assert len(scored) >= 30 and len(cases) > len(scored)
    assert {c.ticker for c in scored} <= set(manifest["entities"])
    resolver = EntityResolver.from_manifest(manifest)
    assert all(resolver(c.question) == c.ticker for c in scored)    # every question names its entity
    assert all(resolver(c.question) is None for c in cases if c.should_refuse)
    assert IN_DEFAULT.point_in_time and IN_DEFAULT.require_entity
