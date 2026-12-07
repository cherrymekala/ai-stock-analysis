#!/usr/bin/env python3
"""finkit CLI — grounded SEC-filing QA, built to be measured.

    python cli.py ask "What charge did NVIDIA take on H20 inventory?"
    python cli.py eval                        # full ablation V0 -> V4
    python cli.py eval --config V4 --generation
    python cli.py compare                     # markdown tables for the README
    python cli.py calibrate                   # abstention threshold sweep
    python cli.py ingest                      # chunking statistics
    python cli.py agent "Is NVDA's margin story holding up?"

  India data spine (Phase 0):
    python cli.py ingest-daily                # AMFI NAV + NSE bhavcopy + health check
    python cli.py backfill-nav 122639 120716  # mfapi history for schemes (+ peers)
    python cli.py status                      # row counts and last feed runs
    python cli.py ingest-meta                 # fund facts (AUM, TER, managers, riskometer), weekly

  Portfolio (Phase 1, private data stays in data/):
    python cli.py import-cas cas.pdf          # password prompted (usually your PAN)
    python cli.py import-groww holdings.csv --as-of 2026-12-05
    python cli.py portfolio --benchmark 120716

  Screen and suggest (Phase 2; profile in policy/user_profile.yaml):
    python cli.py risk-quiz                   # sets risk_tolerance / risk_capacity
    python cli.py scorecard equity.flexi_cap  # category ranking
    python cli.py suggest [--llm] [--json]    # decision packet + critic-checked explanation
    python cli.py backtest equity.large_cap --start 2016-01-01
    python cli.py screen [TCS INFY ...]       # price screen (held stocks by default)

  Watch and alert (Phase 3; DISCORD_BOT_TOKEN + DISCORD_USER_ID in .env):
    python cli.py alerts --dry-run            # show what would be sent
    python cli.py alerts                      # send new alerts as a Discord DM

  Research Q&A on Indian documents (Phase 4):
    python cli.py fetch-docs                  # download eval/corpus_in.json PDFs to data/docs
    python cli.py eval-in                     # IN ablation on eval/golden_in.jsonl
    python cli.py ask-in "What is the exit load of Parag Parikh Flexi Cap Fund?"

Everything runs against the filings cached under eval/fixtures by
`fetch_fixtures.py`, so results are offline and reproducible.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from dotenv import load_dotenv

from finkit.chunking import chunk_sections
from finkit.embeddings import get_embedder
from finkit.evaluate import (calibrate_abstention, evaluate_generation,
                             evaluate_retrieval, hit_rate_at_k, load_golden)
from finkit.generate import answer_question, get_generator
from finkit.pipeline import (DIAGNOSTICS, LADDER, FilingRAG, RagConfig,
                             load_fixture_sections)
from finkit.rerank import get_reranker

load_dotenv()

ROOT = Path(__file__).resolve().parent
DEFAULT_GOLDEN = ROOT / "eval" / "golden.jsonl"
DEFAULT_FIXTURES = ROOT / "eval" / "fixtures"
K = 5


def _build(config: RagConfig, fixtures: Path, shared: dict) -> FilingRAG:
    sections = shared.setdefault("sections", load_fixture_sections(fixtures))
    emb = shared.get("embedder") or shared.setdefault("embedder", get_embedder())
    rr = None
    if config.rerank:
        rr = shared.get("reranker") or shared.setdefault("reranker", get_reranker())
    return FilingRAG(sections, config, embedder=emb, reranker=rr)


# ----------------------------------------------------------------------- ask
def cmd_ask(args) -> int:
    shared: dict = {}
    cfg = next((c for c in LADDER if c.name.startswith(args.config)), LADDER[-1])
    rag = _build(cfg, Path(args.fixtures), shared)
    gen = get_generator("openrouter" if args.llm else "none")
    print(f"\nconfig: {cfg.name}   embedder: {rag.embedder.name}   "
          f"generator: {getattr(gen, 'model', 'extractive')}")
    scope = rag.resolve_ticker(args.question) if cfg.ticker_filter else None
    print(f"ticker scope: {scope or '(none — searching all filings)'}\n")

    a = answer_question(rag, args.question, generator=gen)
    print(a.text, "\n")
    if a.sources:
        print("SOURCES")
        for s in a.sources:
            print(f"  [{s['n']}] {s['ticker']} {s['filing_date']} Item {s['item']} "
                  f"— {s['title'][:44]}  (score {s['score']})")
    c = a.checks
    print("\nCHECKS")
    print(f"  numeric grounding : {'PASS' if c.get('numeric',{}).get('ok') else 'FAIL ' + str(c.get('numeric',{}).get('unsupported_numbers'))}")
    print(f"  citations         : {'PASS' if c.get('citations',{}).get('ok') else 'FAIL'}"
          f"   sentence rate {c.get('citations',{}).get('sentence_citation_rate')}")
    tk = c.get("ticker", {})
    print(f"  company purity    : {'PASS' if tk.get('ok') else 'FAIL'}   context tickers {tk.get('tickers_in_context')}")
    print(f"  latency           : {c.get('latency_ms')} ms")
    return 0


# ---------------------------------------------------------------------- eval
def cmd_eval(args) -> int:
    shared: dict = {}
    cases = load_golden(args.golden)
    configs = LADDER if not args.config else [c for c in LADDER if c.name.startswith(args.config)]
    if not configs:
        print(f"no config matching {args.config!r}")
        return 2

    n_out = sum(1 for c in cases if c.should_refuse)
    print(f"\nfixtures: {args.fixtures}   cases: {len(cases)} "
          f"({len(cases)-n_out} answerable, {n_out} out-of-scope)\n")

    results = []
    for cfg in configs:
        rag = _build(cfg, Path(args.fixtures), shared)
        r = evaluate_retrieval(rag, cases, k=K)
        r["config"], r["n_chunks"] = cfg.name, len(rag.chunks)
        if args.generation:
            r["generation"] = evaluate_generation(
                rag, cases, generator=get_generator("openrouter" if args.llm else "none"))
        results.append(r)
        print(f"  {cfg.name:34s} chunks={r['n_chunks']:5d}  hit@1={r['hit@1']:.3f}  "
              f"hit@3={r['hit@3']:.3f}  hit@{K}={r[f'hit@{K}']:.3f}  mrr={r['mrr']:.3f}  "
              f"purity={r[f'ticker_purity@{K}']:.3f}  p50={r['p50_latency_ms']:.1f}ms")

    if args.config and results:
        r = results[0]
        print(f"\n  precision@{K}={r[f'precision@{K}']:.3f}  recall@{K}={r[f'recall@{K}']:.3f}  "
              f"ndcg@{K}={r[f'ndcg@{K}']:.3f}  abstain on out-of-scope={r['abstain_rate_out_of_scope']}")
        print(f"\n  recall by tag: {json.dumps(r['recall_by_tag'])}")
        if r["failures"]:
            print(f"\n  {len(r['failures'])} FAILURES (no relevant section in top-{K}):")
            for f in r["failures"]:
                print(f"    {f['id']}  expected={f['expected']}\n         got={f['retrieved']}")
        else:
            print(f"\n  no retrieval failures at k={K}.")
        if "generation" in r:
            g = r["generation"]
            print(f"\n  generation: pass_rate={g['pass_rate']}  "
                  f"fact_in_context={g['context_contains_rate']}  "
                  f"fact_in_answer={g['contains_required_rate']}  "
                  f"numeric_grounded={g['numeric_grounded_rate']}  "
                  f"ticker_correct={g['ticker_correct_rate']}")

    if args.json:
        Path(args.json).write_text(json.dumps(
            [{k: v for k, v in r.items() if k != "per_case"} for r in results], indent=2, default=str))
        print(f"\n  wrote {args.json}")
    return 0


# ------------------------------------------------------------------- compare
def cmd_compare(args) -> int:
    shared: dict = {}
    cases = load_golden(args.golden)
    rows = []
    for cfg in LADDER:
        rag = _build(cfg, Path(args.fixtures), shared)
        rows.append((cfg.name, len(rag.chunks), evaluate_retrieval(rag, cases, k=K)))
    base, final = rows[0][2], rows[-1][2]

    print(f"\n| Configuration | Chunks | Hit@1 | Hit@3 | Hit@{K} | MRR | nDCG@{K} | Company purity | p50 ms |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, n, r in rows:
        print(f"| {name} | {n} | {r['hit@1']:.3f} | {r['hit@3']:.3f} | {r[f'hit@{K}']:.3f} | "
              f"{r['mrr']:.3f} | {r[f'ndcg@{K}']:.3f} | {r[f'ticker_purity@{K}']:.3f} | {r['p50_latency_ms']:.1f} |")
    print(f"\n**V0 → V4: hit@1 {base['hit@1']:.3f} → {final['hit@1']:.3f} "
          f"({final['hit@1']-base['hit@1']:+.3f}), MRR {base['mrr']:.3f} → {final['mrr']:.3f} "
          f"({final['mrr']-base['mrr']:+.3f}), company purity "
          f"{base[f'ticker_purity@{K}']:.3f} → {final[f'ticker_purity@{K}']:.3f}.**")

    def by_tag_at1(res):
        acc: dict[str, list[float]] = {}
        for p in res["per_case"]:
            if p["out_of_scope"]:
                continue
            r1 = hit_rate_at_k(p["retrieved_full"], set(p["expected"]), 1)
            for t in p["tags"]:
                acc.setdefault(t, []).append(r1)
        return acc
    b1, f1 = by_tag_at1(base), by_tag_at1(final)
    print("\n| Query type | n | V0 hit@1 | V4 hit@1 |")
    print("|---|---:|---:|---:|")
    for tag in sorted(b1):
        print(f"| {tag} | {len(b1[tag])} | {sum(b1[tag])/len(b1[tag]):.3f} | {sum(f1[tag])/len(f1[tag]):.3f} |")

    diag = [(c.name, evaluate_retrieval(_build(c, Path(args.fixtures), shared), cases, k=K))
            for c in DIAGNOSTICS]
    print("\n| Retriever (same chunking, same k, no rerank) | Recall@1 | Recall@3 | MRR |")
    print("|---|---:|---:|---:|")
    for name, r in diag:
        print(f"| {name} | {r['recall@1']:.3f} | {r['recall@3']:.3f} | {r['mrr']:.3f} |")

    def missed(res):
        return {p["id"] for p in res["per_case"] if not p["out_of_scope"]
                and hit_rate_at_k(p["retrieved_full"], set(p["expected"]), 1) < 1}
    md, mb = missed(diag[0][1]), missed(diag[1][1])
    print(f"\n- dense misses at rank 1: {sorted(md)}")
    print(f"- BM25  misses at rank 1: {sorted(mb)}")
    print(f"- **both** miss: {sorted(md & mb)}")
    print(f"- dense fixes for BM25: {sorted(mb - md)}   BM25 fixes for dense: {sorted(md - mb)}")
    return 0


# ----------------------------------------------------------------- calibrate
def cmd_calibrate(args) -> int:
    shared: dict = {}
    cases = load_golden(args.golden)
    cfg = replace(next(c for c in LADDER if c.name.startswith("V4")), abstain_below=None)
    rag = _build(cfg, Path(args.fixtures), shared)
    r = calibrate_abstention(rag, cases, cost_ratio=args.cost_ratio)

    n_out = sum(1 for c in cases if c.should_refuse)
    n_in = len(cases) - n_out
    print(f"\n{n_in} answerable / {n_out} out-of-scope, scored by the cross-encoder\n")
    print(f"  in-scope  top-score range: {r['in_scope_score_range']}")
    print(f"  out-scope top-score range: {r['out_scope_score_range']}")
    if r["separable"]:
        print("  the two distributions do not overlap — a clean threshold exists")
    else:
        print(f"  DISTRIBUTIONS OVERLAP by {r['overlap']:.2f}: some answerable questions score")
        print("  lower than some out-of-scope ones. No threshold separates them cleanly.")
    print(f"  cost model: 1 missed refusal == {r['cost_ratio']:g} false refusals\n")
    print("  threshold | missed refusals | false refusals")
    print("  ----------|-----------------|---------------")
    for row in [x for x in r["curve"] if x["missed_refusals"] or x["false_refusals"]][:14]:
        print(f"  {row['threshold']:9.2f} | {row['missed_refusals']:15d} | {row['false_refusals']:14d}")

    rec = r["recommended"]
    print(f"\n  RECOMMENDED abstain_below = {rec['threshold']:.2f}   (cost {rec['cost']:.0f})")
    print(f"    catches {n_out - rec['missed_refusals']}/{n_out} out-of-scope; "
          f"wrongly refuses {rec['false_refusals']}/{n_in} answerable {rec['false_ids']}")
    if not r["separable"]:
        clean = min((x["false_refusals"] for x in r["curve"] if x["missed_refusals"] == 0), default=0)
        print(f"\n  CAVEAT: a single reranker score is a weak abstention signal. Refusing every")
        print(f"  out-of-scope question costs {clean}/{n_in} false refusals. The fix is a second")
        print("  signal — rank-1-to-rank-2 margin, or an entailment check — not a finer threshold.")
    return 0


# -------------------------------------------------------------------- ingest
def cmd_ingest(args) -> int:
    sections = load_fixture_sections(Path(args.fixtures))
    print(f"\n{len(sections)} sections from {len({s.ticker for s in sections})} filings\n")
    for strat, kw in (("word_window", {"size": 500, "overlap": 50}), ("section_aware", {})):
        ch = chunk_sections(sections, strat, **kw)
        sizes = [len(c.text) for c in ch]
        print(f"  {strat:14s} {len(ch):5d} chunks   mean {sum(sizes)//len(sizes):5d} chars   "
              f"min {min(sizes):5d}   max {max(sizes):5d}")
    print()
    for s in sections:
        print(f"  {s.doc_id:34s} Item {s.item:<3} {s.title[:40]:42s} {len(s.text):>8,} chars")
    return 0


# --------------------------------------------------------------------- agent
def cmd_agent(args) -> int:
    from finkit.agent import FilingAgent
    from finkit.tools import build_registry
    shared: dict = {}
    rag = _build(LADDER[-1], Path(args.fixtures), shared)
    reg = build_registry(rag, Path(args.fixtures))
    llm = None
    if args.llm:
        from finkit.generate import OpenRouterGenerator
        llm = OpenRouterGenerator(args.model) if args.model else get_generator("openrouter")
    agent = FilingAgent(reg, llm=llm, max_steps=args.max_steps)
    result = agent.run(args.question)
    for e in result.trace:
        ms = f" {e.ms:6.1f}ms" if e.ms else " " * 9
        print(f"  step {e.step} [{e.kind:5s}]{ms}  {e.detail}")
    print(f"\n{result.output}\n")
    print(f"  steps={result.steps}  stop={result.stopped_because}  "
          f"tools={result.tools_used}")
    return 0


def cmd_ingest_daily(args) -> int:
    from datetime import date, timedelta

    from ingest import amfi_nav, health, nse_bhavcopy
    from store import db
    con = db.connect(args.db)
    errors = 0
    try:
        r = amfi_nav.fetch_and_ingest(con)
        print(f"AMFI NAV: {r['rows']} rows as of {r['as_of']}")
        if r["unclassified_categories"]:
            print(f"  unmapped categories: {r['unclassified_categories']}")
    except Exception as e:
        errors += 1; print(f"AMFI NAV failed: {e}", file=sys.stderr)
    day = date.fromisoformat(args.date) if args.date else date.today()
    for back in range(args.days):
        d = day - timedelta(days=back)
        r = nse_bhavcopy.fetch_and_ingest(con, d)
        print(f"NSE bhavcopy {d}: {r['rows']} rows" + (" (holiday)" if r.get("holiday") else ""))
    problems = health.check(con)
    for pr in problems:
        print(f"HEALTH: {pr}", file=sys.stderr)
    # Delivery happens in `cli.py alerts` (deduped, business-day aware).
    return 1 if errors else 0


def cmd_backfill_nav(args) -> int:
    from ingest import mf_history
    from store import db
    con = db.connect(args.db)
    codes = [int(c) for c in args.codes]
    if args.peers:
        codes = sorted(set(codes) | set(mf_history.peer_codes(con, codes)))
    print(f"backfilling {len(codes)} schemes")
    r = mf_history.backfill(con, codes)
    print(f"{r['rows']} rows; {len(r['failed'])} failed")
    return 1 if r["failed"] else 0


def cmd_import_cas(args) -> int:
    import getpass
    from ingest import cas_import
    from store import db
    con = db.connect(args.db)
    password = args.password or getpass.getpass("CAS password: ")
    try:
        r = cas_import.import_cas(con, cas_import.parse_pdf(args.pdf, password))
    except cas_import.CASImportError as e:
        db.log_run(con, "cas_import", False, message=str(e))
        print(f"not imported: {e}", file=sys.stderr)
        return 1
    print(f"statement {r['as_of']}: {r['holdings']} holdings, {r['transactions']} transactions")
    return 0


def cmd_import_groww(args) -> int:
    from datetime import date
    from ingest import groww_export
    from store import db
    r = groww_export.import_groww(db.connect(args.db), args.csv, date.fromisoformat(args.as_of), args.kind)
    print(f"{r['holdings']} holdings")
    for name in r["skipped"]:
        print(f"  skipped (no ISIN): {name}")
    return 0


def cmd_portfolio(args) -> int:
    from quant.portfolio import summary
    from store import db
    s = summary(db.connect(args.db), benchmark_code=args.benchmark)
    if args.json:
        print(json.dumps(s, indent=2, default=str))
        return 0
    if not s["holdings"]:
        print("no holdings; run import-cas first")
        return 1
    pct = lambda x: "   -  " if x is None else f"{x * 100:6.1f}%"  # noqa: E731
    print(f"as of {s['as_of']}   value Rs {s['total_value']:,.0f}   XIRR {pct(s['portfolio_xirr'])}")
    print("\nallocation: " + ", ".join(f"{k} {v * 100:.0f}%" for k, v in s["allocation"]["by_asset"].items()))
    print(f"\n{'holding':48} {'value':>12} {'gain':>12} {'XIRR':>7}")
    for h in s["holdings"]:
        g = h.get("unrealised_gain")
        print(f"{(h['name'] or h['isin'])[:48]:48} {h['value'] or 0:12,.0f} "
              f"{'' if g is None else f'{g:,.0f}':>12} {pct(h.get('xirr'))}")
        if "opportunity_cost" in h:
            oc = h["opportunity_cost"]
            print(f"    vs benchmark: Rs {oc['benchmark_value']:,.0f} (gap {oc['gap']:+,.0f})")
    for f in s["flags"]:
        print(f"! {f['name']}: {f['flag']} (Rs {f['unrealised_loss']:,.0f})")
    for fy, g in sorted(s["realised_gains"].items()):
        print(f"{fy}: equity ST {g['equity_stcg']:,.0f}  LT {g['equity_ltcg']:,.0f}  "
              f"slab {g['slab']:,.0f}  other LT {g['other_ltcg']:,.0f}  est. tax {g['equity_tax_estimate']:,.0f}")
    print("\nEstimates only, not tax advice.")
    return 0


def cmd_risk_quiz(args) -> int:
    from policy.profile import CAPACITY_QUIZ, QUIZ, run_quiz

    def ask(quiz):
        out = []
        for q, opts in quiz:
            print(q)
            for i, (text, _) in enumerate(opts):
                print(f"  {i + 1}. {text}")
            while True:
                a = input("> ").strip()
                if a.isdigit() and 1 <= int(a) <= len(opts):
                    out.append(int(a) - 1)
                    break
        return out
    print("Tolerance: how you would react\n")
    t = ask(QUIZ)
    print("\nCapacity: how much loss you can afford\n")
    c = ask(CAPACITY_QUIZ)
    r = run_quiz(t, c)
    print(f"\nrisk_tolerance: {r['risk_tolerance']}\nrisk_capacity: {r['risk_capacity']}\n"
          f"-> profile used: {r['risk_profile']}  (put the first two lines in policy/user_profile.yaml)")
    return 0


def cmd_scorecard(args) -> int:
    from datetime import date
    from quant.scorecard import scorecard_for_category
    from store import db
    as_of = date.fromisoformat(args.as_of) if args.as_of else date.today()
    rows = scorecard_for_category(db.connect(args.db), args.category, as_of, args.benchmark)
    scored = [r for r in rows if r.score is not None]
    if not scored:
        print(f"no fund in {args.category} has 3 years of NAV history in the store; "
              f"run: python cli.py backfill-nav <code> --peers")
        return 1
    for r in scored[: args.top]:
        m = r.metrics.get("5y") or r.metrics.get("3y")
        print(f"{r.rank:>3}/{r.peers:<3} {r.score:.3f}  {r.name[:55]:55}  "
              f"sortino {m.get('sortino', float('nan')):5.2f}  {' '.join(r.reasons)}")
    return 0


def cmd_suggest(args) -> int:
    from policy import profile as prof
    from policy.explain import explain, gemini_llm
    from policy.suggest import build_packet
    from store import db
    try:
        packet = build_packet(db.connect(args.db), prof.load(args.profile))
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(packet, indent=2, default=str))
        return 0
    llm = gemini_llm() if args.llm else None
    if args.llm and llm is None:
        print("(no Gemini credentials; using the template)", file=sys.stderr)
    out = explain(packet, llm)
    print(out["text"])
    if not out["critic"]["ok"]:
        print("\n(critic rejected the LLM text: " + "; ".join(out["critic"]["problems"]) + ")", file=sys.stderr)
    print(f"\npacket {packet['id']}  source={out['source']}")
    return 0


def cmd_backtest(args) -> int:
    from datetime import date
    from quant.backtest import walk_forward
    from quant.scorecard import category_peers, load_navs
    from store import db
    con = db.connect(args.db)
    end = date.fromisoformat(args.end) if args.end else date.today()
    names = category_peers(con, args.category)
    navs = load_navs(con, list(names), end)
    bench = load_navs(con, [args.benchmark], end).get(args.benchmark) if args.benchmark else None
    r = walk_forward(navs, names, args.category, date.fromisoformat(args.start), end, bench,
                     args.step, args.horizon)
    if args.json:
        print(json.dumps(r, indent=2, default=str))
        return 0
    if not r["periods"]:
        print(r["note"])
        return 1
    pct = lambda x: "   -  " if x is None else f"{x * 100:6.1f}%"  # noqa: E731
    print(f"{args.category}: {len(r['periods'])} periods, {args.horizon}-month forward returns")
    print(f"{'as of':12} {'funds':>5} {'top 20%':>8} {'median':>8} {'bottom':>8} {'index':>8}")
    for p in r["periods"]:
        print(f"{p['as_of']:12} {p['funds']:>5} {pct(p['top_quintile']):>8} {pct(p['median']):>8} "
              f"{pct(p['bottom_quintile']):>8} {pct(p['index']):>8}")
    print(f"{'mean':12} {'':>5} {pct(r['mean_top_quintile']):>8} {pct(r['mean_median']):>8} "
          f"{pct(r['mean_bottom_quintile']):>8} {pct(r['mean_index']):>8}")
    print(f"top quintile beat the median in {r['top_beats_median_pct']:.0%} of periods"
          + (f", the index in {r['top_beats_index_pct']:.0%}" if r["top_beats_index_pct"] is not None else ""))
    return 0


def cmd_alerts(args) -> int:
    from datetime import date
    from alerts import discord as dc
    from alerts import engine
    from policy import profile as prof
    from store import db
    con = db.connect(args.db)
    if args.fetch_announcements:
        from ingest import nse_announcements
        r = nse_announcements.fetch_and_ingest(con, nse_announcements.held_symbols(con))
        print(f"announcements: {r['rows']} rows" + (f", failed {r['failed']}" if r["failed"] else ""))
    try:
        profile = prof.load(args.profile)
    except FileNotFoundError:
        profile = None
    today = date.fromisoformat(args.date) if args.date else date.today()
    send = None if args.dry_run else dc.from_env()
    if not args.dry_run and send is None:
        print("set DISCORD_BOT_TOKEN and DISCORD_USER_ID in .env (or use --dry-run)", file=sys.stderr)
        return 1
    r = engine.run(con, today, profile, send=send, dry_run=args.dry_run)
    for a in r["alerts"]:
        print(a.text().replace("**", ""), end="\n\n")
    print(f"{len(r['alerts'])} new alert(s); delivered {r['delivered']}")
    return 0


def _in_rag(config):
    from finkit.entities import EntityResolver
    from ingest.documents import MANIFEST, load_corpus
    manifest = json.loads(Path(MANIFEST).read_text())
    return FilingRAG(load_corpus(), config, resolver=EntityResolver.from_manifest(manifest))


def cmd_fetch_docs(args) -> int:
    from ingest.documents import fetch
    got = fetch()
    print(f"downloaded {len(got)} document(s)" + (f": {', '.join(got)}" if got else " (all present)"))
    return 0


def cmd_eval_in(args) -> int:
    from finkit.pipeline import IN_LADDER
    cases = load_golden(args.golden)
    rows = []
    for cfg in IN_LADDER:
        r = evaluate_retrieval(_in_rag(cfg), cases, k=5)
        rows.append((cfg.name, r))
        print(f"{cfg.name:36} hit@5 {r['hit@5']:.3f}  mrr {r['mrr']:.3f}  "
              f"purity@5 {r['ticker_purity@5']:.3f}  oos-abstain {r['abstain_rate_out_of_scope']}")
    final = rows[-1][1]
    misses = [p for p in final["per_case"] if not p.get("out_of_scope") and p["hit@5"] < 1]
    for m in misses:
        print(f"  miss {m['id']}: got {m['retrieved'][:3]} expected {m['expected']}")
    if args.json:
        Path(args.json).write_text(json.dumps({n: r for n, r in rows}, indent=2, default=str))
    ok = final["hit@5"] >= 0.9 and final["ticker_purity@5"] == 1.0
    print(f"\nexit check (hit@5 >= 0.9, purity 1.0): {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def cmd_ask_in(args) -> int:
    from finkit.pipeline import IN_DEFAULT
    rag = _in_rag(IN_DEFAULT)
    ans = answer_question(rag, args.question, get_generator("auto" if args.llm else "none"))
    print(ans.text if hasattr(ans, "text") else ans)
    return 0


def cmd_ingest_meta(args) -> int:
    from ingest import scheme_meta
    from policy.rules import CANDIDATE_CATEGORIES
    from store import db
    con = db.connect(args.db)
    cats = args.categories.split(",") if args.categories else \
        sorted({c for cs in CANDIDATE_CATEGORIES.values() for c in cs})
    targets = scheme_meta.target_codes(con, cats)
    if args.limit:
        targets = targets[: args.limit]
    print(f"fetching fund facts for {len(targets)} schemes ({', '.join(cats)} + held)")
    r = scheme_meta.fetch_and_ingest(con, targets)
    print(f"{r['rows']} rows; {len(r['failed'])} failed")
    for code, msg in r["failed"][:10]:
        print(f"  {code}: {msg}")
    return 0 if r["rows"] else 1


def cmd_screen(args) -> int:
    from datetime import date
    from quant.stocks import profile, resolve_stock, screen_holdings
    from store import db
    con = db.connect(args.db)
    as_of = date.fromisoformat(args.as_of) if args.as_of else date.today()
    if args.stocks:
        rows = []
        for s in args.stocks:
            isin = resolve_stock(con, s)
            if isin:
                rows.append(profile(con, isin, as_of, args.benchmark))
            else:
                print(f"no NSE stock matches {s!r}", file=sys.stderr)
    else:
        rows = screen_holdings(con, as_of, args.benchmark)
    if not rows:
        print("nothing to screen (no equity holdings imported; pass symbols instead)")
        return 1
    if args.json:
        print(json.dumps(rows, indent=2, default=str))
        return 0
    pct = lambda x: "    -" if x is None else f"{x * 100:5.0f}%"  # noqa: E731
    print(f"{'stock':14} {'12-1':>6} {'rel':>6} {'off hi':>6} {'vol':>6} {'Rs cr/d':>8}  flags")
    for r in rows:
        v = r.get("value_cr_median")
        print(f"{(r['symbol'] or r['isin'])[:14]:14} {pct(r.get('ret_12_1')):>6} {pct(r.get('rel_12_1')):>6} "
              f"{pct(r.get('dd_52w')):>6} {pct(r.get('vol_ann')):>6} {'-' if v is None else f'{v:,.1f}':>8}  "
              + " ".join(r.get("reasons", [])))
    print(f"\nprice data to {max((r['price_date'] or '') for r in rows)}; split/bonus adjusted via NSE prev_close")
    return 0


def cmd_status(args) -> int:
    from store import db
    con = db.connect(args.db)
    for t in ("schemes", "nav", "stocks", "prices", "corporate_actions", "index_tri",
              "my_holdings", "my_transactions", "fund_holdings", "scheme_meta", "announcements",
              "alerts_sent"):
        print(f"{t:18} {con.execute(f'SELECT count(*) FROM {t}').fetchone()[0]:>10}")
    print("\nlast runs:")
    for row in con.execute("""SELECT feed, max(run_at), arg_max(ok, run_at), arg_max(as_of, run_at)
                              FROM feed_runs GROUP BY feed ORDER BY feed""").fetchall():
        print(f"  {row[0]:14} {row[1]}  ok={row[2]}  as_of={row[3]}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    fx, gl = str(DEFAULT_FIXTURES), str(DEFAULT_GOLDEN)

    a = sub.add_parser("ask"); a.add_argument("question")
    a.add_argument("--config", default="V4"); a.add_argument("--fixtures", default=fx)
    a.add_argument("--llm", action="store_true", help="use OpenRouter instead of extractive output")
    a.set_defaults(func=cmd_ask)

    e = sub.add_parser("eval")
    e.add_argument("--config", default=None); e.add_argument("--fixtures", default=fx)
    e.add_argument("--golden", default=gl); e.add_argument("--generation", action="store_true")
    e.add_argument("--llm", action="store_true"); e.add_argument("--json", default=None)
    e.set_defaults(func=cmd_eval)

    c = sub.add_parser("compare")
    c.add_argument("--fixtures", default=fx); c.add_argument("--golden", default=gl)
    c.set_defaults(func=cmd_compare)

    cal = sub.add_parser("calibrate")
    cal.add_argument("--fixtures", default=fx); cal.add_argument("--golden", default=gl)
    cal.add_argument("--cost-ratio", type=float, default=5.0)
    cal.set_defaults(func=cmd_calibrate)

    i = sub.add_parser("ingest"); i.add_argument("--fixtures", default=fx)
    i.set_defaults(func=cmd_ingest)

    ag = sub.add_parser("agent"); ag.add_argument("question")
    ag.add_argument("--fixtures", default=fx); ag.add_argument("--llm", action="store_true")
    ag.add_argument("--model", default=None, help="OpenRouter model id for the planner")
    ag.add_argument("--max-steps", type=int, default=8)
    ag.set_defaults(func=cmd_agent)

    dbh = "DuckDB path (default data/invest.duckdb or $INVEST_DB)"
    idl = sub.add_parser("ingest-daily"); idl.add_argument("--db", default=None, help=dbh)
    idl.add_argument("--date", default=None, help="YYYY-MM-DD, default today")
    idl.add_argument("--days", type=int, default=1, help="also fetch this many prior bhavcopies")
    idl.set_defaults(func=cmd_ingest_daily)

    bf = sub.add_parser("backfill-nav"); bf.add_argument("codes", nargs="+")
    bf.add_argument("--db", default=None, help=dbh)
    bf.add_argument("--peers", action="store_true", help="include category peers (direct-growth)")
    bf.set_defaults(func=cmd_backfill_nav)

    st = sub.add_parser("status"); st.add_argument("--db", default=None, help=dbh)
    st.set_defaults(func=cmd_status)

    ic = sub.add_parser("import-cas"); ic.add_argument("pdf"); ic.add_argument("--db", default=None, help=dbh)
    ic.add_argument("--password", default=None, help="omit to be prompted (keeps it out of shell history)")
    ic.set_defaults(func=cmd_import_cas)

    ig = sub.add_parser("import-groww"); ig.add_argument("csv"); ig.add_argument("--db", default=None, help=dbh)
    ig.add_argument("--as-of", required=True, help="YYYY-MM-DD of the export")
    ig.add_argument("--kind", choices=["equity", "mf"], default="equity")
    ig.set_defaults(func=cmd_import_groww)

    pf = sub.add_parser("portfolio"); pf.add_argument("--db", default=None, help=dbh)
    pf.add_argument("--benchmark", type=int, default=None, help="AMFI code to compare each fund against")
    pf.add_argument("--json", action="store_true")
    pf.set_defaults(func=cmd_portfolio)

    sub.add_parser("risk-quiz").set_defaults(func=cmd_risk_quiz)

    sc = sub.add_parser("scorecard"); sc.add_argument("category", help="e.g. equity.flexi_cap")
    sc.add_argument("--db", default=None, help=dbh); sc.add_argument("--as-of", default=None)
    sc.add_argument("--benchmark", type=int, default=None, help="AMFI code of an index fund")
    sc.add_argument("--top", type=int, default=15)
    sc.set_defaults(func=cmd_scorecard)

    sg = sub.add_parser("suggest"); sg.add_argument("--db", default=None, help=dbh)
    sg.add_argument("--profile", default=None, help="default policy/user_profile.yaml")
    sg.add_argument("--llm", action="store_true", help="explain with Gemini (critic-checked)")
    sg.add_argument("--json", action="store_true", help="print the raw decision packet")
    sg.set_defaults(func=cmd_suggest)

    bt = sub.add_parser("backtest"); bt.add_argument("category"); bt.add_argument("--db", default=None, help=dbh)
    bt.add_argument("--start", required=True); bt.add_argument("--end", default=None)
    bt.add_argument("--benchmark", type=int, default=None)
    bt.add_argument("--step", type=int, default=12, help="months between rebalance dates")
    bt.add_argument("--horizon", type=int, default=12, help="forward-return months")
    bt.add_argument("--json", action="store_true")
    bt.set_defaults(func=cmd_backtest)

    al = sub.add_parser("alerts"); al.add_argument("--db", default=None, help=dbh)
    al.add_argument("--dry-run", action="store_true", help="print, do not send or record")
    al.add_argument("--date", default=None, help="YYYY-MM-DD, default today")
    al.add_argument("--profile", default=None)
    al.add_argument("--fetch-announcements", action="store_true", help="best-effort NSE fetch first")
    al.set_defaults(func=cmd_alerts)

    sub.add_parser("fetch-docs").set_defaults(func=cmd_fetch_docs)
    ei = sub.add_parser("eval-in"); ei.add_argument("--golden", default=str(Path("eval/golden_in.jsonl")))
    ei.add_argument("--json", default=None); ei.set_defaults(func=cmd_eval_in)
    ai = sub.add_parser("ask-in"); ai.add_argument("question")
    ai.add_argument("--llm", action="store_true"); ai.set_defaults(func=cmd_ask_in)

    im = sub.add_parser("ingest-meta"); im.add_argument("--db", default=None, help=dbh)
    im.add_argument("--categories", default=None, help="comma-separated; default = suggestion categories")
    im.add_argument("--limit", type=int, default=0)
    im.set_defaults(func=cmd_ingest_meta)

    scr = sub.add_parser("screen"); scr.add_argument("stocks", nargs="*", help="ISINs, symbols or names")
    scr.add_argument("--db", default=None, help=dbh); scr.add_argument("--as-of", default=None)
    scr.add_argument("--benchmark", type=int, default=120716, help="index fund AMFI code (0 = none)")
    scr.add_argument("--json", action="store_true")
    scr.set_defaults(func=cmd_screen)

    args = p.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
