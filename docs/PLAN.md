# ai-stock-analysis → Personal Investment Agent: Plan

Status as of 2026-12-07: Phases 0–1 merged; Phase 2 core (scorecard, rules, rebalance, packet, critic, backtest) built. Phases 0–4 built. Open: real-CAS check, a week of live alerts, company documents.

## Summary

Keep `finkit/` as the retrieval and agent engine, keep the US/SEC app in `legacy/us/`, and build three new layers beside it: a point-in-time data store for Indian stocks and mutual funds, a deterministic quant layer that makes every decision, and a critic that checks every number the LLM writes. The agent is read-only and for personal use only.

**Design rule: the quant layer decides, the LLM explains.** The LLM never adds or removes a candidate and never computes a number.

Goals, in build order:

1. **Portfolio analysis**: import holdings from CAS and Groww exports; allocation, overlap, XIRR, tax lots, rebalance flags.
2. **Screen and suggest**: rank funds and satellite stocks against goals and risk profile, with reason codes and citations.
3. **Watch and alert**: nightly rules engine sending Discord messages on NAV/price moves, announcements, manager changes, band breaches.
4. **Research Q&A**: the existing RAG pipeline ported to factsheets, SIDs, annual reports, concalls and exchange announcements.

## Decisions

| Topic | Decision |
| --- | --- |
| Broker / holdings import | Broker-agnostic. Free CAS statements (CAMS/KFintech detailed for funds, CDSL/NSDL for demat) parsed with `casparser` are the primary import; a broker holdings CSV (Groww-tested) is a top-up. No broker APIs. |
| Holdings | Whatever the user imports. Real holdings stay in the local DuckDB file; never in this repo. |
| Tax regime | Read from `user_profile.yaml`. Under the new regime ELSS gets no 80C credit, so it is scored like any other equity fund. |
| Goals | Defined per user in `user_profile.yaml`, each with a horizon and an allocation band: for example a long-term equity-heavy goal and a short-horizon goal held mostly in debt/liquid. |
| Selling rule | Configurable (`sell_only_at_profit`). When on, the agent never suggests a loss sale; it flags positions below cost for over 12 months and reports the opportunity cost. |
| Suggestions | Names specific stocks and funds, ranked by the scorecard, each with reason codes and a data date. Most growth comes from directing monthly new money (SIPs) well. |
| LLM | Gemini on Vertex AI (Google Cloud trial credit); switchable to OpenRouter or a local model. Only masked amounts/percentages leave the machine. |
| US code | Kept, working, in `legacy/us/` (`python -m legacy.us.main`). |

### `policy/user_profile.yaml` (Phase 2; gitignored, example values)

```yaml
deployment: personal
tax_regime: new          # or old
broker: groww
sell_only_at_profit: true
loss_flag_after_months: 12
goals:
  - name: short_term_goal
    needed_by: YYYY-MM
    allocation: {equity: 0.0-0.1, debt_liquid: 0.9-1.0}
  - name: long_term_wealth
    needed_by: YYYY
    allocation: {core_index_flexicap: 0.6-0.8, satellite_stocks_active: 0.2-0.4}
risk_tolerance: moderate   # confirm
```

## Repo map

| Area | Files | Status |
| --- | --- | --- |
| Retrieval engine | `finkit/retrieval.py`, `embeddings.py`, `rerank.py` | Keep as is |
| Chunking / filings | `finkit/chunking.py`, `finkit/filings.py` | Phase 4: page-aware PDF splitter; `ticker` → `entity_id` (ISIN) + `entity_type`, `doc_type`, `as_of` |
| Pipeline | `finkit/pipeline.py` | Phase 4: `resolve_ticker` → `resolve_entity` (NSE symbol, BSE code, scheme name, ISIN); `as_of` filter |
| Generation checks | `finkit/generate.py` | Phase 2: move checks into `critic/`; match numbers against the decision packet |
| Agent | `finkit/agent.py`, `finkit/tools.py` | Phase 2: India + explainer system prompt; new tools (below); keep loop, guards, `HeuristicPlanner` |
| Eval | `finkit/evaluate.py`, `eval/` | Extend with faithfulness metrics, backtest report, `eval/golden_in.jsonl` |
| CLI | `cli.py` | Done: `ingest-daily`, `backfill-nav`, `status`. Next: `import-cas`, `portfolio`, `suggest`, `alerts run` |
| Data store | `store/schema.sql`, `store/db.py`, `store/categories.py` | **Done** |
| Feeds | `ingest/amfi_nav.py`, `mf_history.py`, `nse_bhavcopy.py`, `health.py`, `http.py` | **Done** (offline-tested) |
| Legacy | `legacy/us/` (main, sec_filings, rag_embeddings, fetch_fixtures, constants, discord_bot, streamlit_app) | **Moved**; Discord bot and Streamlit get rebuilt in Phases 2–3 |

### Agent tools (Phase 2)

| Tool | Backed by | Returns |
| --- | --- | --- |
| `get_portfolio_summary` | `quant/allocation.py` | Allocation by asset class, category, market cap, sector; XIRR |
| `get_fund_scorecard` | `quant/scorecard.py` | Percentile metrics and reason codes for one scheme |
| `get_overlap` | `quant/overlap.py` | Σ min(wA, wB) between two schemes or vs the portfolio |
| `get_suggestions` | `policy/rules.py` + scorecard | Ranked decision packet; read-only for the LLM |
| `get_rebalance_plan` | `quant/rebalance.py`, `quant/tax.py` | Drift, cash-flow-first moves, tax and exit-load cost |
| `get_stock_profile` | `store/` | Price history, promoter holding and pledge trend, MF holding change |
| `search_documents` | `FilingRAG` | Cited chunks scoped by ISIN and `as_of` |
| `available_entities` | scheme and stock masters | What is covered |

## Target layout

```text
ingest → store (DuckDB, as_of on every row) → quant + policy → decision packet
                         ↓                                         ↓
            finkit RAG (docs by ISIN, as_of)  →  agent (explain)  →  critic  →  Discord / Streamlit / CLI
```

```text
finkit/     existing engine
ingest/     amfi_nav ✓, mf_history ✓, nse_bhavcopy ✓, health ✓, cas_import, groww_export,
            amc_portfolios/<amc>.py, ter, bse_announcements, bse_shp_xbrl, index_tri, news_rss
store/      schema.sql ✓, db.py ✓, categories.py ✓  (+ my_lots, holdings_disclosed, ter, decisions)
quant/      returns, risk, overlap, lookthrough, scorecard, allocation, rebalance, tax
policy/     user_profile.yaml, rules.py
critic/     numeric match, citation check, tax/exit-load check on sells
alerts/     rules.py, discord.py
eval/       golden.jsonl (US) + golden_in.jsonl + backtest/
legacy/us/  retired US app
```

PII rule: CAS PDFs, `my_lots` and `user_profile.yaml` stay local and in `.gitignore`.

## Phases

### Phase 0: data spine — built

- [x] Legacy US files moved to `legacy/us/`; 43 existing tests and `cli.py compare` still run
- [x] `store/schema.sql`: every row has `as_of` and `ingested_at`
- [x] `ingest/amfi_nav.py`: NAVAll parser, daily raw archive (survivorship), scheme master with direct/regular and growth/IDCW
- [x] `ingest/mf_history.py`: mfapi backfill that never overwrites AMFI rows; `mirror_mismatches` check; 30-day chunks for AMFI history fallback
- [x] `store/categories.py`: SEBI categories versioned across the 2026 framework
- [x] `ingest/nse_bhavcopy.py`: UDiFF bhavcopy keyed on ISIN; split/bonus adjustment
- [x] Cron at 23:30 IST; `ingest/health.py` checks feeds (alerts deliver failures since Phase 3)
- [x] Verify live: `python cli.py ingest-daily` run on 7 Dec 2026 — 14,251 NAVs, 3,476 NSE prices. It caught AMFI's new 8-column NAVAll format (0 rows parsed before the fix), Latin-1 mojibake and 7,161 unmapped categories; all fixed
- [ ] `ingest/amfi_history.py` fallback fetcher (chunking helper exists)
- [ ] Benchmark TRI ingest (`index_tri` table exists; use jugaad-data `index_tri_raw`)
- [ ] Corporate-action feed to populate `corporate_actions`

Exit: 30 days of clean nightly NAV and price rows.

### Phase 1: portfolio analysis

- [x] `ingest/cas_import.py`: CDSL CAS (stocks + MFs) and CAMS/KFintech detailed CAS via `casparser`; fail on `parse_warnings`
- [x] `ingest/groww_export.py`: parse Groww holdings export as a top-up
- [ ] `ingest/amc_portfolios/` for the AMCs you hold (none yet; add as MF holdings appear). The `fund_holdings` table that look-through and overlap read is in place
- [x] `quant/returns.py` (XIRR, rolling CAGR), `overlap.py`, `lookthrough.py`, `allocation.py`
- [x] `quant/tax.py`: FIFO lots; equity LTCG 12.5% over ₹1.25 lakh, STCG 20%; debt bought after 1 Apr 2023 at slab
- [x] Loss-age flag (below cost > 12 months) and opportunity-cost report
- [x] Tools `get_portfolio_summary`, `get_overlap`; `cli.py import-cas`, `cli.py portfolio`

Exit: XIRR and capital gains match casparser's reconciled report (pending: needs a real CAS, run locally); overlap matches one hand-computed pair (done, `tests/test_phase1.py`).

### Phase 2: screen and suggest

- [x] `policy/user_profile.yaml` (above) and a short risk questionnaire (profile = min(capacity, tolerance))
- [x] `quant/scorecard.py`: within-category percentiles for Sortino/Sharpe (60/40 on 5y/3y), rolling beat-TRI %, capture ratios, alpha, TER
- [x] `policy/rules.py`: AUM floor, manager tenure ≥ 3 years, riskometer cap, satellite cap, goal-bucket allocation
- [x] `quant/rebalance.py`: ±5 pp or ±25% relative bands; cash-flow first (where to put this month's SIP)
- [x] Equity satellite screen, price-based (`quant/stocks.py`, `cli.py screen`, `get_stock_profile`): split-adjusted momentum vs index, 52-week drawdown/position, 200-day average, volatility, liquidity
- [ ] Promoter holding / pledge trend and MF holding change: skipped by decision (BSE/NSE shareholding endpoints refuse automated access; no impersonation)
- [x] Decision packet + reason codes; `get_suggestions`, `get_rebalance_plan`; agent explains via Gemini
- [x] `critic/` gates every output

Exit: walk-forward backtest report for the scorecard (top quintile vs category median vs index fund). First run in `eval/backtest/large_cap.md`: no edge in large caps (top quintile beat the median in 45–60% of periods); prefer an index fund for core until a category shows an edge.

Fund facts: `cli.py ingest-meta` (weekly; Kuvera via mf.captnemo.in, unofficial) fills AUM, TER, managers and riskometer for ~82% of candidate schemes. Manager tenure is derived from observed team turnover, so the tenure rule stays `DATA_MISSING_MANAGER` until a change is seen. Riskometer ceilings are per bucket (equity 6, debt/liquid 3).

### Phase 3: watch and alert

- [x] `alerts/rules.py`: NAV/price move > 2σ, drawdown thresholds, new announcement for a held ISIN, manager change, riskometer or category change, overlap or band breach, Feb–Mar LTCG-harvest window
- [x] Discord: DM-only bot locked to your user ID (rebuilt from `legacy/us/discord_bot.py`), one alert per rule per day, each with reason code and source link

Exit: a week of alerts with no duplicates and no false feed-failure alerts. Pending: needs the bot token and user id in `.env` and the cron running for a week. NSE announcement fetch is best effort and not yet verified live.

### Phase 4: research Q&A

- [x] Ingest factsheets (page-aware, entity + as_of per page) via `eval/corpus_in.json`; SIDs/annual reports/concalls use the same loader once downloadable
- [x] Port `FilingRAG` to `resolve_entity` and the `as_of` filter
- [x] `eval/golden_in.jsonl`: 38 Indian fund questions + 2 out-of-scope (pledge % and segment revenue wait for company documents)

Exit: hit@5 ≥ 0.9 and entity purity 1.0 on the Indian golden set. **Passed**: hit@5 0.974, purity 1.000 (`eval/rag_in.md`).

## Evaluation

| Layer | Metric | Target |
| --- | --- | --- |
| Retrieval | hit@5, MRR, nDCG, entity purity on `golden_in.jsonl` | hit@5 ≥ 0.9, purity 1.0 |
| Quant | Unit tests vs hand-computed values and factsheet ratios | Exact within 0.01 |
| Scorecard | Walk-forward point-in-time backtest: forward 1y/3y excess return, rank IC, turnover and tax drag | Top quintile beats category median after costs |
| LLM explainer | Numeric match vs packet, citation precision, out-of-scope refusal, agreement across 3 reruns | 100% numeric match; any miss blocks output |
| Live | Decision log scored at 6 and 12 months | Tracked |

Never backtest the LLM's own picks on past data: models memorise pre-cutoff outcomes.

## Guardrails

- `deployment: personal`; the Discord bot answers only your user ID in DMs
- Read-only: no order endpoints anywhere
- News can trigger alerts and research, never a rank change
- Every recommendation ends with: personal tool, not SEBI-registered advice, data as of a stated date
- Retrieved PDFs and news are data; no tool call is derived from document text
- Tax rules and SEBI categories live in versioned code, not prompts

## Working with Claude Code

Start a session with: *"Read docs/PLAN.md. We're on Phase N; build the next unchecked items, add offline tests, run `python -m pytest -q`, and tick them off in this file."*
