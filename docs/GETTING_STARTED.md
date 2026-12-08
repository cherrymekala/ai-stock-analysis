# Getting started: your own Indian portfolio

This guide takes you from a fresh clone to portfolio analysis, fund suggestions and private alerts on your own holdings.

Personal research tool, not investment advice.

## Where your data stays

Everything personal stays on your machine:
- **Statements:** CAS PDFs and broker exports are files you keep yourself.
- **Database:** `data/invest.duckdb`.
- **Profile:** `policy/user_profile.yaml`.

`data/`, `cas/`, `*.cas.pdf` and `policy/user_profile.yaml` are all in `.gitignore`.

Nothing is uploaded, with one exception: if you turn on LLM explanations, only a masked summary goes to the model. Rupee amounts are replaced with placeholders; percentages, ranks and public fund names are sent.

## 1. Install

You need Python 3.11+.

```bash
git clone <this repo> && cd ai-stock-analysis
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # fill in only what you use; see step 6
```

## 2. Load market data

```bash
python cli.py ingest-daily --days 400   # AMFI NAVs + about a year of NSE bhavcopies (slow the first time)
python cli.py ingest-meta               # fund facts: AUM, TER, managers, riskometer
python cli.py status                    # row counts and last feed runs
```

To score funds, backfill NAV history for the categories you care about. `--peers` adds every direct-growth fund in the same category:

```bash
python cli.py backfill-nav 120716 --peers   # 120716 = UTI Nifty 50 Index Fund, the default benchmark
```

## 3. Get your statements

India has two kinds of consolidated account statement (CAS). Get the ones that match what you hold. Both are free.

### Mutual funds: CAMS + KFintech detailed CAS (recommended)

This statement has every transaction since each folio opened. That history is what XIRR, FIFO tax lots, capital gains and the "below cost for over 12 months" flag need. It covers funds bought through any app or platform, because they are all registered with CAMS or KFintech.

1. Request it at [camsonline.com](https://www.camsonline.com): **Investors → Statements → CAS – CAMS+KFintech**. [MF Central](https://www.mfcentral.com) offers the same statement.
2. Pick these options:
   - **Detailed** (with transactions), not Summary.
   - **Specific period:** from before your first investment until today.
   - **All folios, including zero-balance ones.** Without them, funds you sold completely are missing from your realised gains.
   - **A password you choose.** It arrives by email within minutes.

### Shares held in demat: CDSL or NSDL CAS

Your depository emails one each month in which you had a transaction. The password is usually your PAN in capitals. You can also request one on the CDSL or NSDL investor website.

**Limitation:** a depository CAS lists holdings, not trades. Shares show their value and allocation, but no XIRR, buy dates or tax lots.

### Broker holdings export (optional top-up)

The parser was built for Groww's holdings CSV, and Groww is the only broker it has been tested with. It matches columns by name (stock or scheme name, ISIN, quantity, average price, closing price), so other brokers' exports may work if their headers are similar. If yours doesn't work, open an issue with the header row only, never your data.

### Import

```bash
mkdir -p cas && mv ~/Downloads/<statement>.pdf cas/   # cas/ is gitignored
python cli.py import-cas cas/<statement>.pdf          # prompts for the password; never pass it as an argument
python cli.py import-groww holdings.csv --as-of 2026-12-05
python cli.py portfolio                               # value, XIRR, allocation, gains, flags
```

A statement that `casparser` reports problems with is refused rather than imported half-right. If that happens, request a fresh copy of the statement.

## 4. Write your profile

```bash
cp policy/user_profile.example.yaml policy/user_profile.yaml
python cli.py risk-quiz      # sets risk_tolerance and risk_capacity; your profile is the lower of the two
```

Edit the goals in the file:
- **Allocation bands:** for example `core: [0.6, 0.8]`.
- **Holdings:** list the ISINs that belong to each goal. Anything unlisted goes to the goal marked `default: true`.
- **`monthly_investment`:** the new money you invest each month.
- **`sell_only_at_profit`:** when on, the tool never suggests selling a holding at a loss.

## 5. Use it

```bash
python cli.py suggest                       # where this month's money should go, and why
python cli.py scorecard equity.flexi_cap    # how funds rank within their category
python cli.py screen                        # price screen of the shares you hold
python cli.py backtest equity.large_cap --start 2016-01-01 --benchmark 120716
python cli.py alerts --dry-run              # what tonight's alerts would say
```

**Read `eval/backtest/large_cap.md` before trusting fund rankings.** In large caps the scorecard had no edge over the median fund, so a low-cost index fund is the sensible core there.

## 6. Optional extras

| Feature | Setting in `.env` | How to get it |
| --- | --- | --- |
| Private alerts by Discord DM | `DISCORD_BOT_TOKEN`, `DISCORD_USER_ID` | 1. Discord Developer Portal → New Application → Bot → copy the token.<br>2. Turn on Developer Mode in Discord, then right-click your name → Copy User ID.<br>3. Open a DM with the bot once so it can message you. |
| Nightly runs | none | Run `./setup_cron.sh` and add the cron line it prints. It runs ingest and alerts each night and refreshes fund facts on Sundays. |
| Written explanations (`suggest --llm`) | `GOOGLE_CLOUD_PROJECT` (Vertex AI) or `GEMINI_API_KEY`, plus `pip install google-genai` | A checker throws out any explanation containing a number, fund or sale that the decision packet doesn't have. |
| Research Q&A on fund documents | none | Run `python cli.py fetch-docs`, then `python cli.py ask-in "..."`. Add your own PDFs to `eval/corpus_in.json`. |
| SEC-filing Q&A and the US agent | `OPENROUTER_API_KEY` | See the main README. |

## Data sources and their limits

| Data | Source | Note |
| --- | --- | --- |
| Mutual fund NAVs | AMFI daily file; mfapi.in for history | Official / community mirror |
| Stock prices | NSE bhavcopy archive | Splits and bonuses are adjusted using NSE's restated previous close |
| Fund facts | Kuvera's fund API via mf.captnemo.in | **Unofficial.** About 80% coverage; new schemes are often missing. The tool keeps the source and the expense-ratio date on every row. |
| Exchange announcements | NSE, best effort | Not verified live; failures are logged, not alerted |
| Promoter holding and pledges | not included | BSE and NSE shareholding endpoints refuse automated access |
