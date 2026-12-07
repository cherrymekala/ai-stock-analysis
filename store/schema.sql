-- Point-in-time store. Every fact carries the date it describes (as_of) and
-- the moment we learned it (ingested_at), so a backtest at date t can ask
-- "what did we know on t?" and never see later data.

CREATE TABLE IF NOT EXISTS schemes (
    scheme_code     INTEGER PRIMARY KEY,      -- AMFI code
    scheme_name     VARCHAR NOT NULL,
    amc             VARCHAR,
    category_raw    VARCHAR,                  -- AMFI header exactly as published
    category        VARCHAR,                  -- internal enum, see store/categories.py
    plan            VARCHAR,                  -- 'direct' | 'regular'
    option          VARCHAR,                  -- 'growth' | 'idcw'
    isin_growth     VARCHAR,
    isin_reinvest   VARCHAR,
    first_seen      DATE NOT NULL,
    last_seen       DATE NOT NULL             -- stops advancing when a scheme dies/merges
);

CREATE TABLE IF NOT EXISTS nav (
    scheme_code     INTEGER NOT NULL,
    as_of           DATE NOT NULL,
    nav             DOUBLE NOT NULL,
    source          VARCHAR NOT NULL,         -- 'amfi_daily' | 'mfapi' | 'amfi_history'
    ingested_at     TIMESTAMP NOT NULL,
    PRIMARY KEY (scheme_code, as_of)
);

CREATE TABLE IF NOT EXISTS stocks (
    isin            VARCHAR PRIMARY KEY,
    symbol          VARCHAR,                  -- NSE symbol
    bse_code        VARCHAR,
    name            VARCHAR,
    series          VARCHAR,
    first_seen      DATE NOT NULL,
    last_seen       DATE NOT NULL
);

CREATE TABLE IF NOT EXISTS prices (
    isin            VARCHAR NOT NULL,
    as_of           DATE NOT NULL,
    open            DOUBLE, high DOUBLE, low DOUBLE,
    close           DOUBLE NOT NULL,
    prev_close      DOUBLE,
    volume          BIGINT,
    source          VARCHAR NOT NULL,         -- 'nse_bhavcopy'
    ingested_at     TIMESTAMP NOT NULL,
    PRIMARY KEY (isin, as_of)
);

-- Splits/bonuses. Bhavcopy prices are unadjusted; quant/ applies these.
CREATE TABLE IF NOT EXISTS corporate_actions (
    isin            VARCHAR NOT NULL,
    ex_date         DATE NOT NULL,
    kind            VARCHAR NOT NULL,         -- 'split' | 'bonus' | 'dividend'
    ratio           DOUBLE,                   -- price multiplier for split/bonus, e.g. 0.5 for 1:1 bonus
    amount          DOUBLE,                   -- per-share cash for dividends
    ingested_at     TIMESTAMP NOT NULL,
    PRIMARY KEY (isin, ex_date, kind)
);

CREATE TABLE IF NOT EXISTS index_tri (
    index_name      VARCHAR NOT NULL,
    as_of           DATE NOT NULL,
    tri             DOUBLE NOT NULL,
    ingested_at     TIMESTAMP NOT NULL,
    PRIMARY KEY (index_name, as_of)
);

CREATE TABLE IF NOT EXISTS feed_runs (
    feed            VARCHAR NOT NULL,
    run_at          TIMESTAMP NOT NULL,
    as_of           DATE,
    ok              BOOLEAN NOT NULL,
    rows            INTEGER,
    message         VARCHAR
);

-- ---------------------------------------------------------------------------
-- Personal portfolio (Phase 1). These rows come from YOUR CAS / broker
-- exports. They live only in the local DuckDB file (data/ is gitignored);
-- never export them into fixtures or commit them.

-- Point-in-time holdings snapshot, one row per instrument per account.
CREATE TABLE IF NOT EXISTS my_holdings (
    as_of           DATE NOT NULL,            -- statement date
    source          VARCHAR NOT NULL,         -- 'cas_cams' | 'cas_cdsl' | 'groww'
    kind            VARCHAR NOT NULL,         -- 'mf' | 'equity'
    isin            VARCHAR NOT NULL,
    account         VARCHAR NOT NULL,         -- folio or demat id ('' if unknown)
    scheme_code     INTEGER,                  -- AMFI code for MFs
    name            VARCHAR,
    units           DOUBLE NOT NULL,
    price           DOUBLE,
    value           DOUBLE,
    cost            DOUBLE,                   -- total cost as the statement reports it
    ingested_at     TIMESTAMP NOT NULL,
    PRIMARY KEY (as_of, source, kind, isin, account)
);

-- Transaction ledger (detailed CAMS/KFintech CAS only). Feeds FIFO lots,
-- XIRR and capital gains.
CREATE TABLE IF NOT EXISTS my_transactions (
    source          VARCHAR NOT NULL,
    account         VARCHAR NOT NULL,
    isin            VARCHAR NOT NULL,
    seq             INTEGER NOT NULL,         -- order within the statement
    scheme_code     INTEGER,
    name            VARCHAR,
    date            DATE NOT NULL,
    type            VARCHAR NOT NULL,         -- casparser TransactionType
    units           DOUBLE,
    amount          DOUBLE,                   -- cash in (+) for buys, out (-) for sells as CAS prints
    price           DOUBLE,
    ingested_at     TIMESTAMP NOT NULL,
    PRIMARY KEY (source, account, isin, seq)
);

-- Fund portfolio disclosures (AMC monthly factsheets) for look-through and
-- overlap. weight is a fraction of the fund's net assets.
CREATE TABLE IF NOT EXISTS fund_holdings (
    scheme_code     INTEGER NOT NULL,
    as_of           DATE NOT NULL,
    isin            VARCHAR NOT NULL,         -- underlying security
    name            VARCHAR,
    sector          VARCHAR,
    asset_class     VARCHAR,                  -- 'equity' | 'debt' | 'cash' | 'other'
    weight          DOUBLE NOT NULL,
    ingested_at     TIMESTAMP NOT NULL,
    PRIMARY KEY (scheme_code, as_of, isin)
);

-- Scheme facts the rules need that NAVs cannot give (Phase 2). Filled from
-- AMC factsheets / AMFI disclosures; any column may be NULL, and rules that
-- need a missing value say so with a DATA_MISSING reason code.
CREATE TABLE IF NOT EXISTS scheme_meta (
    scheme_code     INTEGER NOT NULL,
    as_of           DATE NOT NULL,
    aum_cr          DOUBLE,                   -- assets under management, Rs crore
    ter             DOUBLE,                   -- total expense ratio, fraction (0.0065 = 0.65%)
    manager_since   DATE,                     -- current lead manager's start date on the scheme
    riskometer      INTEGER,                  -- 1 low .. 6 very high (SEBI riskometer)
    exit_load       VARCHAR,
    ingested_at     TIMESTAMP NOT NULL,
    PRIMARY KEY (scheme_code, as_of)
);

-- ---------------------------------------------------------------------------
-- Phase 3: watch and alert.

-- Exchange announcements for held stocks (NSE corporate announcements).
CREATE TABLE IF NOT EXISTS announcements (
    isin            VARCHAR NOT NULL,
    published_at    TIMESTAMP NOT NULL,
    title           VARCHAR NOT NULL,
    url             VARCHAR,
    source          VARCHAR NOT NULL,         -- 'nse'
    ingested_at     TIMESTAMP NOT NULL,
    PRIMARY KEY (isin, published_at, title)
);

-- Last value each watcher saw (manager, riskometer, category per held scheme),
-- so a change is reported once, when it happens.
CREATE TABLE IF NOT EXISTS alert_state (
    key             VARCHAR PRIMARY KEY,      -- e.g. 'category:120716'
    value           VARCHAR,
    updated_at      TIMESTAMP NOT NULL
);

-- Every alert delivered. The primary key is the dedupe rule:
-- one alert per rule per subject per day.
CREATE TABLE IF NOT EXISTS alerts_sent (
    day             DATE NOT NULL,
    rule            VARCHAR NOT NULL,
    subject         VARCHAR NOT NULL,         -- ISIN, scheme code, goal or feed name
    title           VARCHAR,
    sent_at         TIMESTAMP NOT NULL,
    channel         VARCHAR NOT NULL,         -- 'discord' | 'dry_run'
    PRIMARY KEY (day, rule, subject)
);

-- scheme_meta additions (fund-facts feed). ADD COLUMN IF NOT EXISTS keeps
-- databases created before this feed working.
ALTER TABLE scheme_meta ADD COLUMN IF NOT EXISTS managers VARCHAR;      -- '; '-joined names as published
ALTER TABLE scheme_meta ADD COLUMN IF NOT EXISTS ter_date DATE;         -- date the TER figure refers to
ALTER TABLE scheme_meta ADD COLUMN IF NOT EXISTS source VARCHAR;        -- 'kuvera' | 'manual'
