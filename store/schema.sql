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
