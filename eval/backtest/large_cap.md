# Scorecard walk-forward backtest: equity.large_cap

Run 2026-12-07 on AMFI/mfapi NAVs (direct-growth plans). Benchmark: UTI Nifty 50 Index Fund (120716) as the TRI proxy. Each row: scorecard computed with data up to the date, then the next 12 months' return.

```text
equity.large_cap: 10 periods, 12-month forward returns
as of        funds  top 20%   median   bottom    index
2016-01-01      21     3.5%     4.3%     7.3%     3.9%
2017-01-01      21    32.7%    31.0%    32.9%    28.6%
2018-01-01      21    -0.3%     1.1%     0.0%     5.7%
2019-01-01      21    12.8%    12.3%    11.4%    13.0%
2020-01-01      22    18.0%    15.4%    13.3%    15.7%
2021-01-01      23    25.4%    27.8%    26.0%    25.0%
2022-01-01      23     0.2%     3.0%     6.5%     5.4%
2023-01-01      24    26.8%    24.0%    24.0%    21.1%
2024-01-01      26    17.9%    16.7%    17.9%    10.2%
2025-01-01      27     8.7%     8.5%     7.2%    11.3%
mean                  14.6%    14.4%    14.6%    14.0%
top quintile beat the median in 60% of periods, the index in 50%
```

Every 6 months (20 periods): top quintile beat the median in 45% and the index in 40% of periods; mean 14.3% vs 14.3% median vs 13.7% index.

**Reading:** no persistent edge in large caps; the score does not predict next-year returns there. Consistent with SPIVA India, where most active large-cap funds trail the index. Implication for the rules: in the core bucket, prefer a low-cost index fund unless a category's backtest shows an edge. Caveat: survivorship (closed/merged schemes are missing).
