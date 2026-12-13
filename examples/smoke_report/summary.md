# Concept-drift adaptation on KR/US equities — profile `smoke`

Metrics on the test period. IC/RankIC: daily cross-sectional correlation with the next-day return label (Ref($close,-2)/Ref($close,-1)-1); ICIR = mean/std. eAR/eARIR: annualised excess return (with cost) of a TopkDropout portfolio over the equal-weighted universe, and its information ratio. Bold = best method within each model. Values are mean ± std over seeds.

## KOSDAQ150

| Model | Method | IC | ICIR | RankIC | RankICIR | eAR | eARIR | seeds |
|---|---|---|---|---|---|---|---|---|
| GRU | RR | **0.0193** | **0.1369** | 0.0408 | 0.3001 | 0.0024 | 0.0293 | 1 |
| GRU | DDG-DA | 0.0186 | 0.1318 | 0.0410 | 0.3014 | -0.0200 | -0.2628 | 1 |
| GRU | IL | 0.0183 | 0.1115 | **0.0482** | **0.3457** | **0.1438** | **1.7746** | 1 |
| GRU | DoubleAdapt | 0.0143 | 0.0932 | 0.0449 | 0.3173 | 0.0924 | 1.1053 | 1 |
| GRU | MetaDA | 0.0162 | 0.1080 | 0.0426 | 0.3056 | 0.0954 | 1.1320 | 1 |

## SOX

| Model | Method | IC | ICIR | RankIC | RankICIR | eAR | eARIR | seeds |
|---|---|---|---|---|---|---|---|---|
| LSTM | RR | -0.0279 | -0.0924 | -0.0282 | -0.0939 | **-0.1136** | **-0.7447** | 1 |
| LSTM | DDG-DA | -0.0285 | -0.0935 | **-0.0280** | **-0.0924** | -0.3891 | -2.5356 | 1 |
| LSTM | IL | **-0.0278** | **-0.0921** | -0.0292 | -0.1019 | -0.1223 | -0.8193 | 1 |
| LSTM | DoubleAdapt | -0.0837 | -0.2976 | -0.0729 | -0.2758 | -0.3720 | -2.3091 | 1 |
| LSTM | MetaDA | -0.0894 | -0.3114 | -0.0764 | -0.2821 | -0.4789 | -2.9049 | 1 |
| GRU | RR | **0.0242** | **0.0843** | **0.0183** | **0.0678** | **-0.2476** | **-1.8100** | 1 |
| GRU | DDG-DA | 0.0218 | 0.0752 | 0.0181 | 0.0672 | -0.2749 | -2.0952 | 1 |
| GRU | IL | -0.0888 | -0.3012 | -0.0833 | -0.2910 | -0.6943 | -4.1793 | 1 |
| GRU | DoubleAdapt | -0.0826 | -0.2535 | -0.0604 | -0.2066 | -0.9178 | -5.7703 | 1 |
| GRU | MetaDA | -0.0842 | -0.2514 | -0.0633 | -0.2102 | -0.9696 | -6.0708 | 1 |
| Transformer | RR | **0.0508** | **0.2112** | 0.0594 | 0.2595 | 0.0537 | 0.4405 | 1 |
| Transformer | DDG-DA | 0.0499 | 0.2075 | **0.0598** | **0.2621** | **0.1003** | **0.8108** | 1 |
| Transformer | IL | -0.0938 | -0.2979 | -0.0713 | -0.2350 | -0.6494 | -4.5781 | 1 |
| Transformer | DoubleAdapt | -0.0621 | -0.2027 | -0.0428 | -0.1545 | -0.3279 | -2.1942 | 1 |
| Transformer | MetaDA | -0.0724 | -0.2308 | -0.0565 | -0.1998 | -0.4151 | -3.0741 | 1 |

## IC by market, model and method

![IC](fig_ic_by_market.png)

## Average rank across markets × models × metrics

![rank](fig_friedman_rank.png)

| Method | Avg. rank |
|---|---|
| RR | 1.92 |
| DDG-DA | 2.42 |
| IL | 3.25 |
| DoubleAdapt | 3.38 |
| MetaDA | 4.04 |

## Cumulative excess return (TopkDropout, with cost)

![cum](fig_cum_excess.png)

## IC pivot (market × model)

|                   |      RR |   DDG-DA |      IL |   DoubleAdapt |   MetaDA |
|:------------------|--------:|---------:|--------:|--------------:|---------:|
| KOSDAQ150 · GRU   |  0.0193 |   0.0186 |  0.0183 |        0.0143 |   0.0162 |
| SOX · LSTM        | -0.0279 |  -0.0285 | -0.0278 |       -0.0837 |  -0.0894 |
| SOX · GRU         |  0.0242 |   0.0218 | -0.0888 |       -0.0826 |  -0.0842 |
| SOX · Transformer |  0.0508 |   0.0499 | -0.0938 |       -0.0621 |  -0.0724 |

## Mean runtime per run (minutes)

|           |   RR |   DDG-DA |   IL |   DoubleAdapt |   MetaDA |
|:----------|-----:|---------:|-----:|--------------:|---------:|
| KOSDAQ150 |  4.8 |      4.1 |  1.6 |           3.4 |      5.7 |
| SOX       |  6.3 |      6.6 |  2   |           3.7 |      1.4 |
