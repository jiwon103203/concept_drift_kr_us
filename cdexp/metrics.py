"""Signal metrics (IC, ICIR, RankIC, RankICIR) and a TopkDropout portfolio backtest.

IC is the daily cross-sectional Pearson correlation between score and the raw label
(Ref($close,-2)/Ref($close,-1)-1); RankIC uses Spearman. ICIR = mean/std (not annualised),
as in Qlib and both papers.

Backtest (Qlib TopkDropoutStrategy logic, simplified to equal weights):
  - the score of day t is known after the close of t; positions are traded at close of t+1,
    so the holding return is exactly label(t) (close t+1 -> close t+2).
  - each day: rank held names and the best non-held names, sell the n_drop worst held names
    that fall in the bottom n_drop of the combined list, buy the best non-held names.
  - cost: open_cost on bought weight, close_cost on sold weight.
  - benchmark: equal-weighted universe (mean label of all stocks that day).
  Excess return metrics use Qlib's risk_analysis "sum" mode (annualised = mean*252).
"""
import numpy as np
import pandas as pd


def ic_metrics(df: pd.DataFrame, min_names=3):
    d = df.dropna(subset=["score", "label"])
    g = d.groupby("date")
    cnt = g.size()
    keep = cnt[cnt >= min_names].index
    d = d[d["date"].isin(keep)]
    g = d.groupby("date")
    ic = g.apply(lambda x: x["score"].corr(x["label"]), include_groups=False)
    ric = g.apply(lambda x: x["score"].rank().corr(x["label"].rank()), include_groups=False)
    ic, ric = ic.dropna(), ric.dropna()
    return {
        "IC": float(ic.mean()), "ICIR": float(ic.mean() / ic.std()),
        "RankIC": float(ric.mean()), "RankICIR": float(ric.mean() / ric.std()),
        "n_days": int(len(ic)),
    }, ic, ric


def topk_dropout_backtest(df: pd.DataFrame, topk: int, n_drop: int, open_cost=0.0005, close_cost=0.0015):
    df = df.sort_values("date")
    hold: list = []
    rows = []
    for date, x in df.groupby("date", sort=True):
        score = x.set_index("code")["score"].dropna()
        lab = x.set_index("code")["label"]
        bench = lab.mean()
        if score.empty or not np.isfinite(bench):
            continue
        last = score.reindex(hold).sort_values(ascending=False, na_position="last").index
        cand = score[~score.index.isin(last)].sort_values(ascending=False).index
        today = cand[: max(n_drop + topk - len(last), 0)]
        comb = score.reindex(last.union(pd.Index(today))).sort_values(ascending=False, na_position="last").index
        bottom = comb[-n_drop:] if n_drop > 0 else pd.Index([])
        sell = last[last.isin(bottom)]
        buy = today[: len(sell) + topk - len(last)]
        new_hold = [h for h in last if h not in set(sell)] + list(buy)
        k = max(len(new_hold), 1)
        cost = (len(buy) / k) * open_cost + (len(sell) / max(len(hold), 1)) * close_cost if hold else open_cost
        r = lab.reindex(new_hold).fillna(0.0).mean() if new_hold else 0.0
        rows.append((date, r, cost, bench, (len(buy) + len(sell)) / (2 * k)))
        hold = new_hold
    bt = pd.DataFrame(rows, columns=["date", "ret", "cost", "bench", "turnover"]).set_index("date")
    bt["excess_wo_cost"] = bt["ret"] - bt["bench"]
    bt["excess"] = bt["ret"] - bt["cost"] - bt["bench"]
    return bt


def risk(r: pd.Series, N=252):
    r = r.dropna()
    cum = r.cumsum()
    return {"ann_ret": float(r.mean() * N), "ir": float(r.mean() / r.std() * np.sqrt(N)) if r.std() > 0 else np.nan,
            "mdd": float((cum - cum.cummax()).min())}


def all_metrics(pred: pd.DataFrame, n_universe: int, bcfg: dict):
    m, ic, ric = ic_metrics(pred)
    topk = max(1, int(round(n_universe * bcfg["topk_ratio"])))
    n_drop = max(1, int(round(topk * bcfg["n_drop_ratio"])))
    bt = topk_dropout_backtest(pred, topk, n_drop, bcfg["open_cost"], bcfg["close_cost"])
    ex = risk(bt["excess"])
    ex0 = risk(bt["excess_wo_cost"])
    pr = risk(bt["ret"] - bt["cost"])
    m.update({
        "eAR": ex["ann_ret"], "eARIR": ex["ir"], "eMDD": ex["mdd"],
        "eAR_wo_cost": ex0["ann_ret"], "eARIR_wo_cost": ex0["ir"],
        "AR": pr["ann_ret"], "Sharpe": pr["ir"], "bench_AR": risk(bt["bench"])["ann_ret"],
        "turnover": float(bt["turnover"].mean()), "topk": topk, "n_drop": n_drop,
    })
    daily = pd.DataFrame({"IC": ic, "RankIC": ric}).join(bt, how="outer")
    return m, daily
