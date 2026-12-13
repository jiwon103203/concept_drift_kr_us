"""Aggregate results into tables and figures.

  python -m cdexp.report --profile paper            # reads results/paper/**/metrics.json
  -> report/<profile>/summary.md, all_metrics.csv, fig_*.png
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METHOD_ORDER = ["rr", "ddgda", "il", "doubleadapt", "metada"]
METHOD_LABEL = {"rr": "RR", "ddgda": "DDG-DA", "il": "IL", "doubleadapt": "DoubleAdapt", "metada": "MetaDA"}
MODEL_ORDER = ["lstm", "gru", "transformer"]
MODEL_LABEL = {"lstm": "LSTM", "gru": "GRU", "transformer": "Transformer"}
MARKET_ORDER = ["kospi200", "kosdaq150", "sp500", "ndx100", "sox"]
MARKET_LABEL = {"kospi200": "KOSPI200", "kosdaq150": "KOSDAQ150", "sp500": "S&P500", "ndx100": "Nasdaq-100", "sox": "SOX"}
TABLE_COLS = ["IC", "ICIR", "RankIC", "RankICIR", "eAR", "eARIR"]
# categorical slots of the validated reference palette (fixed order, never cycled)
SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def load(profile, results_root=None):
    root = Path(results_root) if results_root else ROOT / "results"
    rows, daily = [], {}
    for f in sorted((root / profile).glob("*/*/*/seed*/metrics.json")):
        m = json.loads(f.read_text())
        rows.append(m)
        d = pd.read_csv(f.parent / "daily.csv", index_col=0, parse_dates=True)
        daily[(m["market"], m["model"], m["method"], m["seed"])] = d
    return pd.DataFrame(rows), daily


def _order(df):
    for col, order in (("market", MARKET_ORDER), ("model", MODEL_ORDER), ("method", METHOD_ORDER)):
        df[col] = pd.Categorical(df[col], [o for o in order if o in set(df[col])], ordered=True)
    return df.sort_values(["market", "model", "method"])


def market_table(df, market):
    d = df[df["market"] == market]
    g = d.groupby(["model", "method"], observed=True)[TABLE_COLS]
    mean, std, n = g.mean(), g.std(), g.size()
    lines = ["| Model | Method | " + " | ".join(TABLE_COLS) + " | seeds |", "|" + "---|" * (len(TABLE_COLS) + 3)]
    for model in [m for m in MODEL_ORDER if m in mean.index.get_level_values(0)]:
        block = mean.loc[model]
        best = {c: block[c].idxmax() for c in TABLE_COLS}
        for method in block.index:
            cells = []
            for c in TABLE_COLS:
                v = mean.loc[(model, method), c]
                s = std.loc[(model, method), c]
                txt = f"{v:.4f}" + (f" ± {s:.4f}" if n.loc[(model, method)] > 1 and np.isfinite(s) else "")
                cells.append(f"**{txt}**" if method == best[c] else txt)
            lines.append(f"| {MODEL_LABEL[model]} | {METHOD_LABEL[method]} | " + " | ".join(cells) + f" | {n.loc[(model, method)]} |")
    return "\n".join(lines)


def friedman_ranks(df):
    """Average rank of each method over (market, model, metric) blocks, like MetaDA Fig. 3."""
    mean = df.groupby(["market", "model", "method"], observed=True)[TABLE_COLS].mean().reset_index()
    ranks = []
    k_all = mean["method"].nunique()
    for (mk, mo), blk in mean.groupby(["market", "model"], observed=True):
        if blk["method"].nunique() < max(k_all, 2):  # Friedman needs complete blocks
            continue
        for c in TABLE_COLS:
            r = blk.set_index("method")[c].rank(ascending=False)
            ranks.append(r)
    if not ranks:
        return None
    R = pd.concat(ranks, axis=1)
    k, nblocks = R.shape
    avg = R.mean(axis=1)
    # Nemenyi critical difference (alpha=0.10) for k methods
    q10 = {2: 1.645, 3: 2.052, 4: 2.291, 5: 2.459, 6: 2.589}.get(k, 2.7)
    cd = q10 * np.sqrt(k * (k + 1) / (6 * nblocks))
    return avg.reindex([m for m in METHOD_ORDER if m in avg.index]), cd, nblocks


# ---------------------------------------------------------------------------------------- figures
def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=9)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def fig_ic_bars(df, out):
    import matplotlib.pyplot as plt
    markets = [m for m in MARKET_ORDER if m in set(df["market"])]
    models = [m for m in MODEL_ORDER if m in set(df["model"])]
    methods = [m for m in METHOD_ORDER if m in set(df["method"])]
    mean = df.groupby(["market", "model", "method"], observed=True)["IC"].mean()
    fig, axes = plt.subplots(1, len(markets), figsize=(3.2 * len(markets), 3.4), sharey=True, squeeze=False)
    w = 0.8 / len(models)
    for ax, mk in zip(axes[0], markets):
        for j, mo in enumerate(models):
            vals = [mean.get((mk, mo, me), np.nan) for me in methods]
            ax.bar(np.arange(len(methods)) + (j - (len(models) - 1) / 2) * w, vals, width=w * 0.9,
                   color=SLOTS[MODEL_ORDER.index(mo)], label=MODEL_LABEL[mo], edgecolor="white", linewidth=1)
        ax.axhline(0, color=TEXT2, linewidth=0.8)
        ax.set_xticks(range(len(methods)), [METHOD_LABEL[m] for m in methods], rotation=35, ha="right")
        ax.set_title(MARKET_LABEL.get(mk, mk), fontsize=10, color=TEXT)
        _style(ax)
    axes[0][0].set_ylabel("IC (mean over seeds)", color=TEXT2, fontsize=9)
    axes[0][-1].legend(frameon=False, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_cum_excess(df, daily, out):
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    markets = [m for m in MARKET_ORDER if m in set(df["market"])]
    models = [m for m in MODEL_ORDER if m in set(df["model"])]
    methods = [m for m in METHOD_ORDER if m in set(df["method"])]
    color = {me: SLOTS[METHOD_ORDER.index(me)] for me in methods}  # colour follows the method
    fig, axes = plt.subplots(len(markets), len(models), figsize=(4.0 * len(models), 2.6 * len(markets) + 0.5),
                             squeeze=False)
    for i, mk in enumerate(markets):
        for j, mo in enumerate(models):
            ax = axes[i][j]
            drawn = False
            for me in methods:
                ser = [d["excess"] for (a, b, c, s), d in daily.items() if (a, b, c) == (mk, mo, me) and "excess" in d]
                if not ser:
                    continue
                cum = pd.concat(ser, axis=1).mean(axis=1).fillna(0).cumsum()
                ax.plot(cum.index, cum.values, color=color[me], linewidth=1.6)
                drawn = True
            ax.set_title(f"{MARKET_LABEL.get(mk, mk)} · {MODEL_LABEL[mo]}", fontsize=9, color=TEXT)
            if not drawn:
                ax.set_axis_off()
                ax.text(0.5, 0.5, "no runs yet", ha="center", va="center", fontsize=8, color=TEXT2,
                        transform=ax.transAxes)
                continue
            ax.axhline(0, color=TEXT2, linewidth=0.8)
            loc = mdates.AutoDateLocator(minticks=3, maxticks=6)
            ax.xaxis.set_major_locator(loc)
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
            _style(ax)
    handles = [Line2D([0], [0], color=color[me], linewidth=2, label=METHOD_LABEL[me]) for me in methods]
    fig.legend(handles=handles, loc="upper center", ncol=len(methods), frameon=False, fontsize=9)
    fig.supylabel("Cumulative excess return vs. equal-weight universe (with cost, sum)", fontsize=9, color=TEXT2)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.45 / fig.get_figheight()))
    fig.savefig(out, dpi=160)
    plt.close(fig)


def fig_ranks(avg, cd, nblocks, out):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 0.45 * len(avg) + 1.2))
    y = np.arange(len(avg))[::-1]
    ax.hlines(y, avg.values - cd / 2, avg.values + cd / 2, color=SLOTS[0], linewidth=2)
    ax.plot(avg.values, y, "o", color=SLOTS[0], markersize=8)
    for yy, v in zip(y, avg.values):
        ax.text(v, yy + 0.22, f"{v:.2f}", ha="center", fontsize=8, color=TEXT)
    ax.set_yticks(y, [METHOD_LABEL[m] for m in avg.index])
    ax.set_xlabel(f"Average rank (lower is better) · bars = Nemenyi CD/2 at 90% · {nblocks} blocks",
                  fontsize=8, color=TEXT2)
    _style(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(out, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", default="paper")
    ap.add_argument("--results", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    df, daily = load(a.profile, a.results)
    if df.empty:
        raise SystemExit("no results found")
    df = _order(df)
    out = Path(a.out) if a.out else ROOT / "report" / a.profile
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "all_metrics.csv", index=False)

    md = [f"# Concept-drift adaptation on KR/US equities — profile `{a.profile}`", "",
          "Metrics on the test period. IC/RankIC: daily cross-sectional correlation with the next-day return "
          "label (Ref($close,-2)/Ref($close,-1)-1); ICIR = mean/std. eAR/eARIR: annualised excess return "
          "(with cost) of a TopkDropout portfolio over the equal-weighted universe, and its information ratio. "
          "Bold = best method within each model. Values are mean ± std over seeds.", ""]
    for mk in [m for m in MARKET_ORDER if m in set(df["market"])]:
        md += [f"## {MARKET_LABEL.get(mk, mk)}", "", market_table(df, mk), ""]
    fig_ic_bars(df, out / "fig_ic_by_market.png")
    md += ["## IC by market, model and method", "", "![IC](fig_ic_by_market.png)", ""]
    fr = friedman_ranks(df)
    if fr is not None:
        avg, cd, nb = fr
        fig_ranks(avg, cd, nb, out / "fig_friedman_rank.png")
        md += ["## Average rank across markets × models × metrics", "", "![rank](fig_friedman_rank.png)", "",
               "| Method | Avg. rank |", "|---|---|"] + [f"| {METHOD_LABEL[m]} | {v:.2f} |" for m, v in avg.items()] + [""]
    fig_cum_excess(df, daily, out / "fig_cum_excess.png")
    md += ["## Cumulative excess return (TopkDropout, with cost)", "", "![cum](fig_cum_excess.png)", ""]
    piv = df.groupby(["market", "model", "method"], observed=True)["IC"].mean().unstack("method").round(4)
    piv.columns = [METHOD_LABEL[c] for c in piv.columns]
    piv.index = [f"{MARKET_LABEL.get(a, a)} · {MODEL_LABEL[b]}" for a, b in piv.index]
    md += ["## IC pivot (market × model)", "", piv.to_markdown(), ""]
    rt = (df.groupby(["market", "method"], observed=True)["runtime_sec"].mean().unstack("method") / 60).round(1)
    rt.columns = [METHOD_LABEL[c] for c in rt.columns]
    rt.index = [MARKET_LABEL.get(a, a) for a in rt.index]
    md += ["## Mean runtime per run (minutes)", "", rt.to_markdown(), ""]
    (out / "summary.md").write_text("\n".join(md))
    print(f"report written to {out / 'summary.md'}")


if __name__ == "__main__":
    main()
