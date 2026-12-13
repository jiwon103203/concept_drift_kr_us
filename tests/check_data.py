"""Sanity checks: Alpha360 gather vs. a direct pandas computation, label timing, task gaps."""
import sys
import numpy as np, pandas as pd, torch
from cdexp.run import load_config, ROOT
from cdexp.dataset import MarketData, FIELDS
from cdexp.tasks import rolling_tasks, incremental_tasks

market = sys.argv[1] if len(sys.argv) > 1 else "kosdaq150"
cfg = load_config(ROOT / "configs" / "smoke.yaml")
md = MarketData(market, cfg, device="cpu", root=ROOT)
print("panel", md.P.shape, "dates", md.dates[0].date(), "->", md.dates[-1].date())
print("segments", {k: (str(md.dates[a].date()), str(md.dates[b].date())) for k, (a, b) in md.seg.items()})
print("stocks/day (median)", md.n_stocks_median())

# 1) Alpha360 raw features vs direct computation for random samples
rng = np.random.default_rng(0)
t, n = md.samples(*md.seg["train"], need_label=True)
idx = rng.choice(len(t), 50, replace=False)
X = md.raw_features(t[idx], n[idx]).numpy()
P = md.P.numpy()
for j, (ti, ni) in enumerate(zip(t[idx].numpy(), n[idx].numpy())):
    win = P[ti - 59: ti + 1, ni, :]
    ref = np.concatenate([win[:, :5] / P[ti, ni, 0], win[:, 5:6] / (P[ti, ni, 5] + 1e-12)], axis=1)
    assert np.allclose(np.nan_to_num(ref, nan=-9), np.nan_to_num(X[j], nan=-9), rtol=1e-5), j
print("alpha360 gather OK")
Xn = md.features(t[idx], n[idx])
assert torch.isfinite(Xn).all() and Xn.abs().max() <= 3
print("normalised features finite, clipped to [-3,3] OK")

# 2) label = close[t+2]/close[t+1]-1
c = P[..., 0]
ti, ni = t[idx[0]].item(), n[idx[0]].item()
assert np.isclose(md.y_raw[ti, ni], c[ti + 2, ni] / c[ti + 1, ni] - 1)
r = pd.DataFrame(md.y_norm).iloc[ti].dropna()
assert abs(r.mean() - 3.46 / (2 * len(r))) < 1e-4 and r.max() <= 1.73 + 1e-6  # Qlib pct-rank: mean = 3.46/(2n)
print("label timing + CSRankNorm OK")

# 3) no look-ahead in tasks
gap = md.label_gap
for tk in rolling_tasks(md, 20):
    assert tk["valid"][1] <= tk["test"][0] - gap and tk["train"][1] < tk["valid"][0]
for tk in incremental_tasks(md, 15):
    assert tk["support"][1] <= tk["query"][0] - gap
    assert tk["known_until"] <= tk["query"][0] + 15 - gap
ph = pd.Series([tk["phase"] for tk in incremental_tasks(md, 15)]).value_counts().to_dict()
print("rolling/incremental task gaps OK; incremental phases", ph, "; rolling tasks", len(rolling_tasks(md, 20)))
print("label NaN share in test:", float(np.isnan(md.y_raw[md.seg['test'][0]:md.seg['test'][1]+1][md.valid[md.seg['test'][0]:md.seg['test'][1]+1]]).mean()))
