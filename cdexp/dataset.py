"""Market panel, Qlib-style Alpha360 features and labels.

Alpha360 (Qlib):  for lag k = 59..0
    Ref($close,k)/$close, Ref($open,k)/$close, Ref($high,k)/$close,
    Ref($low,k)/$close,   Ref($vwap,k)/$close, Ref($volume,k)/($volume+1e-12)
  -> reshaped to (60 time steps, 6 fields) exactly like Qlib's LSTM/GRU/Transformer do.
Label (Qlib default): Ref($close,-2)/Ref($close,-1) - 1
Processors: RobustZScoreNorm(clip_outlier) + Fillna on features (fit on train segment),
            CSRankNorm on training labels. Raw labels are kept for evaluation.

Features are gathered lazily on the compute device from a (T, N, 6) price tensor, so memory
stays small even for S&P 500.
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

FIELDS = ["close", "open", "high", "low", "vwap", "volume"]
WIN = 60


def _load_raw(data_dir: Path, market: str):
    uni = pd.read_csv(data_dir / "universe" / f"{market}.csv", dtype=str)
    frames = {}
    for code in uni["code"]:
        f = data_dir / "raw" / market / f"{code}.csv"
        if not f.exists():
            continue
        df = pd.read_csv(f, parse_dates=["date"]).set_index("date").sort_index()
        df = df[~df.index.duplicated(keep="last")]
        df["vwap"] = (df["high"] + df["low"] + df["close"]) / 3.0  # VWAP proxy (no traded value in sources)
        frames[code] = df[FIELDS]
    return frames


def _calendar(frames, start, min_frac):
    cnt = pd.concat([df["close"].notna().rename(c) for c, df in frames.items()], axis=1).sum(axis=1)
    cnt = cnt[cnt.index >= pd.Timestamp(start)].sort_index()
    local = cnt.rolling(21, center=True, min_periods=1).max()
    return cnt.index[(cnt >= min_frac * local) & (cnt > 0)]


class MarketData:
    """Holds the panel of one market and serves features / labels as tensors."""

    def __init__(self, market: str, cfg: dict, device="cpu", root: Path = None, cache=True):
        self.market = market
        self.cfg = cfg
        self.device = torch.device(device)
        dcfg = cfg["data"]
        root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
        data_dir = (root / dcfg["data_dir"]) if not Path(dcfg["data_dir"]).is_absolute() else Path(dcfg["data_dir"])
        # cache key includes the settings that shape the panel; delete data/cache after re-downloading prices
        tag = f"{dcfg['feature_start']}_{dcfg.get('calendar_min_frac', 0.5)}".replace("-", "")
        cache_f = data_dir / "cache" / f"{market}_{tag}_panel.npz"
        if cache and cache_f.exists():
            z = np.load(cache_f, allow_pickle=True)
            dates, codes, P = pd.DatetimeIndex(z["dates"]), list(z["codes"]), z["P"]
        else:
            frames = _load_raw(data_dir, market)
            dates = _calendar(frames, dcfg["feature_start"], dcfg.get("calendar_min_frac", 0.5))
            codes = sorted(frames)
            P = np.full((len(dates), len(codes), len(FIELDS)), np.nan, dtype=np.float32)
            for j, c in enumerate(codes):
                P[:, j, :] = frames[c].reindex(dates).values.astype(np.float32)
            if cache:
                cache_f.parent.mkdir(parents=True, exist_ok=True)
                tmp = cache_f.with_name(f"{cache_f.stem}.{os.getpid()}.tmp.npz")  # atomic: parallel grid jobs
                np.savez_compressed(tmp, dates=dates.values, codes=np.array(codes, dtype=object), P=P)
                os.replace(tmp, cache_f)
        self.dates, self.codes = dates, codes
        T, N, _ = P.shape
        close, vol = P[..., 0], P[..., 5]
        self.valid = np.isfinite(close) & (close > 0) & np.isfinite(vol) & (vol > 0)
        P[~self.valid] = np.nan
        # ---- labels
        y = np.full((T, N), np.nan, dtype=np.float32)
        with np.errstate(invalid="ignore", divide="ignore"):
            y[:-2] = close[2:] / close[1:-1] - 1.0
        self.y_raw = y
        self.y_norm = self._cs_norm(y, dcfg.get("label_norm", "csrank"))
        # ---- segments (inclusive calendar indices); test end must have a realised label
        self.seg = {}
        for k in ("train", "valid", "test"):
            a, b = dcfg[k]
            i0 = int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp(a)), side="left"))
            i1 = int(np.searchsorted(dates.values, np.datetime64(pd.Timestamp(b)), side="right")) - 1
            self.seg[k] = (i0, i1)
        self.last_label_idx = T - 3
        self.seg["test"] = (self.seg["test"][0], min(self.seg["test"][1], self.last_label_idx))
        assert self.seg["train"][0] >= WIN - 1, "feature_start must leave >= 59 trading days before train start"
        self.label_gap = int(dcfg.get("label_gap", 2))
        # ---- tensors on device
        self.P = torch.from_numpy(P).to(self.device)
        self.valid_t = torch.from_numpy(self.valid).to(self.device)
        self.y_raw_t = torch.from_numpy(self.y_raw).to(self.device)
        self.y_norm_t = torch.from_numpy(self.y_norm).to(self.device)
        self.offsets = torch.arange(-(WIN - 1), 1, device=self.device)
        self._fit_norm(int(dcfg.get("norm_fit_samples", 500000)))

    # ------------------------------------------------------------------ processors
    @staticmethod
    def _cs_norm(y, how):
        df = pd.DataFrame(y)
        if how == "csrank":  # Qlib CSRankNorm
            out = (df.rank(axis=1, pct=True) - 0.5) * 3.46
        elif how == "cszscore":
            out = df.sub(df.mean(axis=1), axis=0).div(df.std(axis=1) + 1e-12, axis=0)
        elif how == "none":
            out = df
        else:
            raise ValueError(how)
        return out.values.astype(np.float32)

    def raw_features(self, t, n):
        win = t[:, None] + self.offsets[None, :]                         # (B, 60)
        X = self.P[win, n[:, None], :]                                    # (B, 60, 6)
        base = self.P[t, n]                                               # (B, 6)
        denom = torch.cat([base[:, :1].expand(-1, 5), base[:, 5:6] + 1e-12], dim=1)
        return X / denom[:, None, :]

    def _fit_norm(self, n_fit):
        g = torch.Generator().manual_seed(0)
        t, n = self.samples(*self.seg["train"], need_label=False)
        if len(t) > n_fit:
            sel = torch.randperm(len(t), generator=g)[:n_fit].to(self.device)
            t, n = t[sel], n[sel]
        feats = []
        for i in range(0, len(t), 65536):
            feats.append(self.raw_features(t[i:i + 65536], n[i:i + 65536]).reshape(-1, WIN * 6).cpu().numpy())
        X = np.concatenate(feats)
        med = np.nanmedian(X, axis=0)
        mad = np.nanmedian(np.abs(X - med), axis=0)
        std = (mad + 1e-12) * 1.4826                                     # Qlib RobustZScoreNorm
        self.feat_med = torch.from_numpy(np.nan_to_num(med).reshape(WIN, 6).astype(np.float32)).to(self.device)
        self.feat_std = torch.from_numpy(np.nan_to_num(std, nan=1.0).reshape(WIN, 6).astype(np.float32)).to(self.device)

    # ------------------------------------------------------------------ public API
    def features(self, t, n):
        """Normalised Alpha360 tensor of shape (B, 60, 6)."""
        X = (self.raw_features(t, n) - self.feat_med) / self.feat_std
        return torch.nan_to_num(X.clamp(-3, 3), nan=0.0)

    def samples(self, i0, i1, need_label=True):
        """All (t, n) with calendar index in [i0, i1] that traded; optionally with a finite label."""
        i0, i1 = max(int(i0), WIN - 1), min(int(i1), len(self.dates) - 1)
        if i1 < i0:
            e = torch.empty(0, dtype=torch.long, device=self.device)
            return e, e
        m = self.valid_t[i0:i1 + 1]
        if need_label:
            m = m & torch.isfinite(self.y_norm_t[i0:i1 + 1])
        t, n = torch.nonzero(m, as_tuple=True)
        return t + i0, n

    def labels(self, t, n, raw=False):
        return (self.y_raw_t if raw else self.y_norm_t)[t, n]

    def n_stocks_median(self):
        a, b = self.seg["train"][0], self.seg["test"][1]
        return int(np.median(self.valid[a:b + 1].sum(axis=1)))

    def to_frame(self, t, n, score):
        t = t.cpu().numpy() if torch.is_tensor(t) else t
        n = n.cpu().numpy() if torch.is_tensor(n) else n
        score = score.cpu().numpy() if torch.is_tensor(score) else score
        return pd.DataFrame({
            "date": self.dates[t], "code": np.asarray(self.codes, dtype=object)[n],
            "score": score.astype(np.float32), "label": self.y_raw[t, n],
        })
