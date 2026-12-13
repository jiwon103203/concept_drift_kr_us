"""DDG-DA (Li et al., AAAI 2022), following Qlib's reference implementation
(qlib/contrib/meta/data_selection/{dataset,model,net}.py and examples/benchmarks_dynamic/DDG-DA):

1. Proxy data: top-k (30) features by LightGBM split importance, cross-sectionally z-scored.
2. Internal data: the whole period is cut into `step`-day segments; a linear (OLS) proxy is fit on
   each segment and its daily Spearman IC on every day forms `data_ic_df` (days x segments).
3. Meta task (every `step` days): meta input `time_perf` = last hist_step_n*step rows of the IC
   matrix (overlap with each segment's own period masked, row-demeaned, NaN->max), the expanding
   proxy training set and the next `step` days as test set.
4. Meta model (TimeWeightMeta): per segment, linear(hist_step_n -> 1) on the 30 step-averaged IC
   rows, centred, *k, weight = exp(tanh(.)*log(clip_weight)). The weighted closed-form ridge proxy
   is evaluated with an IC loss on the meta test set (bi-level, differentiable).
5. Final forecasting tasks = RR tasks; the meta model gives segment weights for each task's train
   window, used as sample weights of the forecaster's MSE loss (Qlib TimeReweighter).
"""
import logging

import numpy as np
import torch
import torch.nn as nn

from ..trainer import set_seed
from .rr import run_rolling

log = logging.getLogger("cdexp")


class TimeWeightMeta(nn.Module):
    def __init__(self, hist_step_n, step, clip_weight=2.0, clip_method="tanh"):
        super().__init__()
        self.H, self.step = hist_step_n, step
        self.linear = nn.Linear(hist_step_n, 1)
        self.k = nn.Parameter(torch.tensor([8.0]))
        self.clip_weight, self.clip_method = clip_weight, clip_method
        self.linear.weight.data = 1.0 / hist_step_n + self.linear.weight.data * 0.01
        self.linear.bias.data.fill_(0.0)

    def forward(self, time_perf):  # (H*step, n_seg)
        tp = time_perf.reshape(self.H, time_perf.shape[0] // self.H, -1).mean(1)  # (H, n_seg)
        preds = self.linear(tp.T).squeeze(-1)
        preds = (preds - preds.mean()) * self.k
        if self.clip_method == "tanh":
            return torch.exp(torch.tanh(preds) * np.log(self.clip_weight))
        return torch.exp(preds).clamp(1.0 / self.clip_weight, self.clip_weight)


def ic_loss(pred, y, day_ptr, skip_size):
    """Qlib ICLoss: -mean daily Pearson IC, skipping days with < skip_size samples."""
    ics = []
    for a, b in zip(day_ptr[:-1], day_ptr[1:]):
        if b - a < skip_size:
            continue
        p, t = pred[a:b], y[a:b]
        if p.std() < 1e-7 or t.std() < 1e-7:
            continue
        ics.append(torch.dot((p - p.mean()) / p.std(), (t - t.mean()) / t.std()) / (b - a))
    if not ics:
        return None
    return -torch.stack(ics).mean()


class DDGDA:
    def __init__(self, md, cfg, seed):
        self.md, self.cfg, self.c = md, cfg, cfg["methods"]["ddgda"]
        self.step, self.H, self.gap = self.c["step"], self.c["hist_step_n"], md.label_gap
        self.dev = md.device
        self.d0, self.d1 = md.seg["train"][0], md.seg["test"][1]
        self.D = self.d1 - self.d0 + 1
        self.skip = int(min(self.c["ic_skip_size"], max(3, md.n_stocks_median() // 2)))
        set_seed(self.c.get("seed", 43))
        self._proxy_data()
        self._internal_data()
        self._train_meta()

    # ------------------------------------------------------------------ 1. proxy data
    def _select_features(self):
        import lightgbm as lgb
        md, c = self.md, self.c
        g = torch.Generator().manual_seed(0)

        def mat(seg, k):
            t, n = md.samples(*md.seg[seg], need_label=True)
            if len(t) > k:
                s = torch.randperm(len(t), generator=g)[:k].to(self.dev)
                t, n = t[s], n[s]
            X = torch.cat([md.features(t[i:i + 65536], n[i:i + 65536]).reshape(-1, 360)
                           for i in range(0, len(t), 65536)])
            return X.cpu().numpy(), md.labels(t, n).cpu().numpy()

        Xtr, ytr = mat("train", c["lgb_fit_samples"])
        Xva, yva = mat("valid", c["lgb_fit_samples"] // 3)
        params = dict(objective="regression", colsample_bytree=0.8879, learning_rate=0.2, subsample=0.8789,
                      subsample_freq=1, lambda_l1=205.6999, lambda_l2=580.9768, max_depth=8, num_leaves=210,
                      num_threads=max(1, (__import__("os").cpu_count() or 4)), verbose=-1, seed=0)
        bst = lgb.train(params, lgb.Dataset(Xtr, ytr), num_boost_round=1000, valid_sets=[lgb.Dataset(Xva, yva)],
                        callbacks=[lgb.early_stopping(50, verbose=False)])
        imp = bst.feature_importance("split")
        cols = np.argsort(-imp)[: c["proxy_topk_features"]]
        log.info(f"[ddgda] proxy features (flat idx = step*6+field): {sorted(cols.tolist())}")
        return torch.as_tensor(np.sort(cols), device=self.dev)

    def _proxy_data(self):
        md = self.md
        cols = self._select_features()
        t, n = md.samples(self.d0, self.d1, need_label=True)    # sorted by t
        X = torch.cat([md.features(t[i:i + 65536], n[i:i + 65536]).reshape(-1, 360)[:, cols]
                       for i in range(0, len(t), 65536)])
        day = t - self.d0
        cnt = torch.bincount(day, minlength=self.D).float()
        s1 = torch.zeros(self.D, X.shape[1], device=self.dev).index_add_(0, day, X)
        s2 = torch.zeros(self.D, X.shape[1], device=self.dev).index_add_(0, day, X * X)
        mean = s1 / cnt.clamp(min=1)[:, None]
        var = (s2 - cnt[:, None] * mean ** 2) / (cnt - 1).clamp(min=1)[:, None]
        X = (X - mean[day]) / var.clamp(min=0).sqrt()[day]
        self.X = torch.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        self.y = md.labels(t, n)
        self.day = day
        self.day_ptr = torch.cat([torch.zeros(1, device=self.dev), torch.cumsum(cnt, 0)]).long().cpu().numpy()
        k = self.X.shape[1]
        G = torch.zeros(self.D, k, k, device=self.dev)
        b = torch.zeros(self.D, k, device=self.dev)
        for i in range(0, len(day), 65536):
            x, d = self.X[i:i + 65536], day[i:i + 65536]
            G.index_add_(0, d, x[:, :, None] * x[:, None, :])
            b.index_add_(0, d, x * self.y[i:i + 65536, None])
        self.Gc = torch.cat([torch.zeros(1, k, k, device=self.dev), torch.cumsum(G, 0)])   # prefix sums
        self.bc = torch.cat([torch.zeros(1, k, device=self.dev), torch.cumsum(b, 0)])

    def _gram(self, a, b):  # local day range [a, b] inclusive
        return self.Gc[b + 1] - self.Gc[a], self.bc[b + 1] - self.bc[a]

    # ------------------------------------------------------------------ 2. internal data (IC matrix)
    def _internal_data(self):
        st = self.step
        self.seg_start = np.arange(0, self.D, st)
        self.seg_end = np.minimum(self.seg_start + st - 1, self.D - 1)
        k = self.X.shape[1]
        thetas = []
        for a, b in zip(self.seg_start, self.seg_end):
            G, bb = self._gram(a, b)
            thetas.append(torch.linalg.lstsq(G + 1e-6 * torch.eye(k, device=self.dev), bb[:, None]).solution[:, 0])
        Theta = torch.stack(thetas, 1)  # (k, n_seg)
        ic = torch.full((self.D, Theta.shape[1]), float("nan"), device=self.dev)
        for d in range(self.D):
            a, b = self.day_ptr[d], self.day_ptr[d + 1]
            if b - a < 3:
                continue
            P = self.X[a:b] @ Theta
            rp = P.argsort(0).argsort(0).float()
            rp = (rp - rp.mean(0)) / (rp.std(0) + 1e-12)
            yy = self.y[a:b]                                   # CSRank label == average ranks
            yy = (yy - yy.mean()) / (yy.std() + 1e-12)
            ic[d] = (rp * yy[:, None]).sum(0) / (b - a - 1)
        self.ic = ic
        log.info(f"[ddgda] internal IC matrix {tuple(ic.shape)}")

    def time_perf(self, e):
        """Meta input for a task whose last usable (train/valid) day is local index e."""
        L = self.H * self.step
        if e - L + 1 < 0:
            return None, None
        cols = np.nonzero(self.seg_end <= e)[0]
        tp = self.ic[e - L + 1: e + 1][:, cols].clone()
        rows = torch.arange(e - L + 1, e + 1, device=self.dev)
        for j, c in enumerate(cols):  # mask overlap: rows in [start, end + trunc_days - 1]
            m = (rows >= self.seg_start[c]) & (rows <= self.seg_end[c] + self.gap - 1)
            tp[m, j] = float("nan")
        tp = tp - torch.nanmean(tp, dim=1, keepdim=True)
        tp = torch.where(torch.isnan(tp), torch.nan_to_num(tp, nan=-1e9).max(), tp)
        return torch.nan_to_num(tp, nan=0.0), cols

    # ------------------------------------------------------------------ 3-4. meta tasks + meta model
    def _meta_tasks(self, before_local):
        """Tasks whose test window ends before `before_local` (no leakage into the final test)."""
        te0 = self.md.seg["test"][0] - self.d0
        out = []
        q = te0 - self.step
        while True:
            e = q - self.gap
            if e - self.H * self.step + 1 < 0:
                break
            qe = q + self.step - 1
            if qe < before_local:
                tp, cols = self.time_perf(e)
                # expanding train set [0, e]; samples of the trailing partial segment -> last column
                Gs, bs = [], []
                for j, c in enumerate(cols):
                    a, b = self.seg_start[c], self.seg_end[c]
                    if j == len(cols) - 1:
                        b = e
                    G, bb = self._gram(a, b)
                    Gs.append(G)
                    bs.append(bb)
                a, b = self.day_ptr[q], self.day_ptr[min(qe, self.D - 1) + 1]
                ptr = self.day_ptr[q: min(qe, self.D - 1) + 2] - a
                out.append(dict(tp=tp, G=torch.stack(Gs), b=torch.stack(bs), Xte=self.X[a:b], yte=self.y[a:b],
                                ptr=ptr, q=q))
            q -= self.step
        return out[::-1]

    def _proxy_pred(self, w, task):
        k = task["G"].shape[1]
        A = (w[:, None, None] * task["G"]).sum(0) + (self.c["alpha"] + 1e-6) * torch.eye(k, device=self.dev)
        bb = (w[:, None] * task["b"]).sum(0)
        theta = torch.linalg.solve(A, bb)
        return task["Xte"] @ theta

    def _train_meta(self):
        tasks = self._meta_tasks(before_local=self.md.seg["test"][0] - self.d0)
        log.info(f"[ddgda] meta-train tasks: {len(tasks)}")
        self.net = TimeWeightMeta(self.H, self.step, self.c["clip_weight"], self.c["clip_method"]).to(self.dev)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.c["lr"])
        self.meta_log = []
        for ep in range(self.c["max_epoch"]):
            tot, n_ok = 0.0, 0
            for task in tasks:
                w = self.net(task["tp"])
                loss = ic_loss(self._proxy_pred(w, task), task["yte"], task["ptr"], self.skip)
                if loss is None:
                    continue
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item()
                n_ok += 1
            with torch.no_grad():  # reference: unweighted proxy
                base = [ic_loss(self._proxy_pred(torch.ones(t["G"].shape[0], device=self.dev), t), t["yte"], t["ptr"], self.skip)
                        for t in tasks] if ep == 0 else None
            if base is not None:
                base = [x.item() for x in base if x is not None]
                self.meta_log.append({"epoch": -1, "ic": -float(np.mean(base))})
            self.meta_log.append({"epoch": ep, "ic": -tot / max(n_ok, 1)})
            log.info(f"[ddgda] meta epoch {ep} proxy IC {-tot / max(n_ok, 1):.4f}")

    # ------------------------------------------------------------------ 5. weights for final tasks
    @torch.no_grad()
    def weights_fn(self, task, train_sel):
        e = task["valid"][1] - self.d0
        tp, cols = self.time_perf(e)
        t = train_sel[0]
        w_s = torch.ones(len(t), device=self.dev)
        if tp is None:
            return w_s
        wseg = self.net(tp)
        local = (t - self.d0).cpu().numpy()
        seg_idx = np.searchsorted(self.seg_start, local, side="right") - 1
        col_of = -np.ones(len(self.seg_start), dtype=np.int64)
        col_of[cols] = np.arange(len(cols))
        c = col_of[np.clip(seg_idx, 0, len(self.seg_start) - 1)]
        ok = (c >= 0) & (local >= 0)
        cc = torch.as_tensor(c[ok], device=self.dev)
        idx = torch.as_tensor(np.nonzero(ok)[0], device=self.dev)
        w_s[idx] = wseg[cc]
        return w_s


def run_ddgda(md, model_name, cfg, seed, **_):
    dd = DDGDA(md, cfg, seed)
    mcfg = dict(cfg["methods"]["rr"])
    mcfg["step"] = cfg["methods"]["ddgda"]["step"]
    pred, info = run_rolling(md, model_name, cfg, seed, mcfg, weights_fn=dd.weights_fn, tag="ddgda")
    info["meta_log"] = dd.meta_log
    return pred, info
