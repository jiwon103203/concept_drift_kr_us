"""Incremental-learning family: IL (naive), DoubleAdapt (= MetaIL in the MetaDA ablation).
MetaDA (metada.py) extends DoubleAdaptLearner.

Protocol (MetaDA Sec. 4 / DoubleAdapt):
  * data are cut into tasks every `step` (=15) trading days: support D_tr^i = latest labelled
    `step` days, query D_te^i = next `step` days.
  * offline: the model learns the training tasks epoch by epoch; after each epoch it is run on the
    validation tasks with the same online procedure, scored by daily IC, and the pre-validation
    parameters are restored; early stopping keeps the best epoch.
  * online: run sequentially through validation tasks, then test tasks; predictions on the query are
    recorded *before* the query labels are used for the online update.
"""
import copy
import logging
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..models import build_model
from ..tasks import incremental_tasks, materialise
from ..trainer import fit_standard, set_seed

log = logging.getLogger("cdexp")


def daily_ic(t, s, y):
    """Mean daily Pearson IC computed on device (t: day index, s: score, y: raw label)."""
    m = torch.isfinite(y) & torch.isfinite(s)
    t, s, y = t[m], s[m], y[m]
    if len(t) == 0:
        return float("nan")
    u, inv = torch.unique(t, return_inverse=True)
    cnt = torch.bincount(inv).float()
    ms = torch.zeros(len(u), device=s.device).index_add_(0, inv, s) / cnt
    my = torch.zeros(len(u), device=s.device).index_add_(0, inv, y) / cnt
    ds, dy = s - ms[inv], y - my[inv]
    cov = torch.zeros(len(u), device=s.device).index_add_(0, inv, ds * dy)
    vs = torch.zeros(len(u), device=s.device).index_add_(0, inv, ds * ds)
    vy = torch.zeros(len(u), device=s.device).index_add_(0, inv, dy * dy)
    ic = cov / (vs.sqrt() * vy.sqrt() + 1e-12)
    ok = cnt >= 3
    return ic[ok].mean().item()


# ============================================================================ adapters (DoubleAdapt)
class FeatureAdapter(nn.Module):
    """X~ = X + sum_i beta_i (X W_i + b_i), beta = softmax(cos(x, p_i)/tau), applied per time step."""

    def __init__(self, in_dim=6, num_head=8, temperature=10.0, zero_init=False):
        super().__init__()
        self.P = nn.Parameter(torch.empty(num_head, in_dim))
        nn.init.kaiming_uniform_(self.P, a=5 ** 0.5)
        self.heads = nn.ModuleList([nn.Linear(in_dim, in_dim) for _ in range(num_head)])
        if zero_init:
            for h in self.heads:
                nn.init.zeros_(h.weight)
                nn.init.zeros_(h.bias)
        self.tau = temperature

    def forward(self, x):  # (B, T, d)
        s = F.cosine_similarity(x.unsqueeze(-2), self.P, dim=-1)         # (B, T, H)
        s = torch.softmax(s / self.tau, -1)
        W = torch.stack([h.weight for h in self.heads])                    # (H, d, d)
        b = torch.stack([h.bias for h in self.heads])                      # (H, d)
        hx = torch.einsum("btd,hed->bthe", x, W) + b                        # (B, T, H, d)
        return x + (s.unsqueeze(-1) * hx).sum(-2)


class LabelAdapter(nn.Module):
    """Gamma~ = sum_i beta_i (h_i * Gamma + z_i); inverse maps predictions back (Eq. 10, 14)."""

    def __init__(self, x_dim=360, num_head=8, temperature=10.0, hid_dim=32):
        super().__init__()
        self.linear = nn.Linear(x_dim, hid_dim, bias=False)
        self.P = nn.Parameter(torch.empty(num_head, hid_dim))
        nn.init.kaiming_uniform_(self.P, a=5 ** 0.5)
        self.weight = nn.Parameter(torch.empty(1, num_head).uniform_(0.75, 1.25))
        self.bias = nn.Parameter(torch.ones(1, num_head) / 8)
        self.tau = temperature

    def gate(self, x):
        v = self.linear(x.reshape(len(x), -1))
        return torch.softmax(F.cosine_similarity(v.unsqueeze(1), self.P, dim=-1) / self.tau, -1)

    def forward(self, x, y):
        return ((self.weight * y[:, None] + self.bias) * self.gate(x)).sum(-1)

    def inverse(self, x, y):
        return (((y[:, None] - self.bias) / (self.weight + 1e-9)) * self.gate(x)).sum(-1)


def adam_step_like(params, grads, opt, src_params, lr):
    """One Adam step on `params` starting from a copy of `opt`'s state for `src_params`
    (what `higher.innerloop_ctx(model, opt)` does in DoubleAdapt), without second-order graph."""
    b1, b2 = opt.defaults["betas"]
    eps = opt.defaults["eps"]
    with torch.no_grad():
        for p, g, sp in zip(params, grads, src_params):
            if g is None:
                continue
            st = opt.state.get(sp, {})
            m = st.get("exp_avg")
            v = st.get("exp_avg_sq")
            step = float(st["step"]) if "step" in st else 0.0
            m = (b1 * m + (1 - b1) * g) if m is not None else (1 - b1) * g
            v = (b2 * v + (1 - b2) * g * g) if v is not None else (1 - b2) * g * g
            step += 1
            p -= lr * (m / (1 - b1 ** step)) / ((v / (1 - b2 ** step)).sqrt() + eps)


# ============================================================================ base learner
class IncrementalLearner:
    name = "il"

    def __init__(self, md, model_name, cfg, seed):
        self.md, self.cfg, self.seed, self.model_name = md, cfg, seed, model_name
        self.c = cfg["methods"]["incremental"]
        self.dev = md.device
        set_seed(seed)
        self.model = build_model(model_name, cfg).to(self.dev)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=self.c["lr"])
        tasks = [materialise(md, t) for t in incremental_tasks(md, self.c["step"])]
        self.tasks = tasks
        self.train_tasks = [t for t in tasks if t["phase"] == "train"]
        self.valid_tasks = [t for t in tasks if t["phase"] == "valid"]
        self.test_tasks = [t for t in tasks if t["phase"] == "test"]
        for i, t in enumerate(tasks):
            t["gidx"] = i
        # Task data are processed in chunks with gradient accumulation (identical to one full batch:
        # losses are sums / N); keeps GPU memory bounded, e.g. Transformer(FFN 2048) on S&P 500.
        cs = self.c.get("chunk_size")
        self.chunk = cs.get(model_name) if isinstance(cs, dict) else cs
        log.info(f"[{self.name}] tasks train/valid/test = {len(self.train_tasks)}/{len(self.valid_tasks)}/{len(self.test_tasks)}")
        if self.c.get("pretrain_init", False):
            tr = md.samples(*md.seg["train"])
            va = md.samples(md.seg["valid"][0], md.seg["test"][0] - md.label_gap)
            fit_standard(self.model, md, tr, va, cfg["train"][model_name], cfg["train"], tag=f"[{self.name} pretrain]")

    # ---- state handling (restore after validation runs)
    def modules(self):
        return {"model": self.model}

    def optimizers(self):
        return {"opt": self.opt}

    def get_state(self):
        return copy.deepcopy({**{k: m.state_dict() for k, m in self.modules().items()},
                              **{k: o.state_dict() for k, o in self.optimizers().items()}})

    def set_state(self, st):
        for k, m in self.modules().items():
            m.load_state_dict(st[k])
        for k, o in self.optimizers().items():
            o.load_state_dict(st[k])

    # ---- one task
    def support(self, task):
        return task["sup"]

    def _chunks(self, n):
        cs = int(self.chunk) if self.chunk else max(n, 1)
        return [(a, min(a + cs, n)) for a in range(0, n, cs)]

    def run_task(self, task, phase):
        md = self.md
        st, sn = self.support(task)
        self.model.train()
        N = len(st)
        if N:
            self.opt.zero_grad()
            for a, b in self._chunks(N):
                loss = F.mse_loss(self.model(md.features(st[a:b], sn[a:b])), md.labels(st[a:b], sn[a:b]),
                                  reduction="sum") / N
                loss.backward()
            self.opt.step()
        qt, qn = task["qry"]
        if phase == "train" or len(qt) == 0:  # naive IL never uses the query during offline training
            return torch.empty(0, device=self.dev)
        with torch.no_grad():
            self.model.eval()
            return torch.cat([self.model(md.features(qt[a:b], qn[a:b])) for a, b in self._chunks(len(qt))])

    def run_phase(self, tasks, phase, shuffle=False):
        order = np.random.permutation(len(tasks)) if shuffle else np.arange(len(tasks))
        outs = []
        for i in order:
            p = self.run_task(tasks[i], phase)
            if phase != "train":
                outs.append((tasks[i]["qry"][0], tasks[i]["qry"][1], p))
        if phase == "train":
            return None
        t = torch.cat([o[0] for o in outs])
        n = torch.cat([o[1] for o in outs])
        s = torch.cat([o[2] for o in outs])
        return t, n, s

    def valid_score(self):
        t, n, s = self.run_phase(self.valid_tasks, "valid")
        return daily_ic(t, s, self.md.labels(t, n, raw=True))

    # ---- offline training with early stopping on validation IC
    def fit_offline(self):
        best, best_state, stop, hist = -np.inf, self.get_state(), 0, []
        t0 = time.time()
        for ep in range(self.c["n_epochs"]):
            self.run_phase(self.train_tasks, "train", shuffle=True)
            st = self.get_state()
            ic = self.valid_score()
            self.set_state(st)
            hist.append(ic)
            if ic > best:
                best, best_state, stop = ic, st, 0
            else:
                stop += 1
            log.info(f"[{self.name}] epoch {ep} valid IC {ic:.4f} (best {best:.4f}) {time.time() - t0:.0f}s")
            if stop >= self.c["early_stop"]:
                break
        self.set_state(best_state)
        return {"valid_ic_hist": hist, "best_valid_ic": best}

    def online(self):
        self.run_phase(self.valid_tasks, "online")
        return self.run_phase(self.test_tasks, "online")

    def run(self):
        info = self.fit_offline()
        t, n, s = self.online()
        return self.md.to_frame(t, n, s), info


# ============================================================================ DoubleAdapt / MetaIL
class DoubleAdaptLearner(IncrementalLearner):
    name = "doubleadapt"

    def __init__(self, md, model_name, cfg, seed):
        super().__init__(md, model_name, cfg, seed)
        c = self.c
        self.fda = FeatureAdapter(6, c["num_head"], c["temperature"], c.get("adapter_zero_init", False)).to(self.dev)
        self.fla = LabelAdapter(360, c["num_head"], c["temperature"], c["label_adapter_hidden"]).to(self.dev)
        self.opt_ad = torch.optim.Adam(list(self.fda.parameters()) + list(self.fla.parameters()), lr=c["lr_adapter"])
        self.fast = copy.deepcopy(self.model)

    def modules(self):
        return {"model": self.model, "fda": self.fda, "fla": self.fla}

    def optimizers(self):
        return {"opt": self.opt, "opt_ad": self.opt_ad}

    def run_task(self, task, phase):
        md, c = self.md, self.c
        st, sn = self.support(task)
        qt, qn = task["qry"]
        if len(qt) == 0:
            return torch.empty(0, device=self.dev)
        Ns, Nq = len(st), len(qt)
        # ---- inner step (model adaptation on adapted latest data), first-order
        self.fast.load_state_dict(self.model.state_dict())
        self.fast.train()
        if Ns:
            params = list(self.fast.parameters())
            grads = [None] * len(params)
            for a, b in self._chunks(Ns):
                Xs, ys = md.features(st[a:b], sn[a:b]), md.labels(st[a:b], sn[a:b])
                with torch.no_grad():
                    Xs_a, ys_a = self.fda(Xs), self.fla(Xs, ys)
                loss_in = F.mse_loss(self.fast(Xs_a), ys_a, reduction="sum") / Ns
                g = torch.autograd.grad(loss_in, params, allow_unused=True)
                grads = [gi if acc is None else (acc if gi is None else acc + gi) for acc, gi in zip(grads, g)]
            adam_step_like(params, grads, self.opt, list(self.model.parameters()), c["lr"])
        # ---- predict the query (Eq. 14) and, once its labels arrive, the outer/online update (Eq. 15-16)
        mask = task["qry_has_label"] if phase == "train" else task["qry_known"]
        n_mask = int(mask.sum())
        self.opt.zero_grad()
        self.opt_ad.zero_grad()
        self.fast.zero_grad()
        outs = []
        for a, b in self._chunks(Nq):
            Xq, m = md.features(qt[a:b], qn[a:b]), mask[a:b]
            if n_mask and bool(m.any()):
                pred = self.fla.inverse(Xq, self.fast(self.fda(Xq)))
                yq = md.labels(qt[a:b], qn[a:b])
                (F.mse_loss(pred[m], yq[m], reduction="sum") / n_mask).backward()
                outs.append(pred.detach())
            else:
                with torch.no_grad():
                    outs.append(self.fla.inverse(Xq, self.fast(self.fda(Xq))))
        if n_mask:
            for a, b in self._chunks(Ns):  # R_la (Eq. 16) on the support set
                Xs, ys = md.features(st[a:b], sn[a:b]), md.labels(st[a:b], sn[a:b])
                (c["reg_label"] * F.mse_loss(self.fla(Xs, ys), ys, reduction="sum") / Ns).backward()
            for p, fp in zip(self.model.parameters(), self.fast.parameters()):
                p.grad = None if fp.grad is None else fp.grad.clone()
            self.opt.step()
            self.opt_ad.step()
        return torch.cat(outs)


def run_il(md, model_name, cfg, seed, **_):
    return IncrementalLearner(md, model_name, cfg, seed).run()


def run_doubleadapt(md, model_name, cfg, seed, ckpt_dir=None, **_):
    lr = DoubleAdaptLearner(md, model_name, cfg, seed)
    info = lr.fit_offline()
    if ckpt_dir is not None:  # Theta^0 shared with MetaDA (MetaIL == DoubleAdapt)
        torch.save({"state": lr.get_state(), "info": info}, ckpt_dir / "theta0.pt")
    t, n, s = lr.online()
    return md.to_frame(t, n, s), info
