"""MetaDA (Huang et al., 2024): meta-learning-based IL (DoubleAdapt) + dynamic adaptation with a
historical task selected by a task inference module.

Stages (Sec. 4.3):
  1. Theta^0: DoubleAdapt offline training on training tasks (only latest data, D_ada = D_tr).
     Re-used from the DoubleAdapt run of the same (market, model, seed) when available.
  2. Task inference module, with the forecaster frozen at Theta^0:
       sample embedding  s = f_e(f_da(X; theta_da^0); theta_f^0)                       (Eq. 17)
       task embedding    E = sum_i alpha_i (s_i V1 + eps),  alpha = softmax(tanh(s V2) v3)  (Eq. 4-5)
       inference         E_p^i = GRU([E^{i-L+1}, ..., E^i])                           (Eq. 6-8)
       triplet loss      max(||E_p - E^{i+1}|| - ||E_p - E_neg|| + gamma, 0)         (Eq. 18-19)
     Early stopping: IC of the full MetaDA adaptation on the validation tasks.
  3. Adaptation: h* = argmin_{h<i} ||E^h - E_p^i||  (Eq. 9); D^{h*} is added to the support set
     only when the match is reliable (kappa-th percentile rule, see note below).

Note on the reliability rule: the paper says D^{h*} is used "only if the similarity between E_p^i
and E^i_tr is in the kappa-th percentile" without further detail. We implement: d* = ||E^{h*}-E_p^i||
must be <= the kappa-th percentile of d* over the training tasks (so ~kappa% of matches are used).
"""
import logging
import time

import numpy as np
import torch
import torch.nn as nn

from .incremental import DoubleAdaptLearner, daily_ic

log = logging.getLogger("cdexp")


class TaskEmbedding(nn.Module):
    def __init__(self, q, p):
        super().__init__()
        self.V1 = nn.Linear(q, q, bias=True)   # bias == epsilon
        self.V2 = nn.Linear(q, p, bias=False)
        self.v3 = nn.Linear(p, 1, bias=False)

    def forward(self, S):  # S: (n_samples, q) of ONE task
        a = torch.softmax(self.v3(torch.tanh(self.V2(S))).squeeze(-1), 0)
        return self.V1((a[:, None] * S).sum(0))


class TaskInference(nn.Module):
    def __init__(self, q):
        super().__init__()
        self.gru = nn.GRU(q, q, num_layers=1, batch_first=True)
        self.out = nn.Linear(q, q)

    def forward(self, seq):  # (B, L, q)
        h, _ = self.gru(seq)
        return self.out(h[:, -1])


class MetaDALearner(DoubleAdaptLearner):
    name = "metada"

    def __init__(self, md, model_name, cfg, seed):
        super().__init__(md, model_name, cfg, seed)
        self.mc = cfg["methods"]["metada"]
        q = self.model.hidden_dim
        self.emb = TaskEmbedding(q, self.mc["attn_hidden"]).to(self.dev)
        self.tin = TaskInference(q).to(self.dev)
        self.L = self.mc["lookback"]
        self.use_hist = False
        self.E_all = None
        self.thr = np.inf
        self.selected = []

    # ---------------------------------------------------------------- embeddings
    @torch.no_grad()
    def _sample_embeddings(self):
        """Frozen encoder at Theta^0 applied to every task's support set (Eq. 17)."""
        self.model.eval()
        self.S = []
        for t in self.tasks:
            st, sn = t["sup"]
            if len(st) == 0:
                self.S.append(torch.zeros(1, self.model.hidden_dim, device=self.dev))
                continue
            outs = []
            for a, b in self._chunks(len(st)):
                X = self.md.features(st[a:b], sn[a:b])
                outs.append(self.model.encode(self.fda(X)))
            self.S.append(torch.cat(outs))
        # Standardise sample embeddings with statistics of the TRAINING tasks only. Raw hidden states
        # differ across tasks by ~0.1 in L2, far below the triplet margin gamma=1, which leaves the
        # triplet loss stuck at the margin; z-scoring puts task distances on the scale of gamma.
        tr = torch.cat([self.S[t["gidx"]] for t in self.train_tasks])
        mu, sd = tr.mean(0), tr.std(0) + 1e-6
        self.S = [(s - mu) / sd for s in self.S]

    def _task_embs(self, idx):
        return torch.stack([self.emb(self.S[i]) for i in idx])

    def _predict_emb(self, E, i):
        return self.tin(E[i - self.L + 1: i + 1].unsqueeze(0))[0]

    @torch.no_grad()
    def _refresh(self):
        self.emb.eval()
        self.tin.eval()
        self.E_all = self._task_embs(range(len(self.tasks)))
        # reliability threshold from the training tasks
        ds = []
        for t in self.train_tasks:
            i = t["gidx"]
            if i >= self.L - 1 and i >= 1:
                Ep = self._predict_emb(self.E_all, i)
                ds.append(torch.cdist(Ep[None], self.E_all[:i])[0].min().item())
        self.thr = float(np.percentile(ds, self.mc["kappa"])) if ds else np.inf

    # ---------------------------------------------------------------- support with D^{h*}
    def support(self, task):
        if not self.use_hist:
            return task["sup"]
        i = task["gidx"]
        if i < self.L - 1 or i < 1:
            return task["sup"]
        with torch.no_grad():
            Ep = self._predict_emb(self.E_all, i)
            d = torch.cdist(Ep[None], self.E_all[:i])[0]
            h = int(d.argmin())
            ok = d[h].item() <= self.thr
        if task["phase"] == "test":
            self.selected.append({"task_q": str(self.md.dates[task["q"]].date()),
                                  "h_star": str(self.md.dates[self.tasks[h]["q"]].date()),
                                  "dist": d[h].item(), "used": bool(ok)})
        if not ok:
            return task["sup"]
        st, sn = task["sup"]
        ht, hn = self.tasks[h]["sup"]
        return torch.cat([st, ht]), torch.cat([sn, hn])

    # ---------------------------------------------------------------- stage 2: train task inference
    def fit_task_inference(self, theta0):
        mc = self.mc
        self._sample_embeddings()
        params = list(self.emb.parameters()) + list(self.tin.parameters())
        opt = torch.optim.Adam(params, lr=mc["lr"])
        tr_idx = [t["gidx"] for t in self.train_tasks]
        anchors = [i for i in tr_idx if i >= self.L - 1 and (i + 1) in set(tr_idx)]
        best, best_st, stop, hist = -np.inf, None, 0, []
        pos = {g: j for j, g in enumerate(tr_idx)}
        t0 = time.time()
        for ep in range(mc["n_epochs"]):
            self.emb.train()
            self.tin.train()
            tot = 0.0
            for i in np.random.permutation(anchors):
                E = self._task_embs(tr_idx)                       # recomputed with current Pi_1
                Ep = self._predict_emb(E, pos[i])
                Et = E[pos[i + 1]]
                neg = torch.cat([E[:pos[i]], E[pos[i + 1] + 1:]])
                d_pos = torch.norm(Ep - Et)
                d_neg = torch.norm(Ep[None] - neg, dim=1)
                loss = torch.relu(d_pos - d_neg + mc["margin"]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += loss.item()
            # validation: full MetaDA adaptation from Theta^0 on the validation tasks
            self._refresh()
            self.set_state(theta0)
            self.use_hist = True
            ic = self.valid_score()
            self.set_state(theta0)
            hist.append({"epoch": ep, "triplet": tot / max(len(anchors), 1), "valid_ic": ic, "thr": self.thr})
            if ic > best:
                best, stop = ic, 0
                best_st = {k: v.detach().clone() for k, v in {**{"e." + a: b for a, b in self.emb.state_dict().items()},
                                                              **{"t." + a: b for a, b in self.tin.state_dict().items()}}.items()}
            else:
                stop += 1
            log.info(f"[metada] TIM epoch {ep} triplet {tot / max(len(anchors), 1):.4f} valid IC {ic:.4f} "
                     f"(best {best:.4f}) {time.time() - t0:.0f}s")
            if stop >= mc["early_stop"]:
                break
        if best_st is not None:
            self.emb.load_state_dict({k[2:]: v for k, v in best_st.items() if k.startswith("e.")})
            self.tin.load_state_dict({k[2:]: v for k, v in best_st.items() if k.startswith("t.")})
        self._refresh()
        return {"tim_hist": hist, "best_valid_ic": best, "threshold": self.thr}


def run_metada(md, model_name, cfg, seed, ckpt_dir=None, **_):
    lr = MetaDALearner(md, model_name, cfg, seed)
    info = {}
    da_ckpt = None
    if ckpt_dir is not None:
        da_ckpt = ckpt_dir.parent.parent / "doubleadapt" / ckpt_dir.name / "theta0.pt"
    if da_ckpt is not None and da_ckpt.exists():
        ck = torch.load(da_ckpt, map_location=md.device, weights_only=False)
        lr.set_state(ck["state"])
        info["theta0"] = {"source": str(da_ckpt), **ck["info"]}
        log.info(f"[metada] loaded Theta^0 from {da_ckpt}")
    else:
        info["theta0"] = lr.fit_offline()
    theta0 = lr.get_state()
    info["task_inference"] = lr.fit_task_inference(theta0)
    lr.set_state(theta0)
    lr.use_hist = True
    lr.selected = []
    t, n, s = lr.online()
    info["selection"] = lr.selected
    info["selection_rate"] = float(np.mean([x["used"] for x in lr.selected])) if lr.selected else 0.0
    return md.to_frame(t, n, s), info
