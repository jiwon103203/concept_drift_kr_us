"""Standard supervised training identical in spirit to Qlib's pytorch_{lstm,gru,transformer}.fit:
shuffle samples, MSE loss (optionally sample-weighted, as Qlib's reweighter-aware TS models),
grad-value clipping 3.0, Adam, early stopping on validation loss, restore best parameters."""
import copy
import logging
import time

import numpy as np
import torch

log = logging.getLogger("cdexp")


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, md, t, n, batch_size=8192):
    model.eval()
    out = []
    for i in range(0, len(t), batch_size):
        out.append(model(md.features(t[i:i + batch_size], n[i:i + batch_size])))
    return torch.cat(out) if out else torch.empty(0, device=md.device)


@torch.no_grad()
def eval_loss(model, md, t, n, batch_size=8192):
    if len(t) == 0:
        return float("nan")
    p = predict(model, md, t, n, batch_size)
    y = md.labels(t, n)
    return torch.mean((p - y) ** 2).item()


def fit_standard(model, md, train_sel, valid_sel, tcfg, gcfg, weights=None, max_epochs=None,
                 early_stop=None, sample_per_epoch=None, tag=""):
    """train_sel/valid_sel: (t, n) LongTensors. weights: per-train-sample weights or None.
    sample_per_epoch: optional (probabilities, k) to draw k samples per epoch (resampling variant)."""
    t_tr, n_tr = train_sel
    t_va, n_va = valid_sel
    bs = tcfg["batch_size"]
    n_epochs = max_epochs or tcfg["n_epochs"]
    patience = early_stop if early_stop is not None else tcfg["early_stop"]
    opt = torch.optim.Adam(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg.get("weight_decay", 0.0))
    y_tr = md.labels(t_tr, n_tr)
    w_tr = weights if weights is not None else None
    best, best_state, stop, best_ep = float("inf"), copy.deepcopy(model.state_dict()), 0, -1
    t0 = time.time()
    for ep in range(n_epochs):
        model.train()
        if sample_per_epoch is not None:
            probs, k = sample_per_epoch
            perm = torch.multinomial(probs, k, replacement=True)
        else:
            perm = torch.randperm(len(t_tr), device=t_tr.device)
        tot = 0.0
        for i in range(0, len(perm), bs):
            b = perm[i:i + bs]
            if len(b) < 2:
                continue
            pred = model(md.features(t_tr[b], n_tr[b]))
            err = (pred - y_tr[b]) ** 2
            loss = torch.mean(err * w_tr[b]) if (w_tr is not None and sample_per_epoch is None) else torch.mean(err)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_value_(model.parameters(), gcfg.get("grad_clip_value", 3.0))
            opt.step()
            tot += loss.item() * len(b)
        vl = eval_loss(model, md, t_va, n_va, gcfg.get("eval_batch_size", 8192)) if len(t_va) else tot / max(len(perm), 1)
        if vl < best:
            best, best_state, stop, best_ep = vl, copy.deepcopy(model.state_dict()), 0, ep
        else:
            stop += 1
        log.debug(f"{tag} ep{ep} train {tot / max(len(perm), 1):.4f} valid {vl:.4f}")
        if stop >= patience:
            break
    model.load_state_dict(best_state)
    log.info(f"{tag} fit done: best_ep={best_ep} valid_loss={best:.4f} epochs={ep + 1} {time.time() - t0:.0f}s")
    return {"best_epoch": best_ep, "valid_loss": best, "epochs": ep + 1}
