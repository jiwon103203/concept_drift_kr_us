"""RR: periodically rolling retrain (Qlib RollingGen ROLL_SD). Also the backbone of DDG-DA,
which only adds per-sample weights for the training window (`weights_fn`)."""
import logging

import pandas as pd
import torch

from ..models import build_model
from ..tasks import rolling_tasks
from ..trainer import fit_standard, predict, set_seed

log = logging.getLogger("cdexp")


def run_rolling(md, model_name, cfg, seed, mcfg, weights_fn=None, tag="rr"):
    tcfg = cfg["train"][model_name]
    gcfg = cfg["train"]
    tasks = rolling_tasks(md, mcfg["step"])
    preds, fit_logs, model = [], [], None
    warm = mcfg.get("warm_start", False)
    for task in tasks:
        first = model is None
        if first or not warm:
            set_seed(seed)
            model = build_model(model_name, cfg).to(md.device)
        tr = md.samples(*task["train"], need_label=True)
        va = md.samples(*task["valid"], need_label=True)
        w = weights_fn(task, tr) if weights_fn is not None else None
        spe, max_ep, es = None, None, None
        if warm and not first:  # fast profile: short warm-started update instead of a full retrain
            max_ep, es = mcfg.get("max_epochs"), mcfg.get("early_stop")
            if mcfg.get("resample_days"):
                n_days = task["train"][1] - task["train"][0] + 1
                k = int(len(tr[0]) * mcfg["resample_days"] / n_days)
                probs = w if w is not None else torch.ones(len(tr[0]), device=md.device)
                spe = (probs / probs.sum(), k)
        elif not warm:
            max_ep, es = mcfg.get("max_epochs"), mcfg.get("early_stop")
        info = fit_standard(model, md, tr, va, tcfg, gcfg, weights=w, max_epochs=max_ep,
                            early_stop=es, sample_per_epoch=spe,
                            tag=f"[{tag} task {task['k'] + 1}/{len(tasks)}]")
        fit_logs.append({**info, "k": task["k"], "test_start": str(md.dates[task["test"][0]].date())})
        te = md.samples(*task["test"], need_label=False)
        preds.append(md.to_frame(*te, predict(model, md, *te, gcfg.get("eval_batch_size", 8192))))
    return pd.concat(preds, ignore_index=True), {"fits": fit_logs, "n_tasks": len(tasks)}


def run_rr(md, model_name, cfg, seed, **_):
    return run_rolling(md, model_name, cfg, seed, cfg["methods"]["rr"], tag="rr")
