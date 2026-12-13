"""Task (rolling / incremental) generation on the trading calendar.

Label timing: label(t) needs close(t+2). A model used for test day s (scores computed after the
close of s) may only learn from samples with date <= s - label_gap (gap = 2). Every task below
respects this.
"""
import torch


def rolling_tasks(md, step):
    """Qlib RollingGen(step, rtype=ROLL_SD): train and valid windows slide together by `step`."""
    tr0, tr1 = md.seg["train"]
    va0, _ = md.seg["valid"]
    te0, te1 = md.seg["test"]
    gap = md.label_gap
    tasks, k = [], 0
    while te0 + k * step <= te1:
        s = te0 + k * step
        tasks.append({
            "k": k,
            "train": (tr0 + k * step, tr1 + k * step),
            "valid": (va0 + k * step, s - gap),
            "test": (s, min(s + step - 1, te1)),
        })
        k += 1
    return tasks


def incremental_tasks(md, step):
    """Meta-learning tasks T_i = {D_tr^i (support), D_te^i (query)} aligned so that a query starts at
    the first test day. support_i = the `step` days ending at q_i - gap (labels known at q_i)."""
    tr0, tr1 = md.seg["train"]
    va0, va1 = md.seg["valid"]
    te0, te1 = md.seg["test"]
    gap = md.label_gap
    first_q = te0 - ((te0 - (tr0 + step + gap - 1)) // step) * step
    tasks = []
    q = first_q
    while q <= te1:
        qe = min(q + step - 1, te1)
        sup = (q - step - gap + 1, q - gap)
        if q >= te0:
            phase = "test"
        elif q >= va0 and qe < te0:
            phase = "valid"
        elif qe <= tr1:
            phase = "train"
        else:
            phase = None  # straddles train/valid boundary -> unused
        if phase is not None and sup[0] >= tr0:
            tasks.append({"q": q, "support": sup, "query": (q, qe), "phase": phase,
                          "known_until": q + step - gap})  # query labels known before next adaptation
        q += step
    return tasks


def materialise(md, task):
    """Attach sample indices (on device) to an incremental task."""
    st, sn = md.samples(*task["support"], need_label=True)
    qt, qn = md.samples(*task["query"], need_label=False)
    task["sup"] = (st, sn)
    task["qry"] = (qt, qn)
    y = md.labels(qt, qn)
    task["qry_has_label"] = torch.isfinite(y)
    task["qry_known"] = task["qry_has_label"] & (qt <= task["known_until"])
    return task
