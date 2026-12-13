"""Run one experiment: market x model x method x seed.

  python -m cdexp.run --config configs/paper.yaml --market sox --model gru --method metada --seed 0
  python -m cdexp.run ... --set methods.rr.step=40 --set train.gru.n_epochs=50   # overrides

Outputs -> results/<profile>/<market>/<model>/<method>/seed<seed>/
  pred.parquet (date, code, score, label) | metrics.json | daily.csv | info.json | run.log
"""
import argparse
import json
import logging
import sys
import time
from pathlib import Path

import torch
import yaml

from .dataset import MarketData
from .metrics import all_metrics
from .methods.ddgda import run_ddgda
from .methods.incremental import run_doubleadapt, run_il
from .methods.metada import run_metada
from .methods.rr import run_rr
from .trainer import set_seed

ROOT = Path(__file__).resolve().parents[1]
METHODS = {"rr": run_rr, "ddgda": run_ddgda, "il": run_il, "doubleadapt": run_doubleadapt, "metada": run_metada}


def _merge(base, upd):
    for k, v in upd.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _merge(base[k], v)
        else:
            base[k] = v
    return base


def load_config(path, overrides=()):
    """YAML config; a `base: other.yaml` key deep-merges this file on top of another one."""
    path = Path(path)
    cfg = yaml.safe_load(path.read_text())
    if "base" in cfg:
        cfg = _merge(load_config(path.parent / cfg.pop("base")), cfg)
    for ov in overrides:
        key, val = ov.split("=", 1)
        d = cfg
        ks = key.split(".")
        for k in ks[:-1]:
            d = d.setdefault(k, {})
        d[ks[-1]] = yaml.safe_load(val)
    return cfg


def out_dir(cfg, market, model, method, seed, results_root=None):
    root = Path(results_root) if results_root else ROOT / "results"
    return root / cfg["profile"] / market / model / method / f"seed{seed}"


def setup_logging(path=None, level=logging.INFO):
    log = logging.getLogger("cdexp")
    log.setLevel(level)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
    h = logging.StreamHandler(sys.stdout)
    h.setFormatter(fmt)
    log.addHandler(h)
    if path is not None:
        fh = logging.FileHandler(path, mode="w")
        fh.setFormatter(fmt)
        log.addHandler(fh)
    return log


def run_one(cfg, market, model, method, seed, device, results_root=None, force=False):
    od = out_dir(cfg, market, model, method, seed, results_root)
    if (od / "metrics.json").exists() and not force:
        print(f"skip (done): {od}")
        return json.loads((od / "metrics.json").read_text())
    od.mkdir(parents=True, exist_ok=True)
    log = setup_logging(od / "run.log")
    log.info(f"=== {market} / {model} / {method} / seed {seed} / profile {cfg['profile']} / device {device}")
    t0 = time.time()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    set_seed(seed)
    md = MarketData(market, cfg, device=device, root=ROOT)
    log.info(f"panel: {len(md.dates)} days x {len(md.codes)} stocks; segments {md.seg}")
    set_seed(seed)
    pred, info = METHODS[method](md, model, cfg, seed, ckpt_dir=od)
    pred = pred.sort_values(["date", "code"]).reset_index(drop=True)
    metrics, daily = all_metrics(pred, len(md.codes), cfg["backtest"])
    metrics.update({"market": market, "model": model, "method": method, "seed": seed,
                    "profile": cfg["profile"], "runtime_sec": time.time() - t0, "n_stocks": len(md.codes)})
    pred.to_parquet(od / "pred.parquet", index=False)
    daily.to_csv(od / "daily.csv")
    (od / "info.json").write_text(json.dumps(info, indent=1, default=str))
    (od / "metrics.json").write_text(json.dumps(metrics, indent=1))
    log.info("metrics: " + ", ".join(f"{k}={v:.4f}" for k, v in metrics.items() if isinstance(v, float)))
    return metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "paper.yaml"))
    ap.add_argument("--market", required=True)
    ap.add_argument("--model", required=True, choices=["lstm", "gru", "transformer"])
    ap.add_argument("--method", required=True, choices=list(METHODS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--results", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--set", action="append", default=[], help="config override, e.g. methods.rr.step=40")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    run_one(cfg, a.market, a.model, a.method, a.seed, a.device, a.results, a.force)


if __name__ == "__main__":
    main()
