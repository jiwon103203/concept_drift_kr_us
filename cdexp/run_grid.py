"""Run the full grid (markets x models x methods x seeds) as subprocesses, resumable.

  python -m cdexp.run_grid --config configs/paper.yaml                    # everything, 1 job
  python -m cdexp.run_grid --config configs/paper.yaml --gpus 0,1 --jobs-per-gpu 3
  python -m cdexp.run_grid --markets sox,ndx100 --models gru --methods rr,metada --seeds 0

Finished runs (metrics.json present) are skipped. MetaDA jobs wait for the DoubleAdapt run of the
same (market, model, seed) so that they can reuse its Theta^0 (MetaIL == DoubleAdapt).
"""
import argparse
import itertools
import os
import subprocess
import sys
import time
from pathlib import Path

from .run import ROOT, load_config, out_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "paper.yaml"))
    ap.add_argument("--markets", default="all")
    ap.add_argument("--models", default="all")
    ap.add_argument("--methods", default="all")
    ap.add_argument("--seeds", default="all")
    ap.add_argument("--gpus", default="", help="comma list of GPU ids; empty -> CPU")
    ap.add_argument("--jobs-per-gpu", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=1, help="parallel jobs when running on CPU")
    ap.add_argument("--results", default=None)
    ap.add_argument("--set", action="append", default=[])
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)
    pick = lambda arg, full: full if arg == "all" else arg.split(",")
    markets = pick(a.markets, cfg["markets"])
    models = pick(a.models, cfg["model_names"])
    methods = pick(a.methods, cfg["method_names"])
    seeds = [int(s) for s in pick(a.seeds, [str(s) for s in cfg["seeds"]])]

    jobs = []
    for seed, market, model, method in itertools.product(seeds, markets, models, methods):
        od = out_dir(cfg, market, model, method, seed, a.results)
        if (od / "metrics.json").exists():
            continue
        dep = out_dir(cfg, market, model, "doubleadapt", seed, a.results) if method == "metada" and "doubleadapt" in methods else None
        jobs.append({"args": [market, model, method, seed], "od": od, "dep": dep})
    print(f"{len(jobs)} runs to do", flush=True)

    gpus = [g for g in a.gpus.split(",") if g != ""]
    slots = [(g, j) for g in gpus for j in range(a.jobs_per_gpu)] if gpus else [(None, j) for j in range(a.jobs)]
    running = {}
    logdir = (Path(a.results) if a.results else ROOT / "results") / cfg["profile"] / "_grid_logs"
    logdir.mkdir(parents=True, exist_ok=True)
    pending = list(jobs)
    while pending or running:
        for slot in slots:
            if slot in running:
                p, job = running[slot]
                if p.poll() is not None:
                    print(f"[done rc={p.returncode}] {job['args']}", flush=True)
                    del running[slot]
        free = [s for s in slots if s not in running]
        for slot in free:
            ready = [j for j in pending if j["dep"] is None or (j["dep"] / "metrics.json").exists()
                     or not any(x["od"] == j["dep"] for x in pending + [r[1] for r in running.values()])]
            if not ready:
                break
            job = ready[0]
            pending.remove(job)
            market, model, method, seed = job["args"]
            cmd = [sys.executable, "-m", "cdexp.run", "--config", a.config, "--market", market, "--model", model,
                   "--method", method, "--seed", str(seed)]
            env = dict(os.environ)
            if slot[0] is not None:
                env["CUDA_VISIBLE_DEVICES"] = slot[0]
                cmd += ["--device", "cuda"]
            else:
                cmd += ["--device", "cpu"]
                env.setdefault("OMP_NUM_THREADS", str(max(1, (os.cpu_count() or 4) // max(a.jobs, 1))))
            if a.results:
                cmd += ["--results", a.results]
            for s in a.set:
                cmd += ["--set", s]
            lf = open(logdir / f"{market}_{model}_{method}_seed{seed}.log", "w")
            running[slot] = (subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT), job)
            print(f"[start slot={slot}] {job['args']}", flush=True)
        time.sleep(2)


if __name__ == "__main__":
    main()
