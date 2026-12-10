"""Milestone 1: popularity and ALS on both Yambda-50M tasks, tuned on validation, scored once on test.

Resumable: every (task, model, stage, config, seed) writes reports/m1/<task>/<key>.json and the per-user
metric arrays to artifacts/m1/<task>/<key>.npz; a key that already exists is skipped.
Run with --quick to smoke-test on a small user sample (results go to reports/m1_quick/).
"""

from __future__ import annotations

import argparse
import gc
import itertools
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from encore.data import TASKS, task_events, targets_by_user, temporal_split  # noqa: E402
from encore.metrics import coverage, hit_matrix, paired_bootstrap, per_user, summarize  # noqa: E402
from encore.models import ALS, PersonalPopularity, Popularity  # noqa: E402

K = 100
KS = (10, 100)
TUNE_METRIC = "ndcg@100"  # Yambda tunes on NDCG@100
POP_WINDOWS = [0, 0.5, 1, 2, 3, 6, 12, 24, 72, 168, 720]  # Yambda stops at 24 h; repeat behaviour may want longer
ALS_GRID = {"factors": [64, 128, 256], "regularization": [0.01], "alpha": [3.0, 10.0, 30.0]}  # smoke run: reg made no difference, alpha/factors wanted more
ALS_ITERS = 15
SEEDS = [0, 1, 2, 3, 4]


def rss_gb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def log(*a):
    print(time.strftime("%H:%M:%S"), f"[maxrss {rss_gb():.2f} GB]", *a, flush=True)


class Runner:
    def __init__(self, quick: bool, tag: str = "m1"):
        self.quick = quick
        tag = f"{tag}_quick" if quick else tag
        self.rep = ROOT / "reports" / tag
        self.art = ROOT / "artifacts" / tag
        self._splits: dict = {}

    def split(self, task: str, stage: str):
        key = (task, stage)
        if key not in self._splits:
            self._splits.clear()
            gc.collect()
            ev = task_events(task)
            if self.quick:  # 500 users, deterministic
                users = ev.select("uid").unique().sort("uid").collect()["uid"].to_numpy()
                keep = np.random.default_rng(0).choice(users, size=min(500, len(users)), replace=False)
                ev = ev.filter(pl.col("uid").is_in(keep.tolist()))
            s = temporal_split(ev, stage)
            tg = targets_by_user(s.eval)
            uids = np.sort(s.train["uid"].unique().to_numpy())
            self._splits[key] = (s, tg, uids)
            log(f"split {task}/{stage}: train {s.train.height:,} events, eval {s.eval.height:,} events, "
                f"{len(tg):,} eval users")
        return self._splits[key]

    def evaluate(self, task, stage, name, make_model):
        """Fit on the stage's train window, score on its eval window. Cached by name."""
        out = self.rep / task / f"{name}.json"
        if out.exists():
            return json.loads(out.read_text())
        s, tg, uids = self.split(task, stage)
        t0 = time.time()
        model = make_model().fit(s.train)
        t_fit = time.time() - t0
        ranked = model.rank(uids, K)
        hits, n_t = hit_matrix(ranked, uids, tg)
        pu = per_user(hits, n_t, KS)
        res = {"task": task, "stage": stage, "name": name, "fit_seconds": round(t_fit, 1),
               "n_eval_users": len(tg), "n_items_rankable": int(model.n_items),
               "metrics": summarize(pu) | {k: {"mean": v} for k, v in coverage(ranked, model.n_items, KS).items()}}
        out.parent.mkdir(parents=True, exist_ok=True)
        (self.art / task).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.art / task / f"{name}.npz", uids=np.array(sorted(tg)), **pu)
        np.savez_compressed(self.art / task / f"{name}_ranked.npz", uids=uids, ranked=ranked.astype(np.int64))
        out.write_text(json.dumps(res, indent=2))
        log(f"{task}/{name}: {TUNE_METRIC}={res['metrics'][TUNE_METRIC]['mean']:.4f} "
            f"ndcg@10={res['metrics']['ndcg@10']['mean']:.4f} fit {t_fit:.0f}s")
        del model, ranked, hits
        gc.collect()
        return res

    def best(self, results: list[dict]) -> dict:
        return max(results, key=lambda r: r["metrics"][TUNE_METRIC]["mean"])

    def run(self, tasks):
        for task in tasks:
            # --- popularity: tune decay window on val, then test
            val = [self.evaluate(task, "val", f"val_pop_w{w}", lambda w=w: Popularity(w)) for w in POP_WINDOWS]
            w = float(self.best(val)["name"].split("_w")[1])
            self.evaluate(task, "test", "test_pop", lambda: Popularity(w))

            # --- personal popularity (repeat what the user played most), same window grid
            val = [self.evaluate(task, "val", f"val_ppop_w{w}", lambda w=w: PersonalPopularity(w)) for w in POP_WINDOWS]
            wp = float(self.best(val)["name"].split("_w")[1])
            self.evaluate(task, "test", "test_ppop", lambda: PersonalPopularity(wp))

            # --- ALS: small grid on val (seed 0), then 5 seeds on test with the best config
            cfgs = [dict(zip(ALS_GRID, v)) for v in itertools.product(*ALS_GRID.values())]
            val = []
            for c in cfgs:
                tag = f"f{c['factors']}_r{c['regularization']}_a{c['alpha']}"
                val.append(self.evaluate(task, "val", f"val_als_{tag}",
                                         lambda c=c: ALS(iterations=ALS_ITERS, seed=0, **c)) | {"cfg": c})
            c = self.best(val)["cfg"]
            for seed in SEEDS:
                self.evaluate(task, "test", f"test_als_s{seed}",
                              lambda seed=seed: ALS(iterations=ALS_ITERS, seed=seed, **c))
            (self.rep / task / "chosen.json").write_text(json.dumps({"pop_window_hours": w, "ppop_window_hours": wp, "als": c}, indent=2))
        self.report(tasks)

    def report(self, tasks):
        lines = ["# Milestone 1 results (test day)", "",
                 "Mean over test users, 95% bootstrap CI over users in brackets. ALS: mean ± sd over 5 seeds "
                 "(CI shown for seed 0). Coverage = share of rankable items appearing in anyone's top-k.", ""]
        for task in tasks:
            d = self.rep / task
            ch = json.loads((d / "chosen.json").read_text())
            pop = json.loads((d / "test_pop.json").read_text())
            ppop = json.loads((d / "test_ppop.json").read_text())
            als = [json.loads((d / f"test_als_s{s}.json").read_text()) for s in SEEDS]
            lines += [f"## {task} ({pop['n_eval_users']:,} test users)", "",
                      f"Chosen on validation: popularity window {ch['pop_window_hours']} h; personal-popularity window "
                      f"{ch['ppop_window_hours']} h; ALS {ch['als']}.", "",
                      "| model | NDCG@10 | NDCG@100 | Recall@10 | Recall@100 | Cov@10 | Cov@100 |",
                      "|---|---|---|---|---|---|---|"]

            def cell(r, m):
                x = r["metrics"][m]
                return f"{x['mean']:.4f} [{x['ci_low']:.4f}, {x['ci_high']:.4f}]" if "ci_low" in x else f"{x['mean']:.4f}"

            ms = ["ndcg@10", "ndcg@100", "recall@10", "recall@100", "coverage@10", "coverage@100"]
            lines.append("| popularity | " + " | ".join(cell(pop, m) for m in ms) + " |")
            lines.append("| personal popularity | " + " | ".join(cell(ppop, m) for m in ms) + " |")
            row = []
            for m in ms:
                v = np.array([a["metrics"][m]["mean"] for a in als])
                row.append(f"{v.mean():.4f} ± {v.std(ddof=1):.4f}" + (
                    f" [{als[0]['metrics'][m]['ci_low']:.4f}, {als[0]['metrics'][m]['ci_high']:.4f}]"
                    if "ci_low" in als[0]["metrics"][m] else ""))
            lines.append("| ALS | " + " | ".join(row) + " |")
            lines += ["", "Paired bootstrap on the same test users (A minus B, 95% CI; share of resamples with A ≤ B):", ""]
            for an, bn in (("als_s0", "pop"), ("ppop", "pop"), ("als_s0", "ppop")):
                A = np.load(self.art / task / f"test_{an}.npz")
                B = np.load(self.art / task / f"test_{bn}.npz")
                assert (A["uids"] == B["uids"]).all()
                for m in ("ndcg@10", "ndcg@100"):
                    pb = paired_bootstrap(A[m], B[m])
                    lines.append(f"- {an} − {bn}, {m}: {pb['diff']:+.4f} [{pb['ci_low']:+.4f}, {pb['ci_high']:+.4f}]; "
                                 f"{pb['p_a_not_better']:.3f}")
            lines.append("")
        (self.rep / "summary.md").write_text("\n".join(lines))
        log("wrote", self.rep / "summary.md")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--tasks", nargs="+", default=list(TASKS))
    a = ap.parse_args()
    Runner(a.quick).run(a.tasks)
