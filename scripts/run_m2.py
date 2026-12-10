"""Milestone 2: wider ALS grid, EASE on the top-N items, replay+model blends, seen-item filter for likes.

Three parts, run one at a time (each resumable; results in reports/m2/<task>/, rankings in artifacts/m2/):
  --part als    CPU venv (.venv, needs `implicit`)
  --part ease   GPU venv (.venv-gpu) or CPU
  --part blend  either venv; uses rankings cached by the two parts above
"""

import argparse
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from run_m1 import SEEDS, Runner, log  # noqa: E402

from encore.models import EASE, Cached, PersonalPopularity, Popularity, ReplayBlend, SeenFilter  # noqa: E402

M1 = ROOT / "reports" / "m1"
ALS_EXTRA = {"listens": [dict(factors=f, regularization=0.01, alpha=a) for f, a in
                         ((256, 1.0), (512, 1.0), (512, 3.0))],
             "likes": [dict(factors=f, regularization=0.01, alpha=a) for f, a in ((32, 30.0), (64, 100.0))]}
EASE_GRID = [(n, lam) for n in (10000, 15000) for lam in (100.0, 500.0, 2000.0)]  # 20k items needs ~4.5 GB for the inverse: does not fit the 6 GB GPU
N_REPLAY = [3, 5, 10, 20, 30, 50, 70, 90]  # < 10 lets the base model change the top-10


def tag(c):
    return f"f{c['factors']}_r{c['regularization']}_a{c['alpha']}"


def m1_chosen(task):
    return json.loads((M1 / task / "chosen.json").read_text())


def part_als(R: Runner, task: str):
    from encore.models import ALS

    m1_val = [json.loads(p.read_text()) for p in (M1 / task).glob("val_als_*.json")]
    for r in m1_val:  # bring the M1 grid along so the choice is over the union
        f, reg, alpha = re.fullmatch(r"val_als_f(\d+)_r([\d.]+)_a([\d.]+)", r["name"]).groups()
        r["cfg"] = {"factors": int(f), "regularization": float(reg), "alpha": float(alpha)}
    new = [R.evaluate(task, "val", f"val_als_{tag(c)}", lambda c=c: ALS(iterations=15, seed=0, **c)) | {"cfg": c}
           for c in ALS_EXTRA[task]]
    best = R.best(m1_val + new)
    c = best["cfg"]
    log(f"{task}: ALS choice over M1+M2 grid: {c} ({best['metrics']['ndcg@100']['mean']:.4f})")
    R.evaluate(task, "val", f"val_als_{tag(c)}", lambda: ALS(iterations=15, seed=0, **c))  # ranking for blends
    for seed in SEEDS:
        R.evaluate(task, "test", f"test_als_s{seed}", lambda seed=seed: ALS(iterations=15, seed=seed, **c))
    if task == "likes":
        R.evaluate(task, "test", "test_als_seenfilter_s0",
                   lambda: SeenFilter(ALS(iterations=15, seed=0, **c)))
    (R.rep / task / "chosen_als.json").write_text(json.dumps(c))


def part_ease(R: Runner, task: str):
    val = [R.evaluate(task, "val", f"val_ease_n{n}_l{lam:g}", lambda n=n, lam=lam: EASE(n, lam)) | {"cfg": (n, lam)}
           for n, lam in EASE_GRID]
    n, lam = R.best(val)["cfg"]
    R.evaluate(task, "test", "test_ease", lambda: EASE(n, lam))
    (R.rep / task / "chosen_ease.json").write_text(json.dumps({"n_top": n, "lam": lam}))
    if task == "likes":
        R.evaluate(task, "test", "test_ease_seenfilter", lambda: SeenFilter(EASE(n, lam)))
        R.evaluate(task, "test", "test_pop_seenfilter",
                   lambda: SeenFilter(Popularity(m1_chosen(task)["pop_window_hours"])))


def part_blend(R: Runner, task: str):
    if task != "listens":
        return
    w = m1_chosen(task)["ppop_window_hours"]
    als_tag = tag(json.loads((R.rep / task / "chosen_als.json").read_text()))
    bases = {"als": {"val": f"val_als_{als_tag}", "test": "test_als_s0"},
             "ease": {"val": "val_ease_n{n_top}_l{lam:g}".format(**json.loads((R.rep / task / "chosen_ease.json").read_text())),
                      "test": "test_ease"}}
    for b, names in bases.items():
        def mk(stage, n):
            meta = json.loads((R.rep / task / f"{names[stage]}.json").read_text())
            base = Cached(R.art / task / f"{names[stage]}_ranked.npz", meta["n_items_rankable"])
            return ReplayBlend(PersonalPopularity(w), base, n)
        val = [R.evaluate(task, "val", f"val_blend_{b}_n{n}", lambda n=n: mk("val", n)) | {"n": n} for n in N_REPLAY]
        n = R.best(val)["n"]
        R.evaluate(task, "test", f"test_blend_{b}", lambda: mk("test", n))
        (R.rep / task / f"chosen_blend_{b}.json").write_text(json.dumps({"n_replay": n, "window_h": w}))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", required=True, choices=["als", "ease", "blend"])
    ap.add_argument("--tasks", nargs="+", default=["listens", "likes"])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    R = Runner(a.quick, tag="m2")
    for t in a.tasks:
        {"als": part_als, "ease": part_ease, "blend": part_blend}[a.part](R, t)
    log("done", a.part)
