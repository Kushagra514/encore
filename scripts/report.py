"""Collect every test result (reports/m1, m2, m3) into reports/results.md.

Seeded runs (`test_<model>_s<k>`) are shown as mean ± sd over seeds, with the user-bootstrap CI of seed 0.
Each model is compared with the task's reference baseline by a paired bootstrap on the same test users.
"""

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from encore.metrics import paired_bootstrap  # noqa: E402

MILESTONES = ["m1", "m2", "m3"]
METRICS = ["ndcg@10", "ndcg@100", "recall@10", "recall@100", "coverage@10", "coverage@100"]
REFERENCE = {"listens": "ppop", "likes": "pop"}
LABELS = {
    "pop": "Popularity (time-decayed)", "ppop": "Personal popularity (replay)", "als": "ALS",
    "ease": "EASE (top-N items)", "blend_als": "Replay + ALS blend", "blend_ease": "Replay + EASE blend",
    "sasrec": "SASRec", "blend_sasrec": "Replay + SASRec blend",
    "pop_seenfilter": "Popularity, seen filtered †", "ease_seenfilter": "EASE, seen filtered †",
    "als_seenfilter": "ALS, seen filtered †", "sasrec_seenfilter": "SASRec, seen filtered †",
}


def collect(task):
    """model -> list of (milestone, name) for test runs; later milestones override earlier ones."""
    runs = {}
    for m in MILESTONES:
        d = ROOT / "reports" / m / task
        if not d.exists():
            continue
        for p in sorted(d.glob("test_*.json")):
            name = p.stem
            model = re.sub(r"_s\d+$", "", name[len("test_"):])
            runs.setdefault(model, {})
            runs[model][name] = m  # later milestone wins for the same run name
    out = defaultdict(list)
    for model, names in runs.items():
        ms = set(names.values())
        newest = max(ms, key=MILESTONES.index)
        for name, m in sorted(names.items()):
            if m == newest:
                out[model].append((m, name))
    return out


def load(m, task, name):
    return json.loads((ROOT / "reports" / m / task / f"{name}.json").read_text())


def per_user(m, task, name):
    return np.load(ROOT / "artifacts" / m / task / f"{name}.npz")


def main():
    lines = ["# Results on the Yambda-50M test day", "",
             "Mean over test users with a 95% bootstrap CI over users in brackets. Models trained with several "
             "seeds show mean ± sd over seeds (CI from seed 0). Coverage is the share of train items that appear "
             "in anyone's top-k. † = already-seen items removed, which the Yambda protocol does not do; "
             "reported separately. Δ columns: paired bootstrap over the same test users (seed 0 for seeded models).", ""]
    for task in ("listens", "likes"):
        runs = collect(task)
        if not runs:
            continue
        ref = runs[REFERENCE[task]][0]
        ref_pu = per_user(ref[0], task, ref[1])
        first = load(ref[0], task, ref[1])
        lines += [f"## {task} ({first['n_eval_users']:,} test users)", "",
                  "| model | seeds | " + " | ".join(METRICS) + f" | Δ NDCG@10 vs {LABELS[REFERENCE[task]]} | Δ NDCG@100 |",
                  "|---|---|" + "---|" * len(METRICS) + "---|---|"]
        order = sorted(runs, key=lambda k: (k.endswith("seenfilter"), list(LABELS).index(k) if k in LABELS else 99))
        for model in order:
            rs = [load(m, task, n) for m, n in runs[model]]
            cells = []
            for met in METRICS:
                v = np.array([r["metrics"][met]["mean"] for r in rs])
                c = f"{v.mean():.4f}" + (f" ± {v.std(ddof=1):.4f}" if len(v) > 1 else "")
                if "ci_low" in rs[0]["metrics"][met]:
                    c += f" [{rs[0]['metrics'][met]['ci_low']:.4f}, {rs[0]['metrics'][met]['ci_high']:.4f}]"
                cells.append(c)
            if model == REFERENCE[task]:
                delta = "reference | reference"
            else:
                pu = per_user(runs[model][0][0], task, runs[model][0][1])
                assert (pu["uids"] == ref_pu["uids"]).all()
                ds = []
                for met in ("ndcg@10", "ndcg@100"):
                    pb = paired_bootstrap(pu[met], ref_pu[met])
                    ds.append(f"{pb['diff']:+.4f} [{pb['ci_low']:+.4f}, {pb['ci_high']:+.4f}]")
                delta = " | ".join(ds)
            lines.append(f"| {LABELS.get(model, model)} | {len(rs)} | " + " | ".join(cells) + f" | {delta} |")
        chosen = []
        for m in MILESTONES:
            for p in sorted((ROOT / "reports" / m / task).glob("chosen*.json")) if (ROOT / "reports" / m / task).exists() else []:
                chosen.append(f"- {m}/{p.stem}: `{json.dumps(json.loads(p.read_text()))}`")
        lines += ["", "Hyperparameters chosen on the validation day:", ""] + chosen + [""]
    (ROOT / "reports" / "results.md").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
