"""Milestone 3: SASRec on the GPU (.venv-gpu). Resumable at epoch granularity.

1. Tuning: train on the validation-stage train window for each width in D_GRID, evaluate NDCG@100 on the
   validation day after every epoch; the (width, epoch) with the best validation score is chosen.
2. Final: retrain on the full train window for that many epochs with SEEDS, score once on the test day.
Results: reports/m3/<task>/*.json (same format as m1/m2), checkpoints in artifacts/m3/ckpt/.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from run_m1 import KS, Runner, log  # noqa: E402

from encore.metrics import coverage, hit_matrix, per_user, summarize  # noqa: E402
from encore.sasrec import SASRec, Vocab, make_windows, rank_users, sampled_softmax_loss, user_sequences  # noqa: E402

CFG = {"listens": dict(min_count=3, max_len=200, batch=128, n_neg=4096, lr=1e-3, max_epochs=20),
       "likes": dict(min_count=2, max_len=100, batch=128, n_neg=4096, lr=1e-3, max_epochs=30)}
D_GRID = [64, 128]
SEEDS = [0, 1, 2]
PATIENCE = 3


class Trainer:
    def __init__(self, R: Runner, task: str, stage: str, quick: bool):
        self.R, self.task, self.stage = R, task, stage
        self.cfg = dict(CFG[task])
        if quick:
            self.cfg["max_epochs"] = 2
        s, self.targets, self.uids = R.split(task, stage)
        self.vocab = Vocab(s.train, self.cfg["min_count"])
        users, self.seqs = user_sequences(s.train, self.vocab)
        # users whose every train item is out of vocabulary get an empty sequence
        pos = {u: i for i, u in enumerate(users)}
        empty = np.zeros(0, dtype=np.int64)
        self.user_seqs = [self.seqs[pos[u]] if u in pos else empty for u in self.uids]
        self.windows = make_windows(self.seqs, self.cfg["max_len"])
        q = self.vocab.counts / self.vocab.counts.sum()
        self.q = torch.tensor(np.concatenate([[1e-12], q]), dtype=torch.float32)
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        log(f"{task}/{stage}: vocab {len(self.vocab) - 1:,} of {self.vocab.n_train_items:,} train items, "
            f"{len(self.windows):,} windows, {sum(len(x) == 0 for x in self.user_seqs)} users without in-vocab "
            f"history, device {self.dev}")

    def evaluate(self, model, k=100):
        seqs = self.user_seqs
        ranked = rank_users(model, [s if len(s) else np.array([1]) for s in seqs], self.vocab, k, self.dev)
        empty = np.array([len(s) == 0 for s in seqs])
        if empty.any():  # no in-vocabulary history: fall back to the most frequent train items
            ranked[empty] = self.vocab.items[np.argsort(-self.vocab.counts, kind="stable")[:k]]
        hits, n_t = hit_matrix(ranked, self.uids, self.targets)
        pu = per_user(hits, n_t, KS)
        return ranked, pu

    def train(self, d: int, seed: int, ckpt: Path, n_epochs: int | None = None, val_log: Path | None = None):
        """Train up to n_epochs (or max_epochs with early stopping on validation). Returns (model, history)."""
        c = self.cfg
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        model = SASRec(len(self.vocab), d=d, max_len=c["max_len"]).to(self.dev)
        opt = torch.optim.Adam(model.parameters(), lr=c["lr"])
        scaler = torch.amp.GradScaler(enabled=self.dev.type == "cuda")
        hist, start, best = [], 0, (-1.0, 0)
        if ckpt.exists():
            st = torch.load(ckpt, map_location=self.dev, weights_only=False)
            model.load_state_dict(st["model"]), opt.load_state_dict(st["opt"])
            hist, start, best = st["hist"], st["epoch"], tuple(st["best"])
            rng = st["rng"]
            log(f"resumed {ckpt.name} at epoch {start}")
        target_epochs = n_epochs or c["max_epochs"]
        q = self.q.to(self.dev)
        logq = torch.log(q)
        W = torch.from_numpy(self.windows)
        for ep in range(start, target_epochs):
            t0, tot, nb = time.time(), 0.0, 0
            perm = rng.permutation(len(W))
            model.train()
            for b in range(0, len(perm), c["batch"]):
                w = W[perm[b:b + c["batch"]]].to(self.dev, non_blocking=True)
                x, y = w[:, :-1], w[:, 1:]
                with torch.autocast(device_type=self.dev.type, dtype=torch.float16, enabled=self.dev.type == "cuda"):
                    h = model(x)
                    m = y > 0
                    hy, yy = h[m], y[m]
                    neg = torch.multinomial(q, c["n_neg"], replacement=True)
                    loss = sampled_softmax_loss(hy, yy, model.item.weight, neg,
                                                logq[yy] + np.log(c["n_neg"]), logq[neg] + np.log(c["n_neg"]))
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                tot += loss.item()
                nb += 1
            rec = {"epoch": ep + 1, "loss": tot / nb, "seconds": round(time.time() - t0, 1)}
            if n_epochs is None:  # tuning run: validate every epoch
                _, pu = self.evaluate(model)
                rec["val_ndcg@100"] = float(pu["ndcg@100"].mean())
                rec["val_ndcg@10"] = float(pu["ndcg@10"].mean())
                if rec["val_ndcg@100"] > best[0]:
                    best = (rec["val_ndcg@100"], ep + 1)
            hist.append(rec)
            log(f"{self.task}/{self.stage} d={d} seed={seed}: {rec}")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "hist": hist, "epoch": ep + 1,
                        "best": list(best), "rng": rng}, ckpt)
            if val_log:
                val_log.write_text(json.dumps({"hist": hist, "best": best}, indent=2))
            if n_epochs is None and ep + 1 - best[1] >= PATIENCE:
                log(f"early stop: best epoch {best[1]} ({best[0]:.4f})")
                break
        return model, hist, best


def run(task: str, quick: bool):
    R = Runner(quick, tag="m3")
    ck = R.art / "ckpt"
    ck.mkdir(parents=True, exist_ok=True)
    (R.rep / task).mkdir(parents=True, exist_ok=True)
    chosen_p = R.rep / task / "chosen_sasrec.json"
    if not chosen_p.exists():
        T = Trainer(R, task, "val", quick)
        results = []
        for d in D_GRID:
            vl = R.rep / task / f"val_sasrec_d{d}_curve.json"
            if vl.exists() and json.loads(vl.read_text()).get("done"):
                r = json.loads(vl.read_text())
            else:
                _, hist, best = T.train(d, 0, ck / f"{task}_val_d{d}.pt", val_log=vl)
                r = {"hist": hist, "best": list(best), "done": True}
                vl.write_text(json.dumps(r, indent=2))
            results.append((r["best"][0], d, r["best"][1]))
        score, d, ep = max(results)
        chosen_p.write_text(json.dumps({"d": d, "epochs": ep, "val_ndcg@100": score} | CFG[task]))
        del T
    ch = json.loads(chosen_p.read_text())
    T = None
    for seed in SEEDS:
        name = f"test_sasrec_s{seed}"
        if (R.rep / task / f"{name}.json").exists():
            continue
        T = T or Trainer(R, task, "test", quick)
        t0 = time.time()
        model, hist, _ = T.train(ch["d"], seed, ck / f"{task}_test_d{ch['d']}_s{seed}.pt", n_epochs=ch["epochs"])
        ranked, pu = T.evaluate(model)
        n_items = T.vocab.n_train_items
        res = {"task": task, "stage": "test", "name": name, "fit_seconds": round(sum(h["seconds"] for h in hist), 1),
               "n_eval_users": len(T.targets), "n_items_rankable": int(n_items), "config": ch,
               "metrics": summarize(pu) | {k: {"mean": v} for k, v in coverage(ranked, n_items, KS).items()}}
        (R.art / task).mkdir(parents=True, exist_ok=True)
        np.savez_compressed(R.art / task / f"{name}.npz", uids=np.array(sorted(T.targets)), **pu)
        np.savez_compressed(R.art / task / f"{name}_ranked.npz", uids=T.uids, ranked=ranked)
        (R.rep / task / f"{name}.json").write_text(json.dumps(res, indent=2))
        log(f"{task}/{name}: ndcg@10={res['metrics']['ndcg@10']['mean']:.4f} "
            f"ndcg@100={res['metrics']['ndcg@100']['mean']:.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", nargs="+", default=["listens", "likes"])
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    for t in a.tasks:
        run(t, a.quick)
    log("done m3")
