"""Replay + SASRec blend for listen+ (run after run_m3.py; GPU venv).

The number of replay slots is tuned on the validation day, using the SASRec model trained on the
validation-stage window (its checkpoint holds the last epoch trained, which is the chosen epoch or up to
PATIENCE epochs past it). On test the blend uses the seed-0 SASRec ranking saved by run_m3.py.
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from run_m1 import Runner, log  # noqa: E402
from run_m2 import N_REPLAY, m1_chosen  # noqa: E402
from run_m3 import Trainer  # noqa: E402

from encore.models import Cached, PersonalPopularity, ReplayBlend  # noqa: E402
from encore.sasrec import SASRec  # noqa: E402


def main(task="listens", quick=False):
    R = Runner(quick, tag="m3")
    ch = json.loads((R.rep / task / "chosen_sasrec.json").read_text())
    val_rank = R.art / task / "val_sasrec_ranked.npz"
    if not val_rank.exists():
        T = Trainer(R, task, "val", quick=quick)
        model = SASRec(len(T.vocab), d=ch["d"], max_len=ch["max_len"]).to(T.dev)
        st = torch.load(R.art / "ckpt" / f"{task}_val_d{ch['d']}.pt", map_location=T.dev, weights_only=False)
        model.load_state_dict(st["model"])
        log(f"val checkpoint at epoch {st['epoch']} (chosen epoch {ch['epochs']})")
        ranked, _ = T.evaluate(model)
        np.savez_compressed(val_rank, uids=T.uids, ranked=ranked)
        n_items = T.vocab.n_train_items
        del T, model
    test_meta = json.loads((R.rep / task / "test_sasrec_s0.json").read_text())
    n_items = test_meta["n_items_rankable"]
    w = m1_chosen(task)["ppop_window_hours"]
    files = {"val": val_rank, "test": R.art / task / "test_sasrec_s0_ranked.npz"}

    def mk(stage, n):
        return ReplayBlend(PersonalPopularity(w), Cached(files[stage], n_items), n)

    val = [R.evaluate(task, "val", f"val_blend_sasrec_n{n}", lambda n=n: mk("val", n)) | {"n": n} for n in N_REPLAY]
    n = R.best(val)["n"]
    R.evaluate(task, "test", "test_blend_sasrec", lambda: mk("test", n))
    (R.rep / task / "chosen_blend_sasrec.json").write_text(json.dumps({"n_replay": n, "window_h": w}))
    log("done blend_sasrec")


if __name__ == "__main__":
    main(quick="--quick" in sys.argv)
