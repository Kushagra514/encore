"""SASRec (Kang & McAuley 2018) for next-track prediction, trained with a sampled softmax.

- Vocabulary: train items with >= min_count events (index 0 = padding). Rarer items are dropped from the
  input sequences and can't be recommended; they are a small share of targets (see README).
- Training examples: each user's train history cut, from the most recent end, into windows of max_len+1;
  input = window[:-1], target = window[1:] (next item at every position).
- Loss: softmax over the positive and n_neg shared negatives drawn from the unigram distribution, with
  logQ correction (Bengio & Senecal 2008; Yi et al. 2019) so popular items are not over-penalised.
"""

from __future__ import annotations

import math

import numpy as np
import polars as pl
import torch
import torch.nn as nn
import torch.nn.functional as F


class Vocab:
    def __init__(self, train: pl.DataFrame, min_count: int):
        cnt = train.group_by("item_id").agg(pl.len().alias("n")).filter(pl.col("n") >= min_count).sort("item_id")
        self.items = cnt["item_id"].to_numpy()  # index i+1 <-> items[i]
        self.counts = cnt["n"].to_numpy().astype(np.float64)
        self.n_train_items = train["item_id"].n_unique()

    def __len__(self):
        return len(self.items) + 1

    def encode(self, item_ids: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(self.items, item_ids)
        idx = np.minimum(idx, len(self.items) - 1)
        ok = self.items[idx] == item_ids
        return np.where(ok, idx + 1, 0)


def user_sequences(train: pl.DataFrame, vocab: Vocab) -> tuple[np.ndarray, list[np.ndarray]]:
    """Sorted uids and, per user, the chronological in-vocab item indices."""
    df = train.sort("uid", "timestamp")
    enc = vocab.encode(df["item_id"].to_numpy())
    uids = df["uid"].to_numpy()
    keep = enc > 0
    enc, uids_k = enc[keep], uids[keep]
    all_users = np.unique(uids)
    starts = np.searchsorted(uids_k, all_users, side="left")
    ends = np.searchsorted(uids_k, all_users, side="right")
    return all_users, [enc[s:e].astype(np.int64) for s, e in zip(starts, ends)]


def make_windows(seqs: list[np.ndarray], max_len: int) -> np.ndarray:
    """(n_windows, max_len+1) int64, right-aligned, zero-padded on the left."""
    rows = []
    L = max_len + 1
    for s in seqs:
        for end in range(len(s), 1, -max_len):  # overlap of 1 so every transition is a target once
            w = s[max(0, end - L):end]
            row = np.zeros(L, dtype=np.int64)
            row[L - len(w):] = w
            rows.append(row)
    return np.stack(rows)


class SASRec(nn.Module):
    def __init__(self, n_vocab: int, d: int = 64, n_layers: int = 2, n_heads: int = 2, max_len: int = 200,
                 dropout: float = 0.2):
        super().__init__()
        self.item = nn.Embedding(n_vocab, d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d)
        layer = nn.TransformerEncoderLayer(d, n_heads, 4 * d, dropout, batch_first=True, norm_first=True,
                                           activation="gelu")
        self.enc = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.max_len = max_len
        nn.init.normal_(self.item.weight, std=1 / math.sqrt(d))
        nn.init.normal_(self.pos.weight, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L = x.shape
        pos = torch.arange(L, device=x.device)[None, :]
        keep = (x > 0).unsqueeze(-1).to(self.item.weight.dtype)
        h = self.drop(self.item(x) * math.sqrt(self.item.embedding_dim) + self.pos(pos)) * keep
        # causal mask only; padding is zeroed (the original SASRec "timeline mask") rather than masked as keys,
        # because a fully masked attention row (a left-padded position) would produce NaNs
        causal = torch.triu(torch.ones(L, L, dtype=torch.bool, device=x.device), 1)
        h = self.enc(h, mask=causal)
        return self.norm(h) * keep


def sampled_softmax_loss(h, pos, emb, neg, log_q_pos, log_q_neg):
    """h (N,d) hidden states, pos (N,) item idx, neg (M,) shared negatives; logQ-corrected."""
    pl_ = (h * emb[pos]).sum(-1, keepdim=True) - log_q_pos[:, None]
    nl = h @ emb[neg].T - log_q_neg[None, :]
    nl = nl.masked_fill(pos[:, None] == neg[None, :], float("-inf"))  # accidental hits
    logits = torch.cat([pl_, nl], 1).float()
    return F.cross_entropy(logits, torch.zeros(len(h), dtype=torch.long, device=h.device))


@torch.no_grad()
def rank_users(model: SASRec, seqs: list[np.ndarray], vocab: Vocab, k: int, device, batch: int = 256) -> np.ndarray:
    """Top-k original item ids for each user from the hidden state after their last train event."""
    model.eval()
    L = model.max_len
    out = np.zeros((len(seqs), k), dtype=np.int64)
    E = model.item.weight
    for s in range(0, len(seqs), batch):
        chunk = seqs[s:s + batch]
        x = np.zeros((len(chunk), L), dtype=np.int64)
        for i, q in enumerate(chunk):
            q = q[-L:]
            x[i, L - len(q):] = q
        xt = torch.from_numpy(x).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            h = model(xt)[:, -1]
            sc = (h @ E.T).float()
        sc[:, 0] = -float("inf")
        idx = torch.topk(sc, k, dim=1).indices.cpu().numpy()
        out[s:s + batch] = vocab.items[idx - 1]
    model.train()
    return out
