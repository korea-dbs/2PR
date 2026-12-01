#!/usr/bin/env python3
"""parquet (VectorDBBench layout: id, emb) -> base.fbin, query.fbin, gt.bin

fbin: uint32 n, uint32 d, then n*d float32 (row i = id i; ids are 0..n-1).
gt.bin: uint32 nq, uint32 k, then nq*k uint32 exact L2 neighbor ids (k=100).
--normalize: L2-normalize base and queries (cosine data -> L2 search).
The published neighbors.parquet of some subsets is empty, so ground truth is
recomputed exactly here.
"""
import argparse
import os

import numpy as np
import pyarrow.parquet as pq

ap = argparse.ArgumentParser()
ap.add_argument("raw")
ap.add_argument("out")
ap.add_argument("--normalize", action="store_true")
ap.add_argument("--k", type=int, default=100)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def load(name):
    t = pq.read_table(os.path.join(a.raw, name + ".parquet"))
    ids = t.column("id").to_numpy()
    emb = t.column("emb").combine_chunks()
    d = len(emb[0])
    X = emb.flatten().to_numpy(zero_copy_only=False).astype(np.float32).reshape(-1, d)
    X = X[np.argsort(ids)]
    if a.normalize:
        n = np.linalg.norm(X, axis=1, keepdims=True)
        n[n == 0] = 1
        X /= n
    return np.ascontiguousarray(X)


def save(path, X, dtype):
    with open(path, "wb") as f:
        np.array(X.shape, dtype=np.uint32).tofile(f)
        X.astype(dtype).tofile(f)


X = load("train")
Q = load("test")
save(os.path.join(a.out, "base.fbin"), X, np.float32)
save(os.path.join(a.out, "query.fbin"), Q, np.float32)
print(f"base {X.shape}, query {Q.shape}")

xn = (X * X).sum(1)
gt = np.empty((len(Q), a.k), dtype=np.uint32)
for s in range(0, len(Q), 64):
    d = xn[None, :] - 2 * Q[s:s + 64] @ X.T
    top = np.argpartition(d, a.k, axis=1)[:, :a.k]
    order = np.take_along_axis(d, top, 1).argsort(1)
    gt[s:s + 64] = np.take_along_axis(top, order, 1)
save(os.path.join(a.out, "gt.bin"), gt, np.uint32)
print(f"ground truth top-{a.k} -> {a.out}/gt.bin")
