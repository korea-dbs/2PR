#!/usr/bin/env python3
"""Recall@10 and latency of tier3ivf (and stock pgvector) inside PostgreSQL.

  pg_bench.py DATASET_DIR TABLE OUT.csv [--points np:alpha:beta ...] [--offload off,par,...]
              [--vanilla] [--nq N]

tier3ivf rows: stage 1 (PQ, DRAM) and stage 2 (SQ, CXL) times come from tier3_stats(),
stage 3 (heap fetch from the SSD + exact rerank in the executor) is the remainder.
Heap blocks read from storage per query come from the transaction's block counters
(debug_io_direct=data, so these are SSD reads). Each configuration runs in a
transaction in which the other vector indexes are dropped and then rolled back,
so the planner can only use the index under test.
"""
import argparse
import os
import time

import numpy as np
import psycopg

ap = argparse.ArgumentParser()
ap.add_argument("dataset_dir")
ap.add_argument("table")
ap.add_argument("out")
ap.add_argument("--points", nargs="+", default=["16:200:20", "32:200:20", "32:400:40", "64:400:40"])
ap.add_argument("--offload", default="off")
ap.add_argument("--vanilla", action="store_true")
ap.add_argument("--vanilla-probes", default="8,16,32,64,128")
ap.add_argument("--hnsw-ef", default="32,64,128,256")
ap.add_argument("--nq", type=int, default=1000)
a = ap.parse_args()
dsn = f"host=/tmp port={os.environ.get('PG_PORT', '5433')} dbname=postgres"
K = 10


def fbin(p, dt=np.float32):
    with open(p, "rb") as f:
        n, d = np.fromfile(f, np.uint32, 2)
        return np.fromfile(f, dt, int(n) * int(d)).reshape(n, d)


Q = fbin(os.path.join(a.dataset_dir, "query.fbin"))[:a.nq]
GT = fbin(os.path.join(a.dataset_dir, "gt.bin"), np.uint32)[:a.nq, :K]
queries = ["[" + ",".join(f"{x:.7g}" for x in q) + "]" for q in Q]
truth = [set(r.tolist()) for r in GT]
sql = f"SELECT id FROM {a.table} ORDER BY emb <-> %s::vector LIMIT {K}"
rows = []


def heap_reads(conn):
    # blocks of the heap read from storage (not shared_buffers) in the current transaction
    return conn.execute("SELECT pg_stat_get_xact_blocks_fetched(%s::regclass) - pg_stat_get_xact_blocks_hit(%s::regclass)",
                        (a.table, a.table)).fetchone()[0]


INDEXES = {"tier3ivf": f"{a.table}_tier3ivf_idx", "ivfflat": f"{a.table}_ivfflat_idx", "hnsw": f"{a.table}_hnsw_idx"}


def run(conn, label, settings, tier3=False):
    # only the index under test exists for the planner: drop the others inside a
    # transaction that is rolled back afterwards
    conn.execute("BEGIN")
    present = {r[0] for r in conn.execute("SELECT indexname FROM pg_indexes WHERE tablename = %s", (a.table,))}
    for other, name in INDEXES.items():
        if other != label and name in present:
            conn.execute(f"DROP INDEX {name}")
    for k, v in settings.items():
        conn.execute(f"SET LOCAL {k} = {v}")
    plan = "\n".join(r[0] for r in conn.execute("EXPLAIN " + sql.replace("%s", f"'{queries[0]}'")))
    for q in queries[:20]:  # warm-up: loads the tier3 regions, plans the statement
        conn.execute(sql, (q,))
    if tier3:
        conn.execute("SELECT tier3_stats(true)")
    r0 = heap_reads(conn)
    lat, hits = [], 0
    for q, t in zip(queries, truth):
        t0 = time.perf_counter()
        ids = [r[0] for r in conn.execute(sql, (q,))]
        lat.append((time.perf_counter() - t0) * 1e3)
        hits += len(t & set(ids))
    r1 = heap_reads(conn)
    s1 = s2 = float("nan")
    if tier3:
        st = dict(kv.split("=") for kv in conn.execute("SELECT tier3_stats(true)").fetchone()[0].split())
        s1, s2 = float(st["stage1_pq_dram_ms"]), float(st["stage2_sq_cxl_ms"])
    mean = float(np.mean(lat))
    row = dict(index=label, **{k.split(".")[-1]: v for k, v in settings.items()},
               recall=hits / (K * len(queries)), mean_ms=mean, p50_ms=float(np.percentile(lat, 50)),
               p99_ms=float(np.percentile(lat, 99)), s1_ms=s1, s2_ms=s2,
               s3_ms=mean - s1 - s2 if tier3 else float("nan"), heap_reads_per_q=(r1 - r0) / len(queries))
    rows.append(row)
    print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
    conn.execute("ROLLBACK")
    assert INDEXES[label] in plan, plan
    return plan


with psycopg.connect(dsn, autocommit=True) as conn:
    conn.execute("SET enable_seqscan = off")
    for off in a.offload.split(","):
        for p in a.points:
            np_, al, be = p.split(":")
            plan = run(conn, "tier3ivf", {"tier3.offload": off, "tier3.probes": np_, "tier3.alpha": al,
                                          "tier3.beta": be}, tier3=True)
    if a.vanilla:
        for np_ in a.vanilla_probes.split(","):
            run(conn, "ivfflat", {"ivfflat.probes": np_})
        for ef in a.hnsw_ef.split(","):
            run(conn, "hnsw", {"hnsw.ef_search": ef})

keys = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
with open(a.out, "w") as f:
    f.write(",".join(keys) + "\n")
    for r in rows:
        f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")
print("->", a.out)
