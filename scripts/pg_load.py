#!/usr/bin/env python3
"""Load DATA_DIR/<dataset>/base.fbin into PostgreSQL and build the indexes.

  pg_load.py DATASET_DIR TABLE --pq-m M --lists L [--vanilla]

  tier3ivf  (pq_m, lists): PQ in the DRAM region, SQ8 in the CXL region, raw = heap
  --vanilla also builds stock pgvector ivfflat (lists) and hnsw (m 16, ef_construction 64)
"""
import argparse
import os
import time

import numpy as np
import psycopg

ap = argparse.ArgumentParser()
ap.add_argument("dataset_dir")
ap.add_argument("table")
ap.add_argument("--pq-m", type=int, required=True)
ap.add_argument("--lists", type=int, default=1000)
ap.add_argument("--vanilla", action="store_true")
a = ap.parse_args()
dsn = f"host=/tmp port={os.environ.get('PG_PORT', '5433')} dbname=postgres"

with open(os.path.join(a.dataset_dir, "base.fbin"), "rb") as f:
    n, d = np.fromfile(f, np.uint32, 2)
    X = np.fromfile(f, np.float32, int(n) * int(d)).reshape(n, d)

with psycopg.connect(dsn, autocommit=True) as conn:
    t = a.table
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.execute(f"DROP TABLE IF EXISTS {t}")
    conn.execute(f"CREATE TABLE {t} (id bigint PRIMARY KEY, emb vector({d}))")
    t0 = time.time()
    with conn.cursor().copy(f"COPY {t} (id, emb) FROM STDIN") as cp:
        for i in range(n):
            cp.write_row((i, "[" + ",".join(f"{x:.7g}" for x in X[i]) + "]"))
    print(f"{t}: loaded {n} x {d} in {time.time() - t0:.0f} s", flush=True)
    conn.execute(f"VACUUM ANALYZE {t}")
    conn.execute("SET maintenance_work_mem = '4GB'")
    idx = [(f"{t}_tier3ivf_idx", f"tier3ivf (emb) WITH (pq_m = {a.pq_m}, lists = {a.lists})")]
    if a.vanilla:
        idx += [(f"{t}_ivfflat_idx", f"ivfflat (emb vector_l2_ops) WITH (lists = {a.lists})"),
                (f"{t}_hnsw_idx", "hnsw (emb vector_l2_ops) WITH (m = 16, ef_construction = 64)")]
    for name, spec in idx:
        t0 = time.time()
        conn.execute(f"CREATE INDEX {name} ON {t} USING {spec}")
        print(f"{name}: built in {time.time() - t0:.0f} s", flush=True)
    for r in conn.execute("SELECT relname, pg_size_pretty(pg_relation_size(oid)) FROM pg_class "
                          "WHERE relname LIKE %s ORDER BY 1", (t + "%",)):
        print("  ", *r)
