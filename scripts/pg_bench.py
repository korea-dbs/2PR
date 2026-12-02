#!/usr/bin/env python3
"""Recall@10, latency, throughput and instruction counts of tier3ivf (and stock pgvector)
inside PostgreSQL.

  pg_bench.py DATASET_DIR TABLE OUT.csv [--points np:alpha:beta ...] [--offload off,par,...]
              [--vanilla] [--nq N] [--clients 1,8,16,32] [--mu-prof-dir DIR --mu-prof-nq 5]

Per configuration:
  latency      one client, one query at a time: recall, mean/p50/p99 latency
  stages       tier3ivf: stage 1 (PQ, DRAM) and stage 2 (SQ, CXL or MU) times from
               tier3_stats(); stage 3 (heap fetch from the SSD + exact rerank) = rest
  SSD reads    heap blocks read from storage per query (debug_io_direct=data)
  CPU instr    user-mode instructions of the serving backend per query (perf_event on
               the backend pid; covers parse/plan/execute and all three stages; -1 when
               perf events are unavailable)
  QPS          --clients N: N connections issuing queries back to back
  MU instr     offload modes with --mu-prof-dir: a separate pass of --mu-prof-nq
               queries with tier3.mu_profile_dir set (XPTI), parsed by parse_xpti.py
Statements are never prepared (prepare_threshold=None): a cached plan would keep
using the previous index. Only the index under test is valid while it runs: the other vector indexes of the
table are marked invalid in pg_index (restored at the end, and at the start of a run).
"""
import argparse
import ctypes
import os
import struct
import subprocess
import sys
import threading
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
ap.add_argument("--clients", default="1,8,16,32")
ap.add_argument("--mu-prof-dir", default="")
ap.add_argument("--mu-prof-nq", type=int, default=5)
a = ap.parse_args()
dsn = f"host=/tmp port={os.environ.get('PG_PORT', '5433')} dbname=postgres"
K = 10
HERE = os.path.dirname(os.path.abspath(__file__))


def fbin(p, dt=np.float32):
    with open(p, "rb") as f:
        n, d = np.fromfile(f, np.uint32, 2)
        return np.fromfile(f, dt, int(n) * int(d)).reshape(n, d)


Q = fbin(os.path.join(a.dataset_dir, "query.fbin"))[:a.nq]
GT = fbin(os.path.join(a.dataset_dir, "gt.bin"), np.uint32)[:a.nq, :K]
queries = ["[" + ",".join(f"{x:.7g}" for x in q) + "]" for q in Q]
truth = [set(r.tolist()) for r in GT]
sql = f"SELECT id FROM {a.table} ORDER BY emb <-> %s::vector LIMIT {K}"
INDEXES = {"tier3ivf": f"{a.table}_tier3ivf_idx", "ivfflat": f"{a.table}_ivfflat_idx", "hnsw": f"{a.table}_hnsw_idx"}


# ---- user-mode instruction counter on another process (the backend) ----
_libc = ctypes.CDLL(None, use_errno=True)
SYS_perf_event_open = 298  # x86_64


class InstrCtr:
    def __init__(self, pid):
        # struct perf_event_attr (128 bytes): type, size, config, ..., flags bit 5/6 = exclude_kernel/hv
        attr = struct.pack("IIQQQQQ", 0, 128, 1, 0, 0, 0, (1 << 5) | (1 << 6)) + b"\0" * (128 - 48)
        buf = ctypes.create_string_buffer(attr, 128)
        self.fd = _libc.syscall(SYS_perf_event_open, buf, ctypes.c_int(pid), ctypes.c_int(-1), ctypes.c_int(-1),
                                ctypes.c_ulong(0))

    def read(self):
        if self.fd < 0:
            return 0
        return struct.unpack("q", os.read(self.fd, 8))[0]


def select_index(conn, label):
    """Make only INDEXES[label] valid (None: all valid again)."""
    for lab, name in INDEXES.items():
        conn.execute("UPDATE pg_index SET indisvalid = %s WHERE indexrelid = to_regclass(%s)",
                     (label is None or lab == label, name))


def heap_reads(conn):
    conn.execute("SELECT pg_stat_force_next_flush()")
    time.sleep(1.2)  # a backend flushes its stats when idle, at most once a second
    conn.execute("SELECT pg_stat_clear_snapshot()")
    return conn.execute("SELECT heap_blks_read FROM pg_statio_user_tables WHERE relname = %s",
                        (a.table,)).fetchone()[0]


def apply(conn, settings):
    for k, v in settings.items():
        conn.execute(f"SET {k} = {v}")


def throughput(settings, n):
    """n connections, queries spread with a shared counter; returns QPS."""
    conns = [psycopg.connect(dsn, autocommit=True, prepare_threshold=None) for _ in range(n)]
    for c in conns:
        apply(c, settings)
        for q in queries[:5]:
            c.execute(sql, (q,))
    total = max(len(queries), 200 * n)
    nxt = iter(range(total))
    lock = threading.Lock()
    start = threading.Barrier(n + 1)

    def work(c):
        start.wait()
        while True:
            with lock:
                i = next(nxt, None)
            if i is None:
                return
            c.execute(sql, (queries[i % len(queries)],)).fetchall()

    th = [threading.Thread(target=work, args=(c,)) for c in conns]
    for t in th:
        t.start()
    start.wait()
    t0 = time.perf_counter()
    for t in th:
        t.join()
    qps = total / (time.perf_counter() - t0)
    for c in conns:
        c.close()
    return qps


rows = []


def run(conn, label, settings, tier3=False):
    select_index(conn, label)
    apply(conn, settings)
    plan = "\n".join(r[0] for r in conn.execute("EXPLAIN " + sql.replace("%s", f"'{queries[0]}'")))
    assert INDEXES[label] in plan, plan
    for q in queries[:20]:  # warm-up: loads the tier3 regions, MU device state, plans
        conn.execute(sql, (q,))
    if tier3:
        conn.execute("SELECT tier3_stats(true)")
    r0 = heap_reads(conn)
    ctr = InstrCtr(conn.info.backend_pid)
    i0 = ctr.read()
    lat, hits = [], 0
    for q, t in zip(queries, truth):
        t0 = time.perf_counter()
        ids = [r[0] for r in conn.execute(sql, (q,))]
        lat.append((time.perf_counter() - t0) * 1e3)
        hits += len(t & set(ids))
    i1 = ctr.read()
    r1 = heap_reads(conn)
    s1 = s2 = float("nan")
    if tier3:
        st = dict(kv.split("=") for kv in conn.execute("SELECT tier3_stats(true)").fetchone()[0].split())
        s1, s2 = float(st["stage1_pq_dram_ms"]), float(st["stage2_sq_cxl_ms"])
    mean = float(np.mean(lat))
    row = dict(index=label, offload=settings.get("tier3.offload", ""), probes=settings.get("tier3.probes", settings.get("ivfflat.probes", "")),
               alpha=settings.get("tier3.alpha", ""), beta=settings.get("tier3.beta", ""), ef_search=settings.get("hnsw.ef_search", ""),
               recall=hits / (K * len(queries)), mean_ms=mean, p50_ms=float(np.percentile(lat, 50)),
               p99_ms=float(np.percentile(lat, 99)), s1_ms=s1, s2_ms=s2, s3_ms=mean - s1 - s2 if tier3 else float("nan"),
               heap_reads_per_q=(r1 - r0) / len(queries),
               cpu_instr_per_q=(i1 - i0) / len(queries) if ctr.fd >= 0 else -1)
    if ctr.fd >= 0:
        os.close(ctr.fd)
    for n in [int(x) for x in a.clients.split(",") if x]:
        row[f"qps_c{n}"] = throughput(settings, n)
    # MU instruction counts: separate short pass with XPTI profiling (its timing is not used)
    if tier3 and settings.get("tier3.offload", "off") != "off" and a.mu_prof_dir:
        pd = os.path.join(a.mu_prof_dir, f"{a.table}_{settings['tier3.offload']}_{settings['tier3.probes']}_"
                                         f"{settings['tier3.alpha']}_{settings['tier3.beta']}")
        os.makedirs(pd, exist_ok=True)
        conn.execute(f"SET tier3.mu_profile_dir = '{pd}'")
        for q in queries[:a.mu_prof_nq]:
            conn.execute(sql, (q,))
        conn.execute("RESET tier3.mu_profile_dir")
        out = subprocess.run([sys.executable, os.path.join(HERE, "parse_xpti.py"), pd, os.path.join(pd, "mu.csv")],
                             capture_output=True, text=True).stdout
        print(out.strip(), flush=True)
        import csv as _csv
        mus = list(_csv.DictReader(open(os.path.join(pd, "mu.csv")))) if os.path.exists(os.path.join(pd, "mu.csv")) else []
        if mus:
            row["mu_instr_per_q"] = sum(int(m["total_instr"]) for m in mus) / len(mus)
            row["mu_critical_path_instr"] = sum(int(m["critical_path_instr"]) for m in mus) / len(mus)
    rows.append(row)
    print(" ".join(f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
    for k in settings:
        conn.execute(f"RESET {k}")


with psycopg.connect(dsn, autocommit=True, prepare_threshold=None) as conn:
    select_index(conn, None)
    try:
        for off in a.offload.split(","):
            for p in a.points:
                np_, al, be = p.split(":")
                run(conn, "tier3ivf", {"tier3.offload": off, "tier3.probes": np_, "tier3.alpha": al, "tier3.beta": be},
                    tier3=True)
        if a.vanilla:
            for np_ in a.vanilla_probes.split(","):
                run(conn, "ivfflat", {"ivfflat.probes": np_})
            for ef in a.hnsw_ef.split(","):
                run(conn, "hnsw", {"hnsw.ef_search": ef})
    finally:
        select_index(conn, None)

keys = []
for r in rows:
    keys += [k for k in r if k not in keys]
with open(a.out, "w") as f:
    f.write(",".join(keys) + "\n")
    for r in rows:
        f.write(",".join(str(r.get(k, "")) for k in keys) + "\n")
print("->", a.out)
