#!/usr/bin/env python3
"""XPTI profiles written by tier3mu (q<N>_<mode>_refine / _merge directories) ->
MU instruction counts per query and mode.

  parse_xpti.py PROFDIR [OUT.csv]

Per query: total MU instructions (sum of mu_exec_cnt over all MU threads, refine +
merge), the busiest MU thread of the refine kernel, and the critical path
(busiest refine thread + serial merge). Prints per-mode means and writes one CSV row
per query.
"""
import csv
import os
import re
import sys
from collections import defaultdict

prof = sys.argv[1]
out = sys.argv[2] if len(sys.argv) > 2 else None


def counts(d):
    f = os.path.join(prof, d, "DeviceEvents_dev0.stats.csv")
    if not os.path.exists(f):
        return []
    return [int(r["mu_exec_cnt"]) for r in csv.DictReader(open(f)) if int(r["mu_exec_cnt"]) > 0]


q = defaultdict(dict)
for d in os.listdir(prof):
    m = re.fullmatch(r"q(\d+)_(.+)_(refine|merge)", d)
    if m:
        q[(int(m[1]), m[2])][m[3]] = counts(d)
rows = []
for (qi, mode), k in sorted(q.items()):
    r, mg = k.get("refine", []), k.get("merge", [])
    rows.append(dict(query=qi, mode=mode, mu_threads=len(r), refine_instr=sum(r), merge_instr=sum(mg),
                     total_instr=sum(r) + sum(mg), busiest_thread_instr=max(r, default=0),
                     critical_path_instr=max(r, default=0) + sum(mg)))
if out:
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["query"])
        w.writeheader()
        w.writerows(rows)
by = defaultdict(list)
for r in rows:
    by[r["mode"]].append(r)
for mode, rs in by.items():
    n = len(rs)
    print(f"MU {mode}: {n} queries, per query: total {sum(r['total_instr'] for r in rs) / n:.0f} "
          f"(refine {sum(r['refine_instr'] for r in rs) / n:.0f} + merge {sum(r['merge_instr'] for r in rs) / n:.0f}), "
          f"critical path {sum(r['critical_path_instr'] for r in rs) / n:.0f}, MU threads {rs[0]['mu_threads']}")
