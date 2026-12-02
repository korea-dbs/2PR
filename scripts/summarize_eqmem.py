#!/usr/bin/env python3
"""22_eqmem.sh raw output -> CSV + markdown summary.

For every (system, placement) and recall target: the lowest 1-thread p50 latency
and the highest QPS at each thread count among parameter points whose recall
reaches the target (recall does not depend on the thread count).
usage: summarize_eqmem.py RAW.txt OUT.csv OUT.md TARGET [TARGET ..]
"""
import csv
import sys
from collections import defaultdict

raw, out_csv, out_md, *targets = sys.argv[1:]
targets = [float(t) for t in targets]
cols = ["system", "placement", "config", "params", "threads", "recall", "qps", "mean_us", "p50_us", "p99_us",
        "ssd_pages_per_q", "index_MB", "sq8_MB", "cpu_instr_per_q", "cpu_instr_s1", "cpu_instr_s2", "cpu_instr_s3"]
rows = []
for line in open(raw):
    if line.startswith("csv,"):
        # csv,<system>,<placement>,<config>,...: system (a factory string) may contain commas
        parts = line.strip().split(",")[1:]
        tail = parts[-16:]  # placement,config,params,...,sq8_MB,cpu_instr_per_q,s1,s2,s3
        system = ",".join(parts[:-16])
        rows.append(dict(zip(cols, [system] + tail)))
with open(out_csv, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    w.writerows(rows)

by = defaultdict(list)
for r in rows:
    by[(r["system"], r["placement"])].append(r)
threads = sorted({int(r["threads"]) for r in rows})
lines = [f"memory = index_MB + sq8_MB (fast memory: DRAM + CXL); raw vectors on the SSD for all systems\n"]
for t in targets:
    lines.append(f"\n### recall@10 >= {t}\n")
    lines.append("| system | placement | memory MB | 1-thread p50 us (params) | p99 us | SSD pages/q | CPU instr/q | "
                 + " | ".join(f"QPS T{n}" for n in threads) + " |")
    lines.append("|---|---|---|---|---|---|---|" + "---|" * len(threads))
    for (sysname, place), rs in by.items():
        ok = [r for r in rs if float(r["recall"]) >= t]
        mem = float(rs[0]["index_MB"]) + float(rs[0]["sq8_MB"])
        if not ok:
            lines.append(f"| {sysname} | {place} | {mem:.0f} | not reached (max {max(float(r['recall']) for r in rs):.3f}) | | | |"
                         + " |" * len(threads))
            continue
        one = [r for r in ok if int(r["threads"]) == 1] or ok
        best = min(one, key=lambda r: float(r["p50_us"]))
        qps = []
        for n in threads:
            c = [r for r in ok if int(r["threads"]) == n]
            qps.append(f"{max(float(r['qps']) for r in c):.0f}" if c else "-")
        lines.append(f"| {sysname} | {place} | {mem:.0f} | {float(best['p50_us']):.0f} ({best['params']}, "
                     f"r={float(best['recall']):.3f}) | {float(best['p99_us']):.0f} | {float(best['ssd_pages_per_q']):.1f} | "
                     f"{float(best['cpu_instr_per_q']) / 1e6:.2f}M | "
                     + " | ".join(qps) + " |")
open(out_md, "w").write("\n".join(lines) + "\n")
