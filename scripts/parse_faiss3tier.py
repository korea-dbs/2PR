#!/usr/bin/env python3
"""faiss3tier search output (stdin) -> CSV rows:
dataset,placement,mode,nprobe,alpha,beta,recall,qps_1thread,mean_us,p50_us,p99_us,s1_us,s2_us,s3_us,
cpu_instr_per_q,cpu_instr_s1,cpu_instr_s2,cpu_instr_s3   (CPU instructions: user mode, -1 if unavailable)"""
import re
import sys

ds, place, np_, a, b = sys.argv[1:6]
rows = {}
for line in sys.stdin:
    m = re.match(r"(\S+)\s+recall@10 ([\d.]+) .* s1 (\d+) s2 (\d+) s3 (\d+) us", line)
    if m:
        rows[m[1]] = dict(recall=m[2], mean="", p50="", p99="", s1=m[3], s2=m[4], s3=m[5], i="-1", i1="-1", i2="-1", i3="-1")
    m = re.match(r"(\S+)\s+latency us: mean ([\d.]+) p50 ([\d.]+) p99 ([\d.]+)", line)
    if m and m[1] in rows:
        rows[m[1]].update(mean=m[2], p50=m[3], p99=m[4])
    m = re.match(r"(\S+)\s+host instructions/query: stage1 (\d+) stage2 (\d+) stage3 (\d+) total (\d+)", line)
    if m and m[1] in rows:
        rows[m[1]].update(i1=m[2], i2=m[3], i3=m[4], i=m[5])
for mode, r in rows.items():
    qps = f"{1e6 / float(r['mean']):.0f}" if r["mean"] else ""
    print(",".join([ds, place, mode, np_, a, b, r["recall"], qps, r["mean"], r["p50"], r["p99"], r["s1"], r["s2"], r["s3"],
                    r["i"], r["i1"], r["i2"], r["i3"]]))
