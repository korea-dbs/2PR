#!/usr/bin/env python3
"""faiss3tier search output (stdin) -> CSV rows: dataset,placement,mode,nprobe,alpha,beta,recall,mean,p50,p99,s1,s2,s3"""
import re
import sys

ds, place, np_, a, b = sys.argv[1:6]
rows = {}
for line in sys.stdin:
    m = re.match(r"(\S+)\s+recall@10 ([\d.]+) .* s1 (\d+) s2 (\d+) s3 (\d+) us", line)
    if m:
        rows[m[1]] = [m[2], "", "", "", m[3], m[4], m[5]]
    m = re.match(r"(\S+)\s+latency us: mean ([\d.]+) p50 ([\d.]+) p99 ([\d.]+)", line)
    if m and m[1] in rows:
        rows[m[1]][1:4] = [m[2], m[3], m[4]]
for mode, r in rows.items():
    print(",".join([ds, place, mode, np_, a, b] + r))
