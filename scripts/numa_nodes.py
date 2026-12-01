#!/usr/bin/env python3
"""NUMA layout from /sys: print a table, or the CXL (CPU-less) / remote node.

  numa_nodes.py            table of nodes: cpus, memory, distance
  numa_nodes.py --cxl      first node with memory and no CPUs, or "none"
  numa_nodes.py --remote N another node with CPUs, nearest to N (CXL stand-in on 2-socket hosts)
"""
import glob
import os
import sys

nodes = {}
for p in sorted(glob.glob("/sys/devices/system/node/node[0-9]*")):
    n = int(os.path.basename(p)[4:])
    cpus = open(f"{p}/cpulist").read().strip()
    mem_kb = 0
    for line in open(f"{p}/meminfo"):
        if "MemTotal" in line:
            mem_kb = int(line.split()[-2])
    dist = [int(x) for x in open(f"{p}/distance").read().split()]
    nodes[n] = (cpus, mem_kb, dist)

args = sys.argv[1:]
if args[:1] == ["--cxl"]:
    cxl = [n for n, (c, m, _) in nodes.items() if not c and m > 0]
    print(cxl[0] if cxl else "none")
elif args[:1] == ["--remote"]:
    me = int(args[1])
    others = [n for n, (c, m, _) in nodes.items() if n != me and c and m > 0]
    print(min(others, key=lambda n: nodes[me][2][n]) if others else me)
else:
    print(f"{'node':>4} {'cpus':<24} {'memory':>10}  distances")
    for n, (c, m, d) in nodes.items():
        kind = "" if c else "  <- CPU-less (CXL memory?)"
        print(f"{n:>4} {c or '-':<24} {m / 1048576:>8.1f}G  {d}{kind}")
