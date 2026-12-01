#!/bin/bash
# Show what the experiments will use: NUMA nodes (DRAM / CXL), the data directory's
# file system (O_DIRECT), and CXL memory bandwidth/latency sanity checks.
source "$(dirname "$0")/common.sh"

echo "== NUMA nodes"
python3 "$HERE/numa_nodes.py"
resolve_cxl_node
echo "DRAM_NODE=$DRAM_NODE  CXL_NODE=$CXL_NODE"
[ "$DRAM_NODE" != "$CXL_NODE" ] || echo "WARNING: DRAM_NODE == CXL_NODE"

echo; echo "== data directory $DATA_DIR"
mkdir -p "$DATA_DIR"
df -hT "$DATA_DIR" | tail -1
fs=$(df -T "$DATA_DIR" | awk 'NR==2{print $2}')
[ "$fs" != overlay ] || echo "ERROR: $DATA_DIR is on overlayfs; mount an SSD directory with -v /ssd/dir:$DATA_DIR"
python3 - "$DATA_DIR" <<'EOF'
import os, sys
p = os.path.join(sys.argv[1], ".odirect_test")
with open(p, "wb") as f:
    f.write(b"\0" * 8192)
try:
    fd = os.open(p, os.O_RDONLY | os.O_DIRECT); os.close(fd); print("O_DIRECT: ok")
except OSError as e:
    print("O_DIRECT: FAILED", e)
os.unlink(p)
EOF

echo; echo "== memory placement test (512 MB on each node)"
for n in "$DRAM_NODE" "$CXL_NODE"; do
    if numactl --cpunodebind="$DRAM_NODE" --membind="$n" python3 -c "
import numpy as np, time
a = np.ones(64 << 20)        # 512 MB
t = time.perf_counter(); s = 0.0
for _ in range(5): s += a.sum()
dt = (time.perf_counter() - t) / 5
print(f'node $n: sequential read {a.nbytes / dt / 1e9:.1f} GB/s from CPUs of node $DRAM_NODE')
"; then :; else echo "node $n: allocation failed (container cpuset? try --cap-add SYS_NICE)"; fi
done
echo; echo "== perf counters (optional; host instruction counts in faiss3tier)"
cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null | sed 's/^/perf_event_paranoid=/'
