#!/bin/bash
# Show what the experiments will use: NUMA nodes (DRAM / CXL), the data directory's
# file system (O_DIRECT), CXL memory bandwidth and page placement. Exits non-zero
# (and run_all.sh stops) if any check fails.
source "$(dirname "$0")/common.sh"
fail=0

echo "== NUMA nodes"
python3 "$HERE/numa_nodes.py"
resolve_cxl_node
echo "DRAM_NODE=$DRAM_NODE  CXL_NODE=$CXL_NODE"
[ "$DRAM_NODE" != "$CXL_NODE" ] || { echo "FAIL: DRAM_NODE == CXL_NODE"; fail=1; }
if [ -n "$(cat /sys/devices/system/node/node$CXL_NODE/cpulist 2>/dev/null)" ]; then
    echo "NOTE: CXL_NODE=$CXL_NODE has CPUs, so it is not a CXL memory expander$([ "${ALLOW_NO_CXL:-0}" = 1 ] && echo ' (ALLOW_NO_CXL=1)')"
    [ "${ALLOW_NO_CXL:-0}" = 1 ] || fail=1
fi

echo; echo "== data directory $DATA_DIR"
mkdir -p "$DATA_DIR"
df -hT "$DATA_DIR" | tail -1
fs=$(df -T "$DATA_DIR" | awk 'NR==2{print $2}')
[ "$fs" != overlay ] || { echo "FAIL: $DATA_DIR is on overlayfs; mount an SSD directory with -v /ssd/dir:$DATA_DIR"; fail=1; }
python3 - "$DATA_DIR" <<'EOF' || fail=1
import os, sys
p = os.path.join(sys.argv[1], ".odirect_test")
with open(p, "wb") as f:
    f.write(b"\0" * 8192)
try:
    fd = os.open(p, os.O_RDONLY | os.O_DIRECT); os.close(fd); print("O_DIRECT: ok"); ok = True
except OSError as e:
    print("FAIL: O_DIRECT", e); ok = False
os.unlink(p)
sys.exit(0 if ok else 1)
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
"; then :; else echo "FAIL: node $n: allocation failed (container cpuset? try --cap-add SYS_NICE)"; fail=1; fi
done
# the placement really lands on CXL_NODE: allocate there and check where the pages are
python3 - "$CXL_NODE" <<'EOF' || fail=1
import ctypes, sys
node = int(sys.argv[1])
numa = ctypes.CDLL("libnuma.so.1")
numa.numa_alloc_onnode.restype = ctypes.c_void_p
n = 64 << 20
p = numa.numa_alloc_onnode(ctypes.c_size_t(n), node)
ctypes.memset(p, 1, n)
libc = ctypes.CDLL(None)
pages = (ctypes.c_void_p * 16)(*[p + i * (n // 16) for i in range(16)])
status = (ctypes.c_int * 16)()
libc.syscall(279, 0, 16, pages, None, status, 0)   # move_pages(query only)
where = set(status)
print(f"SQ-style allocation on CXL_NODE={node}: pages on node(s) {sorted(where)}")
sys.exit(0 if where == {node} else 1)
EOF
echo; echo "== perf counters (optional; host instruction counts in faiss3tier)"
cat /proc/sys/kernel/perf_event_paranoid 2>/dev/null | sed 's/^/perf_event_paranoid=/'

echo
if [ $fail = 0 ]; then echo "CHECK: OK (DRAM_NODE=$DRAM_NODE, CXL_NODE=$CXL_NODE)"; else echo "CHECK: FAILED, see FAIL lines above"; fi
exit $fail
