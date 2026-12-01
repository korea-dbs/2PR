#!/bin/bash
# Create and start the PostgreSQL 18 cluster with the tier3 extension:
#   tier3 DRAM region (PQ codes, TIDs, IVF lists) on DRAM_NODE
#   tier3 CXL region  (SQ8 codes)                 on CXL_NODE
#   heap (raw vectors) on the SSD under $DATA_DIR, read with direct I/O
#   (debug_io_direct=data and a small shared_buffers, so rerank reads hit the SSD)
# usage: 30_pg_setup.sh [stop]
source "$(dirname "$0")/common.sh"
resolve_cxl_node
PGDATA=$DATA_DIR/pgdata
if [ "${1:-}" = stop ]; then pg_ctl -D "$PGDATA" stop -m fast; exit; fi
if [ ! -f "$PGDATA/PG_VERSION" ]; then
    initdb -D "$PGDATA" -U bench --no-locale -E UTF8 >/dev/null
fi
cat > "$PGDATA/postgresql.auto.conf" <<EOF
port = $PG_PORT
listen_addresses = ''
unix_socket_directories = '/tmp'
shared_preload_libraries = 'vector'
shared_buffers = '$PG_SHARED_BUFFERS'
debug_io_direct = 'data'
max_parallel_workers_per_gather = 0
jit = off
tier3.dram_node = $DRAM_NODE
tier3.cxl_node = $CXL_NODE
tier3.dram_mb = $PG_DRAM_MB
tier3.cxl_mb = $PG_CXL_MB
EOF
pg_ctl -D "$PGDATA" status >/dev/null 2>&1 && pg_ctl -D "$PGDATA" stop -m fast >/dev/null
numactl --cpunodebind="$DRAM_NODE" --membind="$DRAM_NODE" pg_ctl -D "$PGDATA" -l "$PGDATA/logfile" start -w >/dev/null
psql -h /tmp -p "$PG_PORT" -d postgres -qAt -c "CREATE EXTENSION IF NOT EXISTS vector" \
     -c "SELECT 'PostgreSQL ' || current_setting('server_version') || ', tier3 DRAM node ' ||
                current_setting('tier3.dram_node') || ', CXL node ' || current_setting('tier3.cxl_node')"
