#!/bin/bash
# PostgreSQL experiments: load each dataset, build tier3ivf (+ stock ivfflat/hnsw with
# VANILLA=1), then recall/latency sweeps.
#   OFFLOAD=off            stage 2 on the host CPU, SQ8 read from CXL memory (default)
#   OFFLOAD=off,par,par_tm also offload stage 2 to the XCENA MUs (image built with TIER3_MU=1)
# Logged per configuration: recall, latency (mean/p50/p99), stage times, SSD heap reads/query,
# backend CPU instructions/query, QPS at CLIENTS concurrent connections (default $THREADS),
# and with MU offload the MU instructions/query from a separate XPTI pass.
# -> $RESULTS_DIR/pg/<dataset>.csv, xpti/
source "$(dirname "$0")/common.sh"
OUT=$RESULTS_DIR/pg; mkdir -p "$OUT"
export PG_PORT
"$HERE/30_pg_setup.sh"
for ds in $DATASETS; do
    dataset_vars "$ds"
    case $ds in
        sift)  def="16:200:20 32:200:20 32:400:20 64:200:20 64:400:20" ;;
        glove) def="32:400:20 32:400:40 64:400:20 64:400:40 128:400:40" ;;
    esac
    if [ "${RELOAD:-0}" = 1 ] || ! psql -h /tmp -p "$PG_PORT" -d postgres -qAt -c "SELECT 1 FROM $ds LIMIT 1" >/dev/null 2>&1; then
        log "load $ds"
        python3 "$HERE/pg_load.py" "$D" "$ds" --pq-m "$PQ_M" --lists "$NLIST" $([ "${VANILLA:-1}" = 1 ] && echo --vanilla)
    fi
    log "bench $ds"
    python3 "$HERE/pg_bench.py" "$D" "$ds" "$OUT/$ds.csv" --points ${POINTS:-$def} --offload "${OFFLOAD:-off}" \
        --nq "$LAT_NQ" --clients "$(echo ${CLIENTS:-$THREADS} | tr ' ' ,)" \
        --vanilla-probes "${VANILLA_PROBES:-8,16,32,64,128}" --hnsw-ef "${HNSW_EF:-32,64,128,256}" \
        --mu-prof-dir "$OUT/xpti" --mu-prof-nq "${MU_PROF_NQ:-5}" $([ "${VANILLA:-1}" = 1 ] && echo --vanilla)
done
