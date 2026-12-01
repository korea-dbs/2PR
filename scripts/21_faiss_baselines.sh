#!/bin/bash
# Vanilla FAISS references with everything in DRAM (no tiers), one query at a time:
#   ivfflat       raw vectors only (no quantization)
#   ivfpq_refine  IVF-PQ + exact refine from raw vectors kept in DRAM
#   hnsw          HNSW (M=16, efConstruction=64) over raw vectors
# Placed on DRAM_NODE, or on CXL_NODE with PLACE=cxl (everything on CXL memory).
# -> $RESULTS_DIR/faiss_baselines/<dataset>.log
source "$(dirname "$0")/common.sh"
resolve_cxl_node
OUT=$RESULTS_DIR/faiss_baselines; mkdir -p "$OUT"
node=$DRAM_NODE; [ "${PLACE:-dram}" = dram ] || node=$CXL_NODE
for ds in $DATASETS; do
    dataset_vars "$ds"
    mkdir -p "$D/idx"
    for t in ivfflat ivfpq_refine hnsw; do
        [ -f "$D/idx/$t.index" ] || { log "build $t for $ds"; faiss_bench build $t "$D/idx/$t.index" "$D/base.fbin" "$PQ_M"; }
    done
    {
        for np in ${NPROBES:-8 16 32 64 128}; do
            numactl --cpunodebind="$DRAM_NODE" --membind="$node" faiss_bench search "$D/idx/ivfflat.index" "$D/query.fbin" "$D/gt.bin" 10 "$np" "$LAT_NQ"
            numactl --cpunodebind="$DRAM_NODE" --membind="$node" faiss_bench search "$D/idx/ivfpq_refine.index" "$D/query.fbin" "$D/gt.bin" 10 "$np:10" "$LAT_NQ"
        done
        for ef in ${EFS:-32 64 128 256}; do
            numactl --cpunodebind="$DRAM_NODE" --membind="$node" faiss_bench search "$D/idx/hnsw.index" "$D/query.fbin" "$D/gt.bin" 10 "$ef" "$LAT_NQ"
        done
    } | tee "$OUT/${ds}_${PLACE:-dram}.log"
done
