#!/bin/bash
# Why two reranking phases: recall@10 of PQ only / PQ+raw / PQ+SQ / PQ+SQ+raw (2-phase)
# on the same IVF-PQ candidates, for SQ8/SQ6/SQ4, plus the IVFFlat (no quantization)
# upper bound at each nprobe. Pure in-memory; no CXL or SSD involved.
# -> $RESULTS_DIR/recall/<dataset>_sq<bits>.csv (+ .log with the IVFFlat rows)
source "$(dirname "$0")/common.sh"
mkdir -p "$RESULTS_DIR/recall"
for ds in $DATASETS; do
    dataset_vars "$ds"
    for bits in ${SQ_BITS:-8 6 4}; do
        log "recall study: $ds SQ$bits"
        rerank_recall "$D/base.fbin" "$D/query.fbin" "$NLIST" "$PQ_M" \
            "${NPROBES:-1,2,4,8,16,32,64,128}" "${ALPHAS:-50,100,200,400,800,1600}" "${BETAS:-10,20,40,80}" \
            "$RESULTS_DIR/recall/${ds}_sq$bits.csv" 0 "$bits" | tee "$RESULTS_DIR/recall/${ds}_sq$bits.log"
    done
done
