#!/bin/bash
# Equal-memory comparison: latency (1 thread) and throughput (THREADS) at the same
# fast-memory budget. Raw vectors stay on the SSD for every configuration.
#   tier3      IVF-PQ in DRAM + SQ8 on CXL_NODE + beta raw reads      (budget B)
#   baselines  FAISS IVF-SQ8 / IVF-PQ(big) / IVF-RaBitQ, sized ~B, wholly in DRAM
#              (PLACE="dram cxl" also runs them wholly on the CXL node), with
#              beta = 0 (no SSD) or beta raw reads for exact rerank
# -> $RESULTS_DIR/eqmem/<dataset>.csv and <dataset>_summary.md (best point per recall target)
source "$(dirname "$0")/common.sh"
resolve_cxl_node
OUT=$RESULTS_DIR/eqmem; mkdir -p "$OUT"
TH=$(echo $THREADS | tr ' ' ,)
NQ=${EQMEM_NQ:-1000}
pin_dram="numactl --cpunodebind=$DRAM_NODE --membind=$DRAM_NODE"
for ds in $DATASETS; do
    dataset_vars "$ds"
    idx=$D/idx/f3t; mkdir -p "$D/idx"
    [ -f "$idx.ivfpq" ] || { log "build IVF$NLIST,PQ$PQ_M + SQ8 for $ds"; faiss3tier build "$idx" "$D/base.fbin" "$NLIST" "$PQ_M"; }
    case $ds in
        sift)  facs=$SIFT_EQMEM_FACTORIES;  t3def="16:200:20 32:200:20 48:200:20 64:200:20 96:200:20";  bdef="16 32 48 64 96" ;;
        glove) facs=$GLOVE_EQMEM_FACTORIES; t3def="32:400:20 64:400:20 96:400:20 128:400:20 192:400:20"; bdef="32 64 96 128 192" ;;
    esac
    raw=$OUT/${ds}_raw.txt; : > "$raw"
    log "$ds: tier3 (SQ8 on node $CXL_NODE)"
    CXL_NODE=$CXL_NODE $pin_dram eqmem_bench search "tier3:$idx" "$D/base.fbin" "$D/query.fbin" "$D/gt.bin" \
        "$TH" "$NQ" ${T3_POINTS:-$t3def} | sed "s/^csv,/csv,tier3,cxl,/" | tee -a "$raw"
    for fac in $facs; do
        name=$(echo "$fac" | tr ',' '_')
        f=$D/idx/eqmem_$name.index
        [ -f "$f" ] || { log "build $fac for $ds"; OMP_NUM_THREADS=$(nproc) eqmem_bench build "$f" "$D/base.fbin" "$fac"; }
        params=""
        for np in ${BASE_NPROBES:-$bdef}; do for b in ${BASE_BETAS:-0 20 40}; do params="$params $np:$b"; done; done
        for place in ${PLACE:-dram}; do
            node=$DRAM_NODE; [ "$place" = dram ] || node=$CXL_NODE
            log "$ds: $fac on $place (node $node)"
            numactl --cpunodebind="$DRAM_NODE" --membind="$node" eqmem_bench search "mem:$f" "$D/base.fbin" \
                "$D/query.fbin" "$D/gt.bin" "$TH" "$NQ" $params | sed "s/^csv,/csv,$fac,$place,/" | tee -a "$raw"
        done
    done
    python3 "$HERE/summarize_eqmem.py" "$raw" "$OUT/$ds.csv" "$OUT/${ds}_summary.md" $RECALL_TARGETS
    cat "$OUT/${ds}_summary.md"
done
