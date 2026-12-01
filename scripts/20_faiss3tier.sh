#!/bin/bash
# FAISS-based 3-tier search on real memory tiers, one query at a time (latency):
#   PQ (DRAM_NODE) -> SQ8 on CXL_NODE -> beta raw rows from the SSD (O_DIRECT, io_uring)
# Placements compared for every (nprobe, alpha, beta):
#   cxl  : SQ8 on the CXL node (the proposal)
#   dram : SQ8 on the DRAM node (all-DRAM reference)
# MODES=cpu by default; MODES=cpu,par,par_tm when built with TIER3_MU=1 on an XCENA host.
# -> $RESULTS_DIR/faiss3tier/<dataset>.log, summary in <dataset>.csv
source "$(dirname "$0")/common.sh"
resolve_cxl_node
OUT=$RESULTS_DIR/faiss3tier; mkdir -p "$OUT"
MODES=${MODES:-cpu}
MUBIN=${MUBIN:-$ROOT/mu_kernel/mu_kernel.mubin}
for ds in $DATASETS; do
    dataset_vars "$ds"
    idx=$D/idx/f3t; mkdir -p "$D/idx"
    if [ ! -f "$idx.ivfpq" ]; then
        log "build IVF$NLIST,PQ$PQ_M + SQ8 for $ds"
        faiss3tier build "$idx" "$D/base.fbin" "$NLIST" "$PQ_M"
    fi
    case $ds in   # (nprobe alpha beta) points; override with POINTS="np:a:b ..."
        sift)  def="16:100:20 16:200:20 32:200:20 32:400:20 64:200:20 64:400:20" ;;
        glove) def="32:400:20 32:400:40 64:400:20 64:400:40 128:400:40" ;;
    esac
    : > "$OUT/$ds.log"
    echo "dataset,placement,mode,nprobe,alpha,beta,recall,mean_us,p50_us,p99_us,s1_us,s2_us,s3_us" > "$OUT/$ds.csv"
    for pt in ${POINTS:-$def}; do
        IFS=: read -r np a b <<< "$pt"
        for place in cxl dram; do
            node=$CXL_NODE; [ $place = cxl ] || node=$DRAM_NODE
            log "$ds $place np=$np alpha=$a beta=$b"
            res=$(CXL_NODE=$node numactl --cpunodebind="$DRAM_NODE" --membind="$DRAM_NODE" \
                  faiss3tier search "$idx" "$D/base.fbin" "$D/query.fbin" "$D/gt.bin" "$np" "$a" "$b" "$MODES" \
                  "$LAT_NQ" 64 8 "$MUBIN")
            echo "## $place np=$np alpha=$a beta=$b"$'\n'"$res" >> "$OUT/$ds.log"
            echo "$res" | python3 "$HERE/parse_faiss3tier.py" "$ds" "$place" "$np" "$a" "$b" >> "$OUT/$ds.csv"
        done
    done
    column -s, -t < "$OUT/$ds.csv"
done
